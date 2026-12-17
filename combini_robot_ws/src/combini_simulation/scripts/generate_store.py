#!/usr/bin/env python3
"""Procedural convenience-store world generator (pure python3 + PyYAML).

    generate_store.py --layout <name|yaml> [--scenario <scenario.yaml>]
                      --world-out <path.world> [--map-out <prefix>]
                      [--assets-dir <dir>] [--pedestrians]

Reads a layout spec (config/layouts/<name>.yaml) and writes
  * an SDF 1.8 world: lights, tiled floor, ceiling, walls with door and glass,
    all fixtures, signage and procedurally populated products. Every product
    visual carries a gz Label plugin (semantic ids in LABELS); products are
    visual-only, so physics cost is unchanged. Collision geometry is only
    axis-aligned boxes (plus the floor plane).
  * optionally a ground-truth occupancy map (<prefix>.pgm + Nav2 <prefix>.yaml,
    0.05 m) rasterised from the same collision boxes, in the map frame that
    coincides with the entrance-relative odom frame (origin at the spawn), and
    <prefix>_semantic.json with fixtures and destinations in both frames.
  * shared, layout-independent product meshes and textures under
    <assets-dir>/combini_store_assets (referenced as model://combini_store_assets).

Output depends only on the inputs (seeded RNG, fixed float formatting,
deterministic PNG/OBJ encoders), so the same input gives byte-identical files.
"""
import argparse
import hashlib
import json
import math
import random
import struct
import sys
import zlib
from pathlib import Path

import yaml

GENERATOR_VERSION = 1
ASSET_MODEL = "combini_store_assets"
ASSET_URI = f"model://{ASSET_MODEL}"

# Semantic label ids (shared interface with perception / dataset tools).
LABELS = {
    "onigiri": 1, "bento": 2, "snack": 3, "candy": 4, "cup_noodle": 5,
    "drink_bottle": 6, "milk": 7, "water": 8, "magazine": 9, "hot_food": 10,
    "person": 20, "fixture": 30,
}
# The robot's 2D LiDAR scans a plane ~0.33 m above the floor and gpu_lidar
# renders *visuals*. Visuals intersecting this band must stay inside a
# collision footprint, otherwise the LiDAR would see obstacles that physics,
# maps and route checks do not know about.
LIDAR_BAND = (0.20, 0.46)
LIDAR_BAND_TOLERANCE = 0.05   # legacy fridge doors protrude 0.04 m
MAP_RESOLUTION = 0.05

FACING_YAW = {"-y": 0.0, "+x": math.pi / 2, "+y": math.pi, "-x": -math.pi / 2}


# ───────────────────────────── formatting helpers ────────────────────────────

def fmt(value):
    """Short, deterministic float formatting ('-0' normalised to '0')."""
    text = f"{round(float(value), 6):.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def fvec(values):
    return " ".join(fmt(v) for v in values)


def rot(facing, a, b):
    """Canonical fixture offset (a along the front, b towards the back) -> world."""
    return {"-y": (a, b), "+y": (-a, -b), "+x": (-b, a), "-x": (b, -a)}[facing]


def canonical_dims(facing, sx, sy):
    """World footprint -> (length along the front, depth)."""
    return (sx, sy) if facing in ("-y", "+y") else (sy, sx)


# ───────────────────────────────── PNG / font ────────────────────────────────

FONT = {  # 5x7 bitmap font, rows top to bottom
    "A": ".###.#...##...#######...##...##...#", "B": "####.#...#####.#...##...##...#####.",
    "C": ".###.#...##....#....#....#...#.###.", "D": "####.#...##...##...##...##...#####.",
    "E": "######....####.#....#....#....#####", "F": "######....####.#....#....#....#....",
    "G": ".###.#...##....#.####...##...#.####", "H": "#...##...#######...##...##...##...#",
    "I": ".###...#....#....#....#....#...###.", "J": "..###...#....#....#....#.#..#..##..",
    "K": "#...##..#.#.#..##...#.#..#..#.#...#", "L": "#....#....#....#....#....#....#####",
    "M": "#...###.###.#.##...##...##...##...#", "N": "#...###..##.#.##..###...##...##...#",
    "O": ".###.#...##...##...##...##...#.###.", "P": "####.#...##...#####.#....#....#....",
    "Q": ".###.#...##...##...##.#.##..#..##.#", "R": "####.#...##...#####.#.#..#..#.#...#",
    "S": ".####.....#.....###.....#....#####.", "T": "#####..#....#....#....#....#....#..",
    "U": "#...##...##...##...##...##...#.###.", "V": "#...##...##...##...##...#.#.#...#..",
    "W": "#...##...##...##.#.##.#.##.#.#.#.#.", "X": "#...##...#.#.#...#...#.#.#...##...#",
    "Y": "#...##...#.#.#...#....#....#....#..", "Z": "#####....#...#...#...#...#....#####",
    "0": ".###.#...##..###.#.###..##...#.###.", "1": "..#...##....#....#....#....#...###.",
    "2": ".###.#...#....#...#...#...#...#####", "3": "#####...#...#.....#.....##...#.###.",
    "4": "...#...##..#.#.#..#.#####...#....#.", "5": "######....####.....#....##...#.###.",
    "6": "..##..#...#....####.#...##...#.###.", "7": "#####....#...#...#...#....#....#...",
    "8": ".###.#...##...#.###.#...##...#.###.", "9": ".###.#...##...#.####....#...#..##..",
    " ": "." * 35, "/": "....#...#....#...#...#....#...#....",
    "-": "..........#####....................", ".": "..............................##...",
    "&": ".##..#..#.#.#...#...#.#.##..#..##.#", "!": "..#....#....#....#....#.........#..",
}


class Canvas:
    """Minimal RGB raster with a deterministic PNG encoder."""

    def __init__(self, width, height, color):
        self.w, self.h = width, height
        self.px = [list(color) * width for _ in range(height)]

    def rect(self, x0, y0, x1, y1, color):
        for y in range(max(0, int(y0)), min(self.h, int(y1))):
            row = self.px[y]
            for x in range(max(0, int(x0)), min(self.w, int(x1))):
                row[3 * x:3 * x + 3] = color

    def circle(self, cx, cy, r, color):
        for y in range(max(0, int(cy - r)), min(self.h, int(cy + r) + 1)):
            for x in range(max(0, int(cx - r)), min(self.w, int(cx + r) + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    self.px[y][3 * x:3 * x + 3] = color

    def text(self, cx, cy, text, scale, color):
        """Draw `text` centred at (cx, cy) with the 5x7 font."""
        text = "".join(c for c in text.upper() if c in FONT)
        width = (6 * len(text) - 1) * scale
        x0, y0 = int(cx - width / 2), int(cy - 7 * scale / 2)
        for i, char in enumerate(text):
            glyph = FONT[char]
            for gy in range(7):
                for gx in range(5):
                    if glyph[gy * 5 + gx] == "#":
                        px = x0 + (6 * i + gx) * scale
                        py = y0 + gy * scale
                        self.rect(px, py, px + scale, py + scale, color)

    def fit_text(self, cx, cy, text, max_w, max_h, color):
        scale = max(1, int(min(max_w / max(1, 6 * len(text) - 1), max_h / 7)))
        self.text(cx, cy, text, scale, color)

    def png(self):
        raw = b"".join(b"\x00" + bytes(row) for row in self.px)
        def chunk(kind, data):
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def rgb(hex_color):
    return [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]


def shade(color, factor):
    return [max(0, min(255, int(c * factor))) for c in color]


def contrast(color):
    return [20, 20, 20] if sum(color) > 420 else [250, 250, 250]


# ───────────────────────────────── OBJ meshes ────────────────────────────────

class Mesh:
    """Triangle mesh with flat/smooth normals and UVs; deterministic OBJ output."""

    def __init__(self):
        self.v, self.vt, self.vn, self.f = [], [], [], []

    def _index(self, table, value):
        table.append(tuple(round(c, 5) for c in value))
        return len(table)

    def tri(self, p, uv, n):
        """Add a triangle; vertex order is fixed so it faces along normal(s) n."""
        normals = n if isinstance(n[0], (list, tuple)) else (n, n, n)
        cross = _cross(_sub(p[1], p[0]), _sub(p[2], p[0]))
        avg = [sum(c) for c in zip(*normals)]
        if sum(a * b for a, b in zip(cross, avg)) < 0:
            p, uv, normals = (p[0], p[2], p[1]), (uv[0], uv[2], uv[1]), \
                (normals[0], normals[2], normals[1])
        face = []
        for point, tex, normal in zip(p, uv, normals):
            face.append((self._index(self.v, point), self._index(self.vt, tex),
                         self._index(self.vn, _unit(normal))))
        self.f.append(face)

    def quad(self, p, uv, n):
        self.tri((p[0], p[1], p[2]), (uv[0], uv[1], uv[2]), n)
        self.tri((p[0], p[2], p[3]), (uv[0], uv[2], uv[3]), n)

    def box(self, center, size, front_uv=None, side_uv=(0.02, 0.02), top_uv=None, bottom=True):
        """Axis-aligned box. front (-y) face gets front_uv rect, top gets top_uv.
        bottom=False drops the (never visible) underside of resting products."""
        cx, cy, cz = center
        hx, hy, hz = (s / 2 for s in size)
        x0, x1, y0, y1, z0, z1 = cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz
        solid = [side_uv] * 4

        def rect_uv(r):
            if r is None:
                return solid
            u0, v0, u1, v1 = r
            return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        self.quad([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], rect_uv(front_uv), (0, -1, 0))
        self.quad([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], solid, (0, 1, 0))
        self.quad([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], solid, (-1, 0, 0))
        self.quad([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], solid, (1, 0, 0))
        self.quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], rect_uv(top_uv), (0, 0, 1))
        if bottom:
            self.quad([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], solid, (0, 0, -1))

    def lathe(self, cx, cy, z0, profile, segments=6, cap_uv=(0.02, 0.98), top_cap=True):
        """Surface of revolution. profile = [(z, r), ...] bottom to top. Texture
        u runs once around in [0, 1] with u = 0.5 facing -y (the shelf front)
        and the seam at the back, so atlas cells never wrap; v follows height."""
        top = profile[-1][0] - profile[0][0]
        def ring(t):
            return math.sin(t), -math.cos(t)          # t = 0 points to -y
        for (za, ra), (zb, rb) in zip(profile, profile[1:]):
            slope = (ra - rb) / max(1e-9, zb - za)
            for i in range(segments):
                ua, ub = i / segments, (i + 1) / segments
                ta, tb = 2 * math.pi * (ua - 0.5), 2 * math.pi * (ub - 0.5)
                pts, uvs, nrm = [], [], []
                for z, r, t, u in ((za, ra, ta, ua), (za, ra, tb, ub), (zb, rb, tb, ub), (zb, rb, ta, ua)):
                    dx, dy = ring(t)
                    pts.append((cx + r * dx, cy + r * dy, z0 + z))
                    uvs.append((u, (z - profile[0][0]) / top))
                    nrm.append((dx, dy, slope))
                self.quad(pts, uvs, nrm)
        if top_cap:   # the bottom is never visible: products rest on a shelf
            zc, rc, normal = profile[-1][0], profile[-1][1], (0, 0, 1)
            for i in range(segments):
                (ax, ay), (bx, by) = ring(2 * math.pi * i / segments), ring(2 * math.pi * (i + 1) / segments)
                self.tri([(cx, cy, z0 + zc), (cx + rc * ax, cy + rc * ay, z0 + zc),
                          (cx + rc * bx, cy + rc * by, z0 + zc)], [cap_uv] * 3, normal)

    def prism(self, center, w, d, h, front_uv=((0, 0), (1, 0), (0.5, 1)), side_uv=(0.02, 0.02)):
        """Triangular prism (onigiri): triangle in the x-z plane, extruded along y."""
        cx, cy, z0 = center
        y0, y1 = cy - d / 2, cy + d / 2
        a, b, c = (cx - w / 2, z0), (cx + w / 2, z0), (cx, z0 + h)
        self.tri([(a[0], y0, a[1]), (b[0], y0, b[1]), (c[0], y0, c[1])], list(front_uv), (0, -1, 0))
        self.tri([(a[0], y1, a[1]), (c[0], y1, c[1]), (b[0], y1, b[1])], [side_uv] * 3, (0, 1, 0))
        for p, q in ((a, b), (b, c), (c, a)):
            nx, nz = q[1] - p[1], -(q[0] - p[0])
            self.quad([(p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1])],
                      [side_uv] * 4, (nx, 0, nz))

    def transform(self, start, fn):
        """Apply fn(point, normal) -> (point, normal) to vertices added since `start`."""
        verts = {}
        for face in self.f[start:]:
            for vi, _, ni in face:
                verts[vi] = ni
        for vi in sorted(verts):
            p, n = fn(self.v[vi - 1], self.vn[verts[vi] - 1])
            self.v[vi - 1] = tuple(round(c, 5) for c in p)
            self.vn[verts[vi] - 1] = tuple(round(c, 5) for c in _unit(n))

    def bounds(self):
        xs, ys, zs = zip(*self.v)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def obj(self, comment):
        # De-duplicate only now: transform() works on per-face vertices.
        tables = ([], [], [])
        lookup = ({}, {}, {})
        faces = []
        for face in self.f:
            out_face = []
            for vi, ti, ni in face:
                ids = []
                for kind, value in enumerate((fvec(self.v[vi - 1]), fvec(self.vt[ti - 1]),
                                              fvec(self.vn[ni - 1]))):
                    if value not in lookup[kind]:
                        tables[kind].append(value)
                        lookup[kind][value] = len(tables[kind])
                    ids.append(lookup[kind][value])
                out_face.append("/".join(map(str, ids)))
            faces.append("f " + " ".join(out_face))
        out = [f"# {comment}", f"# generated by generate_store.py v{GENERATOR_VERSION}"]
        out += ["v " + v for v in tables[0]] + ["vt " + t for t in tables[1]]
        out += ["vn " + n for n in tables[2]] + faces
        return ("\n".join(out) + "\n").encode()


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return [c / n for c in v]


# ───────────────────────────── product catalogue ─────────────────────────────

SIDE_UV = (1.5 / 64, 1.5 / 64)       # bottom-left 4x4 texels hold the side colour
LID_UV = (1.5 / 64, 1.0 - 1.5 / 64)  # top-left 4x4 texels hold the lid/cap colour

# Item geometry (m): w along the shelf, d deep, h tall; facing groups of k
# identical items, `stack` high and `rows` deep share one visual (one draw call).
CATALOG = {
    "onigiri": dict(shape="onigiri", w=0.095, d=0.04, h=0.09, gap=0.012, stack=1, rows=1, k=(3, 5),
                    words=("SALMON", "TUNA", "UME", "KONBU", "MENTAI", "OKAKA"),
                    colors=("#e34b3c", "#f2c230", "#c2185b", "#3d7d3a", "#ef6c00", "#6d4c41")),
    "bento": dict(shape="bento", w=0.21, d=0.15, h=0.055, gap=0.015, stack=2, rows=1, k=(1, 3),
                  words=("KARAAGE", "HAMBURG", "SABA", "CURRY", "YAKINIKU", "NORI"),
                  colors=("#d84315", "#6d4c41", "#455a64", "#f9a825", "#8d1c1c", "#2e7d32")),
    "snack": dict(shape="bag", w=0.16, d=0.07, h=0.24, gap=0.01, stack=1, rows=1, k=(2, 4),
                  words=("CHIPS", "CORN", "POTATO", "PRETZEL", "CRACKER", "NUTS"),
                  colors=("#d32f2f", "#fbc02d", "#f57c00", "#388e3c", "#7b1fa2", "#1976d2")),
    "candy": dict(shape="box", w=0.085, d=0.05, h=0.12, gap=0.008, stack=1, rows=1, k=(3, 6),
                  words=("GUMMY", "CHOCO", "MINT", "CANDY", "CARAMEL", "DROPS"),
                  colors=("#ec407a", "#5d4037", "#26a69a", "#ab47bc", "#ffa726", "#29b6f6")),
    "cup_noodle": dict(shape="cup", w=0.11, d=0.11, h=0.105, gap=0.01, stack=2, rows=1, k=(2, 4),
                       words=("RAMEN", "UDON", "SOBA", "CURRY", "MISO", "SEAFOOD"),
                       colors=("#c62828", "#f9a825", "#4e342e", "#ef6c00", "#8d6e63", "#1565c0")),
    "drink_bottle": dict(shape="bottle", w=0.066, d=0.066, h=0.21, gap=0.008, stack=1, rows=1, k=(2, 4),
                         words=("TEA", "COLA", "SODA", "COFFEE", "JUICE", "SPORT"),
                         colors=("#2e7d32", "#b71c1c", "#00acc1", "#4e342e", "#fb8c00", "#1e88e5")),
    "milk": dict(shape="carton", w=0.072, d=0.072, h=0.19, gap=0.008, stack=1, rows=1, k=(2, 4),
                 words=("MILK", "LOWFAT", "SOY", "YOGURT", "CAFE", "FRUIT"),
                 colors=("#1565c0", "#42a5f5", "#8d6e63", "#ec407a", "#6d4c41", "#ffb300")),
    "water": dict(shape="bottle", w=0.08, d=0.08, h=0.25, gap=0.008, stack=1, rows=1, k=(2, 4),
                  words=("WATER", "ALPINE", "SPRING", "MINERAL", "SPARK", "PURE"),
                  colors=("#4fc3f7", "#0288d1", "#26c6da", "#81d4fa", "#00838f", "#b3e5fc")),
    "magazine": dict(shape="magazine", w=0.21, d=0.012, h=0.28, gap=0.03, stack=1, rows=1, k=(1, 2),
                     words=("WEEKLY", "MANGA", "TRAVEL", "AUTO", "FOOD", "SPORTS"),
                     colors=("#c62828", "#283593", "#00897b", "#37474f", "#ef6c00", "#2e7d32")),
    "hot_food": dict(shape="hot_cup", w=0.085, d=0.085, h=0.09, gap=0.02, stack=1, rows=1, k=(2, 3),
                     words=("KARAAGE", "FRIES", "CHICKEN", "NIKUMAN", "CORNDOG", "KOROKKE"),
                     colors=("#e65100", "#f9a825", "#bf360c", "#eeeeee", "#8d6e63", "#d84315")),
}
SKUS_PER_CATEGORY = 6
SIGN_TEXT = {
    "onigiri": "ONIGIRI", "bento": "BENTO", "snack": "SNACKS", "candy": "CANDY",
    "cup_noodle": "CUP NOODLE", "drink_bottle": "DRINKS", "milk": "MILK & DAIRY",
    "water": "WATER", "magazine": "MAGAZINES", "hot_food": "HOT FOOD",
    "cashier": "CASHIER", "atm": "ATM", "promo": "SALE", "trash": "RECYCLE",
}
CATEGORY_COLOR = {
    "onigiri": "#2e7d32", "bento": "#2e7d32", "snack": "#d32f2f", "candy": "#f57c00",
    "cup_noodle": "#1565c0", "drink_bottle": "#1565c0", "milk": "#0277bd", "water": "#0288d1",
    "magazine": "#6d4c41", "hot_food": "#e65100", "cashier": "#2e7d32", "atm": "#37474f",
    "promo": "#c2185b", "trash": "#455a64",
}


def sku_texture(category, index):
    """Front artwork of one SKU (64x64 or 64x128), deterministic per category/index."""
    spec = CATALOG[category]
    rng = random.Random(f"tex:{category}:{index}")
    base = rgb(spec["colors"][index % len(spec["colors"])])
    word = spec["words"][index % len(spec["words"])]
    tall = spec["shape"] in ("bag", "bottle", "carton", "magazine", "box", "cup", "hot_cup")
    canvas = Canvas(64, 128 if tall else 64, base)
    h = canvas.h
    accent = shade(base, 0.55) if sum(base) > 380 else shade(base, 1.6)
    shape = spec["shape"]
    if shape == "onigiri":
        canvas.rect(0, 0, 64, 64, [244, 244, 236])                 # rice wrapper
        canvas.rect(20, 22, 44, 64, [24, 40, 30])                   # nori band
        canvas.rect(0, 46, 64, 58, base)                            # flavour strip
        canvas.text(32, 52, word[:6], 1, contrast(base))
    elif shape == "bento":
        canvas.rect(0, 0, 64, 64, [30, 32, 34])
        canvas.rect(4, 4, 30, 60, [246, 246, 238])                  # rice
        canvas.circle(17, 32, 4, [190, 30, 50])                     # umeboshi
        canvas.rect(34, 4, 60, 30, base)                            # main dish
        canvas.rect(34, 34, 60, 60, [70, 140, 50])                  # greens
        canvas.text(47, 17, word[:4], 1, contrast(base))
    elif shape == "bottle":
        canvas.rect(0, 0, 64, h, shade(base, 0.9) if category != "water" else [205, 232, 245])
        canvas.rect(0, int(h * 0.42), 64, int(h * 0.72), base)      # label band
        canvas.rect(0, int(h * 0.40), 64, int(h * 0.42), [250, 250, 250])
        canvas.text(32, int(h * 0.57), word[:6], 1, contrast(base))
        canvas.rect(0, 0, 64, int(h * 0.08), shade(base, 0.6))      # cap
    elif shape == "magazine":
        canvas.rect(0, 0, 64, 128, [240, 240, 236])
        canvas.rect(0, 0, 64, 30, base)
        canvas.text(32, 15, word[:8], 1, contrast(base))
        canvas.rect(8, 38, 56, 100, [rng.randrange(60, 220) for _ in range(3)])
        canvas.circle(32, 62, 12, [rng.randrange(120, 250) for _ in range(3)])
        for y in (106, 114):
            canvas.rect(8, y, 8 + rng.randrange(24, 48), y + 4, shade(base, 0.8))
    else:   # bag, box, carton, cup, hot_cup
        canvas.rect(0, int(h * 0.62), 64, int(h * 0.70), accent)
        canvas.circle(32, int(h * 0.38), 14 if tall else 10, accent)
        canvas.circle(32, int(h * 0.38), 9 if tall else 6, [rng.randrange(150, 256) for _ in range(3)])
        canvas.text(32, int(h * 0.82), word[:8], 1, contrast(base))
        if shape == "bag":
            canvas.rect(0, 0, 64, 8, shade(base, 0.7))              # crimp seal
    canvas.rect(0, h - 4, 4, h, shade(base, 0.85))                  # SIDE_UV block
    lid = {"cup": [236, 236, 230], "bottle": shade(base, 0.6), "hot_cup": [250, 250, 250]}
    canvas.rect(0, 0, 4, 4, lid.get(shape, shade(base, 0.85)))      # LID_UV block
    return canvas


def sign_texture(text, color):
    canvas = Canvas(512, 96, rgb(color))
    canvas.rect(0, 0, 512, 6, [250, 250, 250])
    canvas.rect(0, 90, 512, 96, [250, 250, 250])
    canvas.fit_text(256, 49, text, 470, 64, [255, 255, 255])
    canvas.rect(0, 92, 4, 96, rgb(color))
    return canvas


def floor_texture():
    """1.2 m repeat: 2x2 two-tone 0.6 m tiles with grout lines."""
    canvas = Canvas(128, 128, [226, 222, 212])
    rng = random.Random("floor")
    for ty in range(2):
        for tx in range(2):
            base = [236, 233, 224] if (tx + ty) % 2 == 0 else [205, 203, 196]
            canvas.rect(tx * 64, ty * 64, tx * 64 + 64, ty * 64 + 64, base)
            for _ in range(40):   # subtle speckle
                x, y = tx * 64 + rng.randrange(64), ty * 64 + rng.randrange(64)
                canvas.rect(x, y, x + 1, y + 1, shade(base, 0.93))
    for g in (0, 63, 64, 127):
        canvas.rect(g, 0, g + 1, 128, [160, 158, 152])
        canvas.rect(0, g, 128, g + 1, [160, 158, 152])
    return canvas


# Fixed palette for merged structure meshes (8x8 texel blocks in a 64x64
# texture, so mipmaps stay clean). One textured mesh per fixture replaces a
# dozen single-colour boxes, i.e. one draw call instead of many. Add new
# structure colours here (order is part of the asset format: append only).
PALETTE = [
    (0.88, 0.88, 0.9), (0.55, 0.56, 0.58), (0.12, 0.13, 0.14), (0.95, 0.95, 0.97),
    (0.86, 0.9, 0.93), (0.75, 0.78, 0.8), (0.4, 0.55, 0.4), (0.92, 0.9, 0.86),
    (0.33, 0.38, 0.43), (0.55, 0.38, 0.22), (0.8, 0.8, 0.8), (0.75, 0.65, 0.55),
    (0.75, 0.1, 0.12), (0.85, 0.2, 0.35), (0.35, 0.4, 0.45), (0.2, 0.45, 0.8),
    (0.9, 0.55, 0.1), (0.3, 0.6, 0.3), (0.8, 0.12, 0.12), (0.15, 0.3, 0.75),
    (0.62, 0.66, 0.7), (0.93, 0.93, 0.91), (0.86, 0.86, 0.88), (0.3, 0.32, 0.35),
    (0.2, 0.3, 0.65), (0.72, 0.56, 0.38), (0.78, 0.86, 0.9),
]


def palette_texture():
    canvas = Canvas(64, 64, [255, 0, 255])
    for i, color in enumerate(PALETTE):
        x, y = (i % 8) * 8, (i // 8) * 8
        canvas.rect(x, y, x + 8, y + 8, [round(c * 255) for c in color])
    return canvas


def palette_uv(color):
    try:
        i = PALETTE.index(tuple(color))
    except ValueError:
        raise ValueError(f"structure colour {color} missing from PALETTE") from None
    return ((i % 8) * 8 + 4) / 64, 1.0 - ((i // 8) * 8 + 4) / 64


def atlas_texture(category):
    """All SKUs of a category side by side (cell i = SKU i)."""
    cells = [sku_texture(category, i) for i in range(SKUS_PER_CATEGORY)]
    w, h = cells[0].w, cells[0].h
    atlas = Canvas(w * len(cells), h, [0, 0, 0])
    for i, cell in enumerate(cells):
        for y in range(h):
            atlas.px[y][3 * w * i:3 * w * (i + 1)] = cell.px[y]
    return atlas


def append_mesh(dst, src, offset=(0.0, 0.0, 0.0), uv=None):
    """Append src to dst, translated by offset, with optional UV remap."""
    ox, oy, oz = offset
    for face in src.f:
        points = [src.v[vi - 1] for vi, _, _ in face]
        uvs = [src.vt[ti - 1] for _, ti, _ in face]
        if uv:
            uvs = [uv(t) for t in uvs]
        normals = [src.vn[ni - 1] for _, _, ni in face]
        dst.tri([(x + ox, y + oy, z + oz) for x, y, z in points], uvs, normals)


def item_mesh(category, k, stack, rows):
    """One facing group: k items wide, `stack` high, `rows` deep. Origin at the
    group's front-centre-bottom; items extend towards +y (into the shelf)."""
    spec = CATALOG[category]
    w, d, h, gap, shape = spec["w"], spec["d"], spec["h"], spec["gap"], spec["shape"]
    mesh = Mesh()
    full = (0.0, 0.0, 1.0, 1.0)
    for r in range(rows):
        for s in range(stack):
            for i in range(k):
                x = (i - (k - 1) / 2) * (w + gap)
                y = d / 2 + r * (d + gap)
                z = s * (h + 0.002)
                top = s == stack - 1      # caps of lower stacked items are hidden
                if shape in ("bag", "box"):
                    mesh.box((x, y, z + h / 2), (w, d, h), full, SIDE_UV, bottom=False)
                elif shape == "bento":
                    mesh.box((x, y, z + h / 2), (w, d, h), (0.0, 0.0, 1.0, 0.35), SIDE_UV,
                             top_uv=full, bottom=False)
                elif shape == "carton":
                    body = h * 0.82
                    mesh.box((x, y, z + body / 2), (w, d, body), (0.0, 0.0, 1.0, 0.82), SIDE_UV, bottom=False)
                    start = len(mesh.f)
                    mesh.prism((x, y, z + body), d, w, h - body, side_uv=SIDE_UV,
                               front_uv=(SIDE_UV, SIDE_UV, SIDE_UV))
                    # turn the gable ridge to run along y like a real carton
                    mesh.transform(start, lambda p, n, x=x, y=y: (
                        (x + (p[1] - y), y - (p[0] - x), p[2]), (n[1], -n[0], n[2])))
                elif shape == "onigiri":
                    mesh.prism((x, y, z), w, d, h, side_uv=SIDE_UV)
                elif shape in ("cup", "hot_cup"):
                    r0, r1 = w * 0.40, w * 0.5
                    mesh.lathe(x, y, z, [(0.0, r0), (h, r1)], cap_uv=LID_UV, top_cap=top)
                elif shape == "bottle":
                    R = w / 2
                    profile = [(0.0, 0.92 * R), (0.62 * h, R), (h, 0.36 * R)]
                    mesh.lathe(x, y, z, profile, cap_uv=LID_UV)
                elif shape == "magazine":
                    start = len(mesh.f)
                    mesh.box((x, y, z + h / 2), (w, d, h), full, SIDE_UV)
                    tilt = math.radians(14)   # lean back against the rack
                    c, sn = math.cos(tilt), math.sin(tilt)
                    mesh.transform(start, lambda p, n, y0=y - d / 2, z0=z, c=c, sn=sn: (
                        (p[0], y0 + (p[1] - y0) * c + (p[2] - z0) * sn, z0 - (p[1] - y0) * sn + (p[2] - z0) * c),
                        (n[0], n[1] * c + n[2] * sn, -n[1] * sn + n[2] * c)))
                else:
                    raise ValueError(shape)
    return mesh


def group_width(category, k):
    spec = CATALOG[category]
    return k * spec["w"] + (k - 1) * spec["gap"]


# ───────────────────────────────── world model ───────────────────────────────

class Material:
    def __init__(self, color, alpha=1.0, emissive=None, texture=None, specular=0.15):
        self.color, self.alpha, self.emissive, self.texture = color, alpha, emissive, texture
        self.specular = specular

    def sdf(self):
        r, g, b = self.color
        out = [f"<ambient>{fvec((r, g, b, self.alpha))}</ambient>",
               f"<diffuse>{fvec((r, g, b, self.alpha))}</diffuse>",
               f"<specular>{fvec((self.specular,) * 3 + (1,))}</specular>"]
        if self.emissive:
            out.append(f"<emissive>{fvec(tuple(self.emissive) + (1,))}</emissive>")
        if self.texture:
            out.append(f"<pbr><metal><albedo_map>{ASSET_URI}/materials/textures/{self.texture}"
                       "</albedo_map><metalness>0</metalness><roughness>0.8</roughness></metal></pbr>")
        return "<material>" + "".join(out) + "</material>"


WHITE_METAL = Material((0.88, 0.88, 0.9))
GREY = Material((0.55, 0.56, 0.58))
DARK = Material((0.12, 0.13, 0.14))
GLASS = Material((0.7, 0.88, 1.0), alpha=0.25, specular=0.6)
FROSTED = Material((0.78, 0.86, 0.9))
TEXTURED = (1.0, 1.0, 1.0)


class Part:
    """A visual or collision primitive in a fixture's canonical frame
    (a along the front, b towards the back, z up, front face at -b)."""

    def __init__(self, name, center, size=None, material=None, mesh=None, yaw=0.0,
                 cylinder=None, label=None, collision=False, visual=True, scale=None):
        self.name, self.center, self.size, self.material = name, center, size, material
        self.mesh, self.yaw, self.cylinder, self.label = mesh, yaw, cylinder, label
        self.collision, self.visual, self.scale = collision, visual, scale

    def local_bounds(self, meshes):
        if self.mesh:
            lo, hi = meshes[self.mesh.rsplit("/", 1)[1][:-len(".obj")]].bounds()
            sc = self.scale or (1, 1, 1)
            lo, hi = [l * s for l, s in zip(lo, sc)], [h * s for h, s in zip(hi, sc)]
            # yaw (multiples of 90 deg only for bounds purposes)
            corners = [(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
            c, s = round(math.cos(self.yaw), 9), round(math.sin(self.yaw), 9)
            xs = [c * x - s * y for x, y in corners]
            ys = [s * x + c * y for x, y in corners]
            return ((min(xs), min(ys), lo[2]), (max(xs), max(ys), hi[2]))
        if self.cylinder:
            r, l = self.cylinder
            return ((-r, -r, -l / 2), (r, r, l / 2))
        sx, sy, sz = self.size
        if abs(math.sin(self.yaw)) > 0.5:
            sx, sy = sy, sx
        return ((-sx / 2, -sy / 2, -sz / 2), (sx / 2, sy / 2, sz / 2))


class Fixture:
    def __init__(self, spec):
        self.spec = spec
        self.name, self.type = spec["name"], spec["type"]
        self.x, self.y = spec["pose"][0], spec["pose"][1]
        self.facing = spec["facing"]
        sx, sy, self.H = spec["size"]
        self.L, self.D = canonical_dims(self.facing, sx, sy)
        self.params = spec.get("params", {}) or {}
        cat = spec.get("category")
        self.categories = cat if isinstance(cat, list) else ([cat] if cat else [])
        self.parts, self.products = [], []

    def world_offset(self, a, b):
        return rot(self.facing, a, b)


class World:
    def __init__(self, layout, scenario=None, pedestrians=False):
        self.layout, self.scenario, self.pedestrians = layout, scenario, pedestrians
        self.meshes, self.textures = {}, {}
        self.models = []           # SDF strings
        self.collision_boxes = []  # (model, name, (cx,cy,cz), (sx,sy,sz), yaw) world frame
        self.visual_boxes = []     # (model, name, lo, hi) world AABBs (for checks)
        self.footprints = {}       # model -> list of (xmin,xmax,ymin,ymax)
        self.product_counts = {}
        self.rng_seed = layout.get("seed", 0)
        app = layout.get("appearance", {}) or {}
        self.products = bool(app.get("products", True))
        # 'level': one visual per shelf level and category (atlas texture,
        #          few draw calls; default for navigation experiments).
        # 'facing': one visual per facing group of one SKU (per-facing boxes
        #          for detection datasets; ~3x more draw calls).
        self.granularity = app.get("product_granularity", "level")
        if self.granularity not in ("level", "facing"):
            raise ValueError("appearance.product_granularity must be 'level' or 'facing'")

    # assets -----------------------------------------------------------------
    def mesh(self, name, builder):
        if name not in self.meshes:
            self.meshes[name] = builder()
        return f"{ASSET_URI}/meshes/{name}.obj"

    def texture(self, name, builder):
        if name not in self.textures:
            self.textures[name] = builder()
        return name


# ───────────────────────────── fixture builders ──────────────────────────────

def _sign_part(world, fx, key, z, width, height=0.22, b=0.0, double=True):
    """Hanging category sign (textured board, readable from both sides)."""
    text = SIGN_TEXT.get(key, key.upper())
    color = CATEGORY_COLOR.get(key, "#455a64")
    tex = world.texture(f"sign_{key}.png", lambda: sign_texture(text, color))

    def board():
        """Unit board (1 x 0.03 x 1): textured front (-y) and, if double, a
        mirrored textured back (+y) so the text reads correctly from both sides."""
        m = Mesh()
        x0, x1, y0, y1, z0, z1 = -0.5, 0.5, -0.015, 0.015, -0.5, 0.5
        edge = [(1.5 / 512, 1.5 / 96)] * 4
        m.quad([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
               [(0, 0), (1, 0), (1, 1), (0, 1)], (0, -1, 0))
        m.quad([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)],
               [(0, 0), (1, 0), (1, 1), (0, 1)] if double else edge, (0, 1, 0))
        m.quad([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], edge, (-1, 0, 0))
        m.quad([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], edge, (1, 0, 0))
        m.quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], edge, (0, 0, 1))
        m.quad([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], edge, (0, 0, -1))
        return m
    uri = world.mesh("sign_board_double" if double else "sign_board", board)
    fx.parts.append(Part(f"sign_{key}", (0, b, z), mesh=uri, scale=(width, 1.0, height),
                         material=Material(TEXTURED, texture=tex)))


LEVEL_TEMPLATES = 4   # distinct arrangements per (category, level size)


def _plan_level(rng, category, span, stack, rows):
    """Facing groups along [0, span]: list of (centre a, k, sku)."""
    spec = CATALOG[category]
    groups, a = [], 0.0
    while True:
        k = rng.randint(*spec["k"])
        while k > spec["k"][0] and a + group_width(category, k) > span:
            k -= 1
        width = group_width(category, k)
        if a + width > span + 1e-9:
            break
        if rng.random() < 0.07:          # an empty facing (sold out) now and then
            a += width + spec["gap"]
            continue
        groups.append((a + width / 2, k, rng.randrange(SKUS_PER_CATEGORY)))
        a += width + spec["gap"] * 1.5
    return groups


def _fill_level(world, fx, rng, category, level_index, z, a_min, a_max, b_front, depth, clear):
    """Populate one shelf level with products of one category."""
    spec = CATALOG[category]
    stack = spec["stack"]
    while stack > 1 and stack * (spec["h"] + 0.002) > clear - 0.02:
        stack -= 1
    if spec["h"] > clear - 0.01:
        return
    rows = max(1, min(spec["rows"], int((depth + spec["gap"]) // (spec["d"] + spec["gap"]))))
    span = round(a_max - a_min, 4)
    label = LABELS[category]
    if world.granularity == "facing":
        for g, (a, k, sku) in enumerate(_plan_level(rng, category, span, stack, rows)):
            uri = world.mesh(f"{category}_k{k}_s{stack}_r{rows}",
                             lambda k=k: item_mesh(category, k, stack, rows))
            tex = world.texture(f"{category}_{sku}.png", lambda sku=sku: sku_texture(category, sku))
            fx.products.append(Part(f"L{level_index}_g{g}_{category}_{sku}", (a_min + a, b_front, z),
                                    mesh=uri, material=Material(TEXTURED, texture=tex), label=label))
            world.product_counts[category] = world.product_counts.get(category, 0) + k * stack * rows
        return
    # 'level': the whole level is one mesh from a reusable template, so meshes
    # are shared between levels, fixtures and layouts (small asset library).
    template = rng.randrange(LEVEL_TEMPLATES)
    key = f"{category}:{fmt(span)}:{stack}:{rows}:{template}"
    groups = _plan_level(random.Random(f"level:{key}"), category, span, stack, rows)
    if not groups:
        return

    def build():
        mesh = Mesh()
        cells = SKUS_PER_CATEGORY
        for a, k, sku in groups:
            def uv(t, sku=sku):   # into the SKU's atlas cell, half a texel inset
                return ((sku + 0.008 + 0.984 * min(1.0, max(0.0, t[0]))) / cells, t[1])
            append_mesh(mesh, item_mesh(category, k, stack, rows), (a, 0.0, 0.0), uv)
        return mesh
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    uri = world.mesh(f"level_{category}_{digest}", build)
    tex = world.texture(f"atlas_{category}.png", lambda: atlas_texture(category))
    fx.products.append(Part(f"L{level_index}_{category}", (a_min, b_front, z), mesh=uri,
                            material=Material(TEXTURED, texture=tex), label=label))
    world.product_counts[category] = (world.product_counts.get(category, 0)
                                      + sum(k for _, k, _ in groups) * stack * rows)


def build_shelf(world, fx, rng):
    """Single-sided gondola shelf. Collision boxes match the legacy hand-written
    shelves: back panel + three planks (legacy levels 0.28/0.78/1.28 m)."""
    L, D, H = fx.L, fx.D, fx.H
    levels = fx.params.get("levels") or _default_levels(H)
    panel_t = 0.06
    panel_b = D / 2 - 0.005
    fx.parts.append(Part("back_panel", (0, panel_b, H / 2), (L, panel_t, H), WHITE_METAL, collision=True))
    names = ["plank_bottom", "plank_mid", "plank_top"] if len(levels) == 3 else \
        [f"plank_{i}" for i in range(len(levels))]
    for name, z in zip(names, levels):
        fx.parts.append(Part(name, (0, 0, z), (L, D, 0.03), WHITE_METAL, collision=True))
        # price rail on the plank lip (inside the plank footprint)
        fx.parts.append(Part(f"{name}_rail", (0, -D / 2 + 0.006, z - 0.005), (L, 0.012, 0.045),
                             Material((0.95, 0.95, 0.97))))
    side_t = 0.02
    for side, a in (("left", -L / 2 + side_t / 2), ("right", L / 2 - side_t / 2)):
        fx.parts.append(Part(f"end_{side}", (a, 0.02, H / 2), (side_t, D - 0.04, H), GREY))
    kick = levels[0] - 0.015
    fx.parts.append(Part("kick_plate", (0, -D / 2 + 0.05, kick / 2), (L - 0.04, 0.02, kick), DARK))
    categories = fx.categories or ["snack"]
    a_min, a_max = -L / 2 + 0.04, L / 2 - 0.04
    for i, z in enumerate(levels):
        surface = z + 0.015
        top = levels[i + 1] - 0.015 if i + 1 < len(levels) else surface + 0.32
        category = categories[i % len(categories)]
        _fill_level(world, fx, rng, category, i, surface, a_min, a_max, -D / 2 + 0.02,
                    panel_b - panel_t / 2 - (-D / 2 + 0.02) - 0.01, top - surface)
    if fx.params.get("sign", True):
        _sign_part(world, fx, categories[0], fx.params.get("sign_height", 2.25),
                   min(1.6, L * 0.6), b=0.0)


def _default_levels(H):
    if abs(H - 1.5) < 1e-9:
        return [0.28, 0.78, 1.28]
    n = max(2, int((H - 0.25) // 0.42) + 1)
    return [round(0.25 + i * (H - 0.35) / (n - 1), 3) for i in range(n)]


def build_fridge(world, fx, rng):
    """Reach-in fridge: one solid collision box (legacy), hollow visual cabinet
    with glass door so products are visible."""
    L, D, H = fx.L, fx.D, fx.H
    fx.parts.append(Part("body", (0, 0, H / 2), (L, D, H), visual=False, collision=True))
    shell = Material((0.86, 0.9, 0.93))
    t = 0.03
    fx.parts += [
        Part("back", (0, D / 2 - t / 2, H / 2), (L, t, H), shell),
        Part("side_l", (-L / 2 + t / 2, 0, H / 2), (t, D, H), shell),
        Part("side_r", (L / 2 - t / 2, 0, H / 2), (t, D, H), shell),
        Part("top", (0, 0, H - 0.05), (L, D, 0.1), shell),
        Part("base", (0, 0, 0.06), (L, D, 0.12), DARK),
        Part("inner_light", (0, -D / 2 + 0.06, H - 0.11), (L - 2 * t, 0.03, 0.02),
             Material((1, 1, 1), emissive=(0.9, 0.95, 1.0))),
        # Door: frame only. A full-height transparent pane (legacy) costs blended
        # overdraw in every camera frame and is nearly invisible at alpha 0.25.
        Part("door_top", (0, -0.36, H - 0.115), (L - 0.05, 0.03, 0.03), GREY),
        Part("door_bottom", (0, -0.36, 0.115), (L - 0.05, 0.03, 0.03), GREY),
        Part("door_frame_l", (-L / 2 + 0.015, -0.36, H / 2), (0.03, 0.03, H - 0.2), GREY),
        Part("door_frame_r", (L / 2 - 0.015, -0.36, H / 2), (0.03, 0.03, H - 0.2), GREY),
        Part("handle", (L / 2 - 0.08, -0.385, H * 0.55), (0.02, 0.02, 0.45), GREY),
    ]
    levels = fx.params.get("levels") or [0.12, 0.52, 0.92, 1.32]
    category = (fx.categories or ["drink_bottle"])[0]
    for i, z in enumerate(levels):
        if i > 0:
            fx.parts.append(Part(f"rack_{i}", (0, 0.0, z - 0.01), (L - 2 * t, D - 0.06, 0.02),
                                 Material((0.75, 0.78, 0.8))))
        top = levels[i + 1] - 0.02 if i + 1 < len(levels) else H - 0.14
        _fill_level(world, fx, rng, category, i, z, -L / 2 + t + 0.02, L / 2 - t - 0.02,
                    -D / 2 + 0.06, D - 0.14, top - z)
    _sign_part(world, fx, category, H + 0.06, L - 0.02, height=0.12, b=-D / 2 + 0.04, double=False)


def build_counter(world, fx, rng):
    L, D, H = fx.L, fx.D, fx.H
    fx.parts.append(Part("counter_top", (0, 0, H / 2), (L, D, H), visual=False, collision=True))
    fx.parts += [
        Part("cabinet", (0, 0, (H - 0.04) / 2), (L, D, H - 0.04), Material((0.4, 0.55, 0.4))),
        Part("worktop", (0, 0, H - 0.02), (L, D, 0.04), Material((0.92, 0.9, 0.86))),
        Part("register", (0, 0.1, H + 0.09), (0.35, 0.3, 0.18), DARK),
        Part("monitor", (0, -0.05, H + 0.32), (0.38, 0.04, 0.26), DARK),
        Part("card_reader", (0.25, -D / 2 + 0.12, H + 0.04), (0.1, 0.15, 0.08), GREY),
    ]
    _sign_part(world, fx, "cashier", 1.85, min(L, 1.2), height=0.25)


def build_atm(world, fx, rng):
    L, D, H = fx.L, fx.D, fx.H
    fx.parts.append(Part("body", (0, 0, H / 2), (L, D, H), Material((0.33, 0.38, 0.43)), collision=True))
    fx.parts += [
        Part("screen", (0, -D / 2 - 0.005, H * 0.68), (L * 0.6, 0.01, 0.3),
             Material((0.05, 0.15, 0.5), emissive=(0.05, 0.2, 0.5))),
        Part("keypad", (0, -D / 2 - 0.005, H * 0.5), (L * 0.35, 0.01, 0.14), DARK),
    ]
    _sign_part(world, fx, "atm", H + 0.15, L, height=0.2, b=0.0)


def build_hot_counter(world, fx, rng):
    L, D, H = fx.L, fx.D, fx.H
    fx.parts.append(Part("counter", (0, 0, H / 2), (L, D, H), Material((0.55, 0.38, 0.22)), collision=True))
    case_h = 0.32
    fx.parts += [
        Part("case_base", (0, 0, H + 0.01), (L - 0.04, D - 0.04, 0.02), Material((0.8, 0.8, 0.8))),
        Part("case_glass", (0, 0, H + case_h / 2), (L - 0.05, D - 0.05, case_h), GLASS),
        Part("case_lamp", (0, 0, H + case_h + 0.01), (L - 0.05, D - 0.05, 0.02),
             Material((1.0, 0.75, 0.4), emissive=(0.9, 0.5, 0.2))),
    ]
    _fill_level(world, fx, rng, "hot_food", 0, H + 0.02, -L / 2 + 0.06, L / 2 - 0.06,
                -D / 2 + 0.06, D - 0.12, case_h - 0.04)
    _sign_part(world, fx, "hot_food", H + case_h + 0.35, min(1.2, L), height=0.2)


def build_magazine_rack(world, fx, rng):
    """Legacy rack: only the back board collides; three shelves at 0.5/1.0/1.5 m
    (above the LiDAR plane) project 0.35 m towards the front."""
    L, D, H = fx.L, fx.D, fx.H
    wood = Material((0.75, 0.65, 0.55))
    fx.parts.append(Part("back", (0, 0, H / 2), (L, D, H), wood, collision=True))
    depth = fx.params.get("shelf_depth", 0.35)
    offset = fx.params.get("shelf_offset", -0.12)
    for i, z in enumerate(fx.params.get("levels") or [0.5, 1.0, 1.5]):
        fx.parts.append(Part(f"shelf{i + 1}", (0, offset, z), (L, depth, 0.03), wood))
        fx.parts.append(Part(f"lip{i + 1}", (0, offset - depth / 2 + 0.01, z + 0.03), (L, 0.015, 0.04), wood))
        _fill_level(world, fx, rng, "magazine", i, z + 0.015, -L / 2 + 0.05, L / 2 - 0.05,
                    -D / 2 - 0.13, 0.1, 0.45)
    _sign_part(world, fx, "magazine", H + 0.45, min(1.6, L * 0.6), height=0.22)


def build_rope(world, fx, rng):
    """Checkout queue rope: two posts plus the rope. The rope is at 0.85-0.95 m,
    so a 2D LiDAR at 0.33 m does not see it (intentional hard case)."""
    L, D, H = fx.L, fx.D, fx.H
    post = min(0.3, D)
    for side, a in (("a", -L / 2 + post / 2), ("b", L / 2 - post / 2)):
        fx.parts.append(Part(f"post_{side}", (a, 0, H / 2), (post, post, H), visual=False, collision=True))
        fx.parts.append(Part(f"base_{side}", (a, 0, 0.015), cylinder=(post / 2, 0.03), material=DARK))
        fx.parts.append(Part(f"pole_{side}", (a, 0, H / 2), cylinder=(0.025, H), material=GREY))
    fx.parts.append(Part("rope", (0, 0, H - 0.1), (L - post, 0.04, 0.1), visual=False, collision=True))
    fx.parts.append(Part("rope_v", (0, 0, H - 0.1), (L - post, 0.03, 0.05), Material((0.75, 0.1, 0.12))))


def build_promo_stand(world, fx, rng):
    L, D, H = fx.L, fx.D, fx.H
    table_h = fx.params.get("table_height", 0.75)
    fx.parts.append(Part("body", (0, 0, table_h / 2), (L, D, table_h), Material((0.85, 0.2, 0.35)), collision=True))
    fx.parts.append(Part("pole", (0, D / 2 - 0.04, (H + table_h) / 2), cylinder=(0.015, H - table_h), material=GREY))
    category = (fx.categories or ["snack"])[0]
    _fill_level(world, fx, rng, category, 0, table_h, -L / 2 + 0.03, L / 2 - 0.03, -D / 2 + 0.03,
                D - 0.12, 0.35)
    _sign_part(world, fx, "promo", H, min(0.8, L), height=0.25, b=D / 2 - 0.04)


def build_trash_bin(world, fx, rng):
    L, D, H = fx.L, fx.D, fx.H
    fx.parts.append(Part("body", (0, 0, H / 2), (L, D, H), Material((0.35, 0.4, 0.45)), collision=True))
    for i, color in enumerate(((0.2, 0.45, 0.8), (0.9, 0.55, 0.1), (0.3, 0.6, 0.3))):
        a = -L / 2 + L * (i + 0.5) / 3
        fx.parts.append(Part(f"slot_{i}", (a, -D / 2 - 0.003, H * 0.8), (L / 3 - 0.06, 0.006, 0.12),
                             Material(color)))


def build_basket_stack(world, fx, rng):
    L, D, H = fx.L, fx.D, fx.H
    fx.parts.append(Part("stack", (0, 0, H / 2), (L, D, H), visual=False, collision=True))
    n = max(2, int(H / 0.1))
    for i in range(n):
        color = (0.8, 0.12, 0.12) if i % 2 == 0 else (0.15, 0.3, 0.75)
        fx.parts.append(Part(f"basket_{i}", (0, 0, (i + 0.5) * H / n), (L, D, H / n - 0.01), Material(color)))


BUILDERS = {
    "shelf": build_shelf, "endcap": build_shelf, "fridge": build_fridge,
    "counter": build_counter, "atm": build_atm, "hot_counter": build_hot_counter,
    "magazine_rack": build_magazine_rack, "checkout_queue_rope": build_rope,
    "promo_stand": build_promo_stand, "trash_bin": build_trash_bin,
    "basket_stack": build_basket_stack,
}


# ─────────────────────────────── SDF emission ────────────────────────────────

LABEL_PLUGIN = ('<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                '<label>{}</label></plugin>')


def geometry_sdf(part):
    if part.mesh:
        scale = f"<scale>{fvec(part.scale)}</scale>" if part.scale else ""
        return f"<geometry><mesh><uri>{part.mesh}</uri>{scale}</mesh></geometry>"
    if part.cylinder:
        return (f"<geometry><cylinder><radius>{fmt(part.cylinder[0])}</radius>"
                f"<length>{fmt(part.cylinder[1])}</length></cylinder></geometry>")
    return f"<geometry><box><size>{fvec(part.size)}</size></box></geometry>"


def visual_sdf(name, pose, part):
    extra = ""
    if part.material and part.material.alpha < 1.0:
        extra += f"<transparency>{fmt(1.0 - part.material.alpha)}</transparency>"
    label = LABEL_PLUGIN.format(part.label) if part.label is not None else ""
    return (f'      <visual name="{name}"><pose>{fvec(pose)}</pose>{geometry_sdf(part)}'
            f'{part.material.sdf() if part.material else ""}<cast_shadows>false</cast_shadows>'
            f'{extra}{label}</visual>')


def merge_parts(world, parts, prefix):
    """Merge plain parts into few meshes (one draw call each).

    gz-rendering gives every visual its own material, i.e. one draw call per
    visual and render pass (camera + every gpu_lidar), which dominates the
    cost with software rendering. Opaque single-colour boxes/cylinders become
    one mesh coloured through the shared palette texture; transparent or
    emissive ones are merged per material. Meshes are named by content hash,
    so identical fixtures and layouts share them. Textured meshes and rotated
    parts are returned unchanged."""
    palette, by_material, rest = [], {}, []
    for part in parts:
        m = part.material
        if not part.visual or part.mesh or part.yaw or m is None or m.texture:
            rest.append(part)
        elif m.alpha == 1.0 and not m.emissive and tuple(m.color) in PALETTE:
            palette.append(part)
        else:
            key = (tuple(m.color), m.alpha, tuple(m.emissive or ()), m.specular)
            by_material.setdefault(key, []).append(part)

    def mesh_of(group, uv):
        mesh = Mesh()
        for part in group:
            if part.cylinder:
                r, l = part.cylinder
                cx, cy, cz = part.center
                mesh.lathe(cx, cy, cz - l / 2, [(0.0, r), (l, r)], segments=10, cap_uv=uv(part))
            else:
                mesh.box(part.center, part.size, side_uv=uv(part))
        return mesh

    merged = []
    groups = [(palette, lambda part: palette_uv(part.material.color), None)]
    groups += [(group, lambda part: (0.5, 0.5), group[0].material) for group in by_material.values()]
    for index, (group, uv, material) in enumerate(groups):
        if not group:
            continue
        if len(group) == 1 and material is not None:
            merged.append(group[0])
            continue
        mesh = mesh_of(group, uv)
        digest = hashlib.sha1(mesh.obj("")).hexdigest()[:12]
        uri = world.mesh(f"struct_{prefix}_{digest}", lambda mesh=mesh: mesh)
        if material is None:
            tex = world.texture("palette.png", palette_texture)
            material = Material(TEXTURED, texture=tex)
        merged.append(Part(f"structure_{index}", (0.0, 0.0, 0.0), mesh=uri, material=material))
    return merged + rest


def emit_fixture(world, fx):
    """Fixture model (collisions + structure, label 30) and a separate product model."""
    yaw = FACING_YAW[fx.facing]
    lines = [f'  <model name="{fx.name}">', "    <static>true</static>",
             f"    <pose>{fvec((fx.x, fx.y, 0, 0, 0, 0))}</pose>", '    <link name="link">']
    footprints = []
    for part in fx.parts:
        a, b = fx.world_offset(part.center[0], part.center[1])
        z = part.center[2]
        if part.collision:
            sx, sy = (part.size[0], part.size[1]) if fx.facing in ("-y", "+y") else (part.size[1], part.size[0])
            lines.append(f'      <collision name="{part.name}"><pose>{fvec((a, b, z, 0, 0, 0))}</pose>'
                         f"<geometry><box><size>{fvec((sx, sy, part.size[2]))}</size></box></geometry>"
                         "</collision>")
            cx, cy = fx.x + a, fx.y + b
            world.collision_boxes.append((fx.name, part.name, (cx, cy, z), (sx, sy, part.size[2]), 0.0))
            footprints.append((cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2))
        if part.visual:   # checks use the individual parts, emission the merged ones
            _record_visual(world, fx.name, part, (fx.x + a, fx.y + b, z), yaw)
    for part in merge_parts(world, fx.parts, fx.type):
        if not part.visual:
            continue
        a, b = fx.world_offset(part.center[0], part.center[1])
        vname = f"{part.name}_visual" if part.collision else part.name  # SDF: unique sibling names
        lines.append(visual_sdf(vname, (a, b, part.center[2], 0, 0, yaw + part.yaw), part))
    lines += ["    </link>", "    " + LABEL_PLUGIN.format(LABELS["fixture"]), "  </model>"]
    world.models.append("\n".join(lines))
    world.footprints[fx.name] = footprints
    if fx.products and world.products:
        lines = [f'  <model name="{fx.name}__products">', "    <static>true</static>",
                 f"    <pose>{fvec((fx.x, fx.y, 0, 0, 0, yaw))}</pose>", '    <link name="link">']
        for part in fx.products:
            lines.append(visual_sdf(part.name, part.center + (0, 0, 0), part))
            a, b = fx.world_offset(part.center[0], part.center[1])
            _record_visual(world, fx.name, part, (fx.x + a, fx.y + b, part.center[2]), yaw)
        lines += ["    </link>", "  </model>"]
        world.models.append("\n".join(lines))


def _record_visual(world, model, part, origin, yaw):
    """World AABB of a visual (fixture yaws are multiples of 90 degrees)."""
    lo, hi = part.local_bounds(world.meshes)
    c, s = round(math.cos(yaw), 9), round(math.sin(yaw), 9)
    xs = [c * x - s * y for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    ys = [s * x + c * y for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    ox, oy, oz = origin
    world.visual_boxes.append((model, part.name, (ox + min(xs), oy + min(ys), oz + lo[2]),
                               (ox + max(xs), oy + max(ys), oz + hi[2])))


def simple_model(world, name, pose, parts, label=None, record=True):
    """Static model from world-frame parts (walls, decor, obstacles)."""
    lines = [f'  <model name="{name}">', "    <static>true</static>",
             f"    <pose>{fvec(pose)}</pose>", '    <link name="link">']
    yaw = pose[5]
    collisions = [part for part in parts if part.collision]
    visuals = merge_parts(world, [part for part in parts if part.visual], "decor")
    for part in collisions + visuals:
        pp = part.center + (0, 0, part.yaw)
        if part.collision:
            lines.append(f'      <collision name="{part.name}"><pose>{fvec(pp)}</pose>'
                         f"<geometry><box><size>{fvec(part.size)}</size></box></geometry></collision>")
            if record:
                c, s = math.cos(yaw), math.sin(yaw)
                cx = pose[0] + c * part.center[0] - s * part.center[1]
                cy = pose[1] + s * part.center[0] + c * part.center[1]
                world.collision_boxes.append((name, part.name, (cx, cy, pose[2] + part.center[2]),
                                              tuple(part.size), yaw + part.yaw))
        if part.visual and part in visuals:
            lines.append(visual_sdf(f"{part.name}_visual" if part.collision else part.name, pp, part))
    lines.append("    </link>")
    if label is not None:
        lines.append("    " + LABEL_PLUGIN.format(label))
    lines.append("  </model>")
    world.models.append("\n".join(lines))


def build_structure(world):
    layout = world.layout
    w = layout["walls"]
    t, H = w["thickness"], w["height"]
    x0, x1, y0, y1 = w["x_min"], w["x_max"], w["y_min"], w["y_max"]
    door0, door1 = w["door"]["x_min"], w["door"]["x_max"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    app = layout.get("appearance", {}) or {}
    lower = Material((0.62, 0.66, 0.7))
    upper = Material((0.93, 0.93, 0.91))

    def wall(name, pos, size, window=False):
        """Wall: one collision box; two-tone visual slices of the same footprint."""
        sx, sy = size
        parts = [Part("c", (0, 0, 0), (sx, sy, H), visual=False, collision=True)]
        base_h = 1.0
        parts.append(Part("lower", (0, 0, base_h / 2 - H / 2), (sx, sy, base_h), lower))
        if window:
            win_h = 1.4
            # frosted storefront glass: opaque (cheap, merges into the wall mesh)
            parts.append(Part("window", (0, 0, base_h + win_h / 2 - H / 2), (sx, sy, win_h), FROSTED))
            parts.append(Part("upper", (0, 0, (base_h + win_h + H) / 2 - H / 2),
                              (sx, sy, H - base_h - win_h), upper))
        else:
            parts.append(Part("upper", (0, 0, (base_h + H) / 2 - H / 2), (sx, sy, H - base_h), upper))
        simple_model(world, name, (pos[0], pos[1], H / 2, 0, 0, 0), parts)

    # floor: collision plane (legacy 20 x 20 for the default store) + tiled visual
    fsx, fsy = x1 - x0 + 1.8, y1 - y0 + 1.8
    floor_parts = []
    lines = ['  <model name="floor">', "    <static>true</static>",
             f"    <pose>{fvec((cx, cy, 0, 0, 0, 0))}</pose>", '    <link name="link">',
             f'      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>{fvec((fsx, fsy))}'
             "</size></plane></geometry></collision>"]
    if app.get("floor", "tiles") == "tiles":
        tex = world.texture("floor_tiles.png", floor_texture)
        name = f"floor_{fmt(fsx)}x{fmt(fsy)}".replace(".", "p")

        def floor_mesh(fsx=fsx, fsy=fsy):
            m = Mesh()
            rep_x, rep_y = fsx / 1.2, fsy / 1.2
            m.quad([(-fsx / 2, -fsy / 2, 0), (fsx / 2, -fsy / 2, 0), (fsx / 2, fsy / 2, 0), (-fsx / 2, fsy / 2, 0)],
                   [(0, 0), (rep_x, 0), (rep_x, rep_y), (0, rep_y)], (0, 0, 1))
            return m
        uri = world.mesh(name, floor_mesh)
        floor_parts.append(Part("v", (0, 0, 0), mesh=uri, material=Material(TEXTURED, texture=tex, specular=0.25)))
    else:
        floor_parts.append(Part("v", (0, 0, 0), (fsx, fsy, 0.001), Material((0.86, 0.86, 0.88))))
    for part in floor_parts:
        lines.append(visual_sdf(part.name, part.center + (0, 0, 0), part))
    lines += ["    </link>", "  </model>"]
    world.models.append("\n".join(lines))

    wall("wall_back", (cx, y1), (x1 - x0, t))
    wall("wall_left", (x0, cy), (t, y1 - y0))
    wall("wall_right", (x1, cy), (t, y1 - y0))
    left_w, right_w = door0 - (x0 + t / 2), (x1 - t / 2) - door1
    wall("wall_front_left", ((x0 + t / 2 + door0) / 2, y0), (left_w, t), window=True)
    wall("wall_front_right", ((door1 + x1 - t / 2) / 2, y0), (right_w, t), window=True)

    # automatic sliding door: two glass leaves (visual only, as in the legacy world)
    gap = door1 - door0
    leaf = 0.3 * gap
    for name, x in (("glass_left", door0 + 0.2 * gap), ("glass_right", door1 - 0.2 * gap)):
        simple_model(world, name, (x, y0 + 0.05, 1.3, 0, 0, 0), [Part("v", (0, 0, 0), (leaf, 0.05, 2.6), GLASS)])
    simple_model(world, "door_header", ((door0 + door1) / 2, y0, (2.6 + H) / 2, 0, 0, 0),
                 [Part("v", (0, 0, 0), (gap, t, H - 2.6), Material((0.3, 0.32, 0.35)))])
    simple_model(world, "entrance_mat", ((door0 + door1) / 2, y0 + 0.5, 0.005, 0, 0, 0),
                 [Part("v", (0, 0, 0), (gap - 0.2, 0.8, 0.01), Material((0.2, 0.3, 0.65)))])

    if app.get("ceiling", True):
        def ceiling_mesh(sx=x1 - x0, sy=y1 - y0):
            m = Mesh()   # single-sided, faces down: invisible from above in the GUI
            m.quad([(-sx / 2, -sy / 2, 0), (-sx / 2, sy / 2, 0), (sx / 2, sy / 2, 0), (sx / 2, -sy / 2, 0)],
                   [(0.02, 0.02)] * 4, (0, 0, -1))
            return m
        name = f"ceiling_{fmt(x1 - x0)}x{fmt(y1 - y0)}".replace(".", "p")
        uri = world.mesh(name, ceiling_mesh)
        parts = [Part("v", (0, 0, 0), mesh=uri, material=Material((0.96, 0.96, 0.95)))]
        for i, (lx, ly) in enumerate(app.get("ceiling_panels", app.get("point_lights", []))):
            parts.append(Part(f"panel_{i}", (lx - cx, ly - cy, -0.02), (1.2, 0.3, 0.03),
                              Material((1, 1, 1), emissive=(1, 1, 0.97))))
        simple_model(world, "ceiling", (cx, cy, H - 0.001, 0, 0, 0), parts)

    sp = layout["spawn"]
    lines = ['  <model name="robot_spawn_marker">', "    <static>true</static>",
             f"    <pose>{fvec((sp['x'], sp['y'], 0.002, 0, 0, 0))}</pose>", '    <link name="link">',
             visual_sdf("v", (0, 0, 0, 0, 0, 0), Part("v", (0, 0, 0), cylinder=(0.25, 0.004),
                                                      material=Material((0.1, 0.3, 1.0), alpha=0.7))),
             "    </link>", "  </model>"]
    world.models.append("\n".join(lines))


def person_parts(color):
    """Simple standing person (visual) with one collision box, ~1.65 m tall."""
    skin, dark = Material((0.87, 0.72, 0.6)), Material((0.15, 0.15, 0.2))
    shirt = Material(color)
    return [
        Part("body_c", (0, 0, 0.85), (0.44, 0.28, 1.7), visual=False, collision=True),
        Part("leg_l", (0, -0.09, 0.42), cylinder=(0.07, 0.84), material=dark),
        Part("leg_r", (0, 0.09, 0.42), cylinder=(0.07, 0.84), material=dark),
        Part("torso", (0, 0, 1.13), (0.24, 0.42, 0.58), shirt),
        Part("arm_l", (0, -0.25, 1.1), cylinder=(0.05, 0.6), material=shirt),
        Part("arm_r", (0, 0.25, 1.1), cylinder=(0.05, 0.6), material=shirt),
        Part("head", (0, 0, 1.55), cylinder=(0.11, 0.22), material=skin),
    ]


def add_scenario(world):
    scenario = world.scenario
    for obstacle in scenario.get("static_obstacles", []) or []:
        x, y, yaw = obstacle["pose"]
        sx, sy, sz = obstacle["size"]
        parts = [Part("c", (0, 0, sz / 2), (sx, sy, sz), visual=False, collision=True),
                 Part("v", (0, 0, sz / 2), (sx, sy, sz), Material((0.72, 0.56, 0.38)))]
        simple_model(world, f"obstacle_{obstacle['name']}", (x, y, 0, 0, 0, yaw), parts,
                     label=LABELS["fixture"])
    if world.pedestrians:
        palette = [(0.8, 0.2, 0.2), (0.2, 0.4, 0.8), (0.2, 0.6, 0.3), (0.9, 0.6, 0.1), (0.5, 0.3, 0.6)]
        for i, ped in enumerate(scenario.get("pedestrians", []) or []):
            x, y = ped["waypoints"][0]
            simple_model(world, f"ped_{ped['name']}", (x, y, 0, 0, 0, 0),
                         person_parts(palette[i % len(palette)]), label=LABELS["person"], record=False)


# ───────────────────────────────── top level ─────────────────────────────────

def build_world(layout, scenario=None, pedestrians=False, products=None, granularity=None):
    world = World(layout, scenario, pedestrians)
    if products is not None:
        world.products = products
    if granularity is not None:
        world.granularity = granularity
    build_structure(world)
    for spec in layout["fixtures"]:
        fx = Fixture(spec)
        if fx.type not in BUILDERS:
            raise ValueError(f"fixture {fx.name}: unknown type {fx.type!r}")
        BUILDERS[fx.type](world, fx, random.Random(f"{world.rng_seed}:{fx.name}"))
        emit_fixture(world, fx)
    if scenario:
        add_scenario(world)
    return world


def world_sdf(world):
    layout = world.layout
    app = layout.get("appearance", {}) or {}
    shadows = "true" if app.get("shadows", False) else "false"
    # Point lights are shaded per pixel: with software rendering each one costs
    # ~0.2 CPU-s per simulated second, so the default is sun + ambient only.
    lit = bool(app.get("point_lights"))
    ambient, sun = (fmt(0.62), 0.85) if lit else (fmt(0.72), 0.95)
    w = layout["walls"]
    lights = []
    for i, (x, y) in enumerate(app.get("point_lights", [])):
        lights.append(
            f'  <light type="point" name="light_c{i + 1}"><pose>{fvec((x, y, w["height"] - 0.15, 0, 0, 0))}</pose>'
            "<diffuse>1 1 0.95 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
            "<attenuation><range>9</range><linear>0.08</linear><quadratic>0.015</quadratic></attenuation>"
            "<cast_shadows>false</cast_shadows></light>")
    includes = []
    for inc in layout.get("includes", []) or []:
        pose = f"<pose>{fvec(inc['pose'])}</pose>" if inc.get("pose") else ""
        name = f"<name>{inc['name']}</name>" if inc.get("name") else ""
        includes.append(f"  <include>{name}<uri>{inc['uri']}</uri>{pose}</include>")
    scenario_note = f" + scenario '{world.scenario['name']}'" if world.scenario else ""
    header = f"""<?xml version="1.0"?>
<!-- GENERATED by combini_simulation/scripts/generate_store.py (v{GENERATOR_VERSION}) from
     layout '{layout['name']}'{scenario_note}. Do not edit by hand: edit
     config/layouts/{layout['name']}.yaml and regenerate. -->
<sdf version="1.8">
<world name="{layout['world_name']}">

  <physics name="1ms" type="ignored">
    <max_step_size>0.001</max_step_size>
    <real_time_factor>1.0</real_time_factor>
  </physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
    <render_engine>ogre2</render_engine>
  </plugin>
  <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>

  <scene>
    <ambient>{ambient} {ambient} {ambient} 1</ambient>
    <background>0.78 0.82 0.86 1</background>
    <shadows>{shadows}</shadows>
    <grid>false</grid>
  </scene>

  <light type="directional" name="store_light">
    <cast_shadows>{shadows}</cast_shadows>
    <pose>0 0 12 0 0 0</pose>
    <diffuse>{sun} {sun} {fmt(sun + 0.04)} 1</diffuse>
    <specular>0.2 0.2 0.2 1</specular>
    <direction>-0.3 0.2 -1</direction>
  </light>
"""
    body = "\n".join(lights) + "\n\n" + "\n\n".join(world.models) + "\n\n" + "\n".join(includes)
    return (header + body + "\n\n</world>\n</sdf>\n").encode()


# ─────────────────────────── ground-truth occupancy ──────────────────────────

def _cos_sin(angle):
    quarter = angle / (math.pi / 2)
    nearest = round(quarter)
    if abs(quarter - nearest) < 1e-12:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[nearest % 4]
    return math.cos(angle), math.sin(angle)


def world_to_odom(x, y, yaw, spawn):
    """Same transform as combini_brain.store_layout.world_to_odom (kept local so
    this script runs without ROS; a test checks the two agree)."""
    c, s = _cos_sin(spawn["yaw"])
    dx, dy = x - spawn["x"], y - spawn["y"]
    a = yaw - spawn["yaw"]
    return c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(a), math.cos(a))


def odom_to_world(x, y, yaw, spawn):
    c, s = _cos_sin(spawn["yaw"])
    a = yaw + spawn["yaw"]
    return spawn["x"] + c * x - s * y, spawn["y"] + s * x + c * y, math.atan2(math.sin(a), math.cos(a))


def occupancy_grid(world, resolution=MAP_RESOLUTION, margin=0.5):
    """Rasterise collision boxes into an odom-frame grid. A cell is occupied if
    its square overlaps a box footprint with positive area. Returns
    (rows top->bottom of 0/254 values, origin_x, origin_y, width, height)."""
    layout = world.layout
    spawn = layout["spawn"]
    w = layout["walls"]
    t = w["thickness"] / 2 + margin
    corners = [world_to_odom(x, y, 0.0, spawn)[:2]
               for x in (w["x_min"] - t, w["x_max"] + t) for y in (w["y_min"] - t, w["y_max"] + t)]
    ox = math.floor(round(min(c[0] for c in corners) / resolution, 6)) * resolution
    oy = math.floor(round(min(c[1] for c in corners) / resolution, 6)) * resolution
    width = int(math.ceil(round((max(c[0] for c in corners) - ox) / resolution, 6)))
    height = int(math.ceil(round((max(c[1] for c in corners) - oy) / resolution, 6)))
    grid = [[254] * width for _ in range(height)]
    half = resolution / 2

    def quarter(angle):
        q = angle / (math.pi / 2)
        return abs(q - round(q)) < 1e-9

    for _, _, (bx, by, _), (sx, sy, _), byaw in world.collision_boxes:
        if quarter(spawn["yaw"]) and quarter(byaw):
            # exact: odom-frame AABB, cells whose square overlaps it with area > 0
            if round(byaw / (math.pi / 2)) % 2:
                sx, sy = sy, sx
            cxo, cyo, _ = world_to_odom(bx, by, 0.0, spawn)
            if round(spawn["yaw"] / (math.pi / 2)) % 2:
                sx, sy = sy, sx
            i0 = max(0, math.floor(round((cxo - sx / 2 - ox) / resolution, 6)))
            i1 = min(width, math.ceil(round((cxo + sx / 2 - ox) / resolution, 6)))
            j0 = max(0, math.floor(round((cyo - sy / 2 - oy) / resolution, 6)))
            j1 = min(height, math.ceil(round((cyo + sy / 2 - oy) / resolution, 6)))
            for j in range(j0, j1):
                row = grid[height - 1 - j]
                row[i0:i1] = [0] * max(0, i1 - i0)
            continue
        # general orientation: cell centre inside the box grown by half a cell
        bc, bs = math.cos(byaw), math.sin(byaw)
        reach = math.hypot(sx, sy) / 2 + resolution
        cxo, cyo, _ = world_to_odom(bx, by, 0.0, spawn)
        i0 = max(0, int((cxo - reach - ox) / resolution))
        i1 = min(width, int((cxo + reach - ox) / resolution) + 1)
        j0 = max(0, int((cyo - reach - oy) / resolution))
        j1 = min(height, int((cyo + reach - oy) / resolution) + 1)
        for j in range(j0, j1):
            yo = oy + (j + 0.5) * resolution
            for i in range(i0, i1):
                xo = ox + (i + 0.5) * resolution
                wx, wy, _ = odom_to_world(xo, yo, 0.0, spawn)
                dx, dy = wx - bx, wy - by
                u, v = bc * dx + bs * dy, -bs * dx + bc * dy
                if abs(u) < sx / 2 + half - 1e-9 and abs(v) < sy / 2 + half - 1e-9:
                    grid[height - 1 - j][i] = 0
    return grid, ox, oy, width, height


def map_files(world, prefix):
    grid, ox, oy, width, height = occupancy_grid(world)
    pgm = f"P5\n{width} {height}\n255\n".encode() + b"".join(bytes(row) for row in grid)
    name = Path(prefix).name
    meta = (f"# Ground-truth map of layout '{world.layout['name']}' rasterised from collision boxes\n"
            f"# by generate_store.py. Frame: map == entrance-relative odom frame (origin at spawn).\n"
            f"image: {name}.pgm\nmode: trinary\nresolution: {fmt(MAP_RESOLUTION)}\n"
            f"origin: [{fmt(ox)}, {fmt(oy)}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return pgm, meta.encode()


def semantic_json(world):
    layout = world.layout
    spawn = layout["spawn"]
    fixtures = []
    for spec in layout["fixtures"]:
        boxes = world.footprints.get(spec["name"], [])
        xmin = min(b[0] for b in boxes) if boxes else spec["pose"][0]
        xmax = max(b[1] for b in boxes) if boxes else spec["pose"][0]
        ymin = min(b[2] for b in boxes) if boxes else spec["pose"][1]
        ymax = max(b[3] for b in boxes) if boxes else spec["pose"][1]
        cats = spec.get("category")
        fixtures.append({
            "name": spec["name"], "type": spec["type"], "facing": spec["facing"],
            "categories": cats if isinstance(cats, list) else ([cats] if cats else []),
            "world_aabb": [round(v, 4) for v in (xmin, ymin, xmax, ymax)],
            "odom_center": [round(v, 4) for v in world_to_odom(spec["pose"][0], spec["pose"][1], 0.0, spawn)[:2]],
        })
    destinations = {}
    for key, goal in layout["destinations"].items():
        wx, wy, wyaw = odom_to_world(goal["x"], goal["y"], goal["yaw"], spawn)
        destinations[key] = {"odom": [goal["x"], goal["y"], round(goal["yaw"], 6)],
                             "world": [round(wx, 4), round(wy, 4), round(wyaw, 6)],
                             "name_en": goal["name_en"], "name_ja": goal["name_ja"],
                             "fixture": goal["fixture"]}
    data = {"layout": layout["name"], "generator_version": GENERATOR_VERSION,
            "spawn": spawn, "labels": LABELS, "fixtures": fixtures,
            "destinations": destinations,
            "product_counts": dict(sorted(world.product_counts.items())) if world.products else {},
            "collision_boxes": [{"model": m, "name": n, "center": [round(v, 4) for v in c],
                                 "size": [round(v, 4) for v in s], "yaw": round(y, 6)}
                                for m, n, c, s, y in world.collision_boxes]}
    return (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode()


def lidar_band_violations(world, band=LIDAR_BAND, tolerance=LIDAR_BAND_TOLERANCE):
    """Fixture visuals crossing the LiDAR height band outside their own
    collision footprint (gpu_lidar sees visuals, physics/maps see collisions)."""
    problems = []
    for model, name, lo, hi in world.visual_boxes:
        if hi[2] < band[0] or lo[2] > band[1]:
            continue
        boxes = world.footprints.get(model, [])
        inside = any(lo[0] >= b[0] - tolerance and hi[0] <= b[1] + tolerance
                     and lo[1] >= b[2] - tolerance and hi[1] <= b[3] + tolerance for b in boxes)
        if not inside:
            problems.append((model, name, lo, hi))
    return problems


# ─────────────────────────────────── I/O ─────────────────────────────────────

def package_dir():
    """combini_simulation package root (source tree, or install share dir)."""
    here = Path(__file__).resolve().parent
    for candidate in (here.parent, here.parent.parent / "share/combini_simulation"):
        if (candidate / "config/layouts").is_dir():
            return candidate
    return here.parent


def resolve_layout(name_or_path):
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml") or path.is_file():
        return path
    return package_dir() / "config/layouts" / f"{name_or_path}.yaml"


def load_yaml(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_if_changed(path, data):
    path = Path(path)
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def write_assets(world, assets_root):
    root = Path(assets_root) / ASSET_MODEL
    changed = 0
    changed += write_if_changed(root / "model.config", (
        '<?xml version="1.0"?>\n<model>\n  <name>combini_store_assets</name>\n  <version>1.0</version>\n'
        '  <sdf version="1.8">model.sdf</sdf>\n  <description>Generated product meshes and textures '
        'shared by all generated store worlds (generate_store.py).</description>\n</model>\n').encode())
    changed += write_if_changed(root / "model.sdf", (
        '<?xml version="1.0"?>\n<sdf version="1.8">\n  <model name="combini_store_assets">\n'
        '    <static>true</static>\n    <link name="link"/>\n  </model>\n</sdf>\n').encode())
    for name in sorted(world.meshes):
        changed += write_if_changed(root / "meshes" / f"{name}.obj", world.meshes[name].obj(name))
    for name in sorted(world.textures):
        changed += write_if_changed(root / "materials/textures" / name, world.textures[name].png())
    return changed


def generate_all(args):
    """Regenerate all committed layouts (source tree) and prune stale assets."""
    root = package_dir()
    maps = root.parent / "combini_navigation/maps"
    assets = Path(args.assets_dir) if args.assets_dir else root / "models"
    keep = set()
    for path in sorted((root / "config/layouts").glob("*.yaml")):
        layout = load_yaml(path)
        world = build_world(layout, products=False if args.no_products else None,
                            granularity=args.product_granularity)
        write_assets(world, assets)
        keep.update(f"meshes/{name}.obj" for name in world.meshes)
        keep.update(f"materials/textures/{name}" for name in world.textures)
        out = root / "worlds" / layout.get("world_file", f"{layout['name']}.world")
        write_if_changed(out, world_sdf(world))
        pgm, meta = map_files(world, maps / f"{layout['name']}_gt")
        write_if_changed(maps / f"{layout['name']}_gt.pgm", pgm)
        write_if_changed(maps / f"{layout['name']}_gt.yaml", meta)
        write_if_changed(maps / f"{layout['name']}_gt_semantic.json", semantic_json(world))
        print(f"{layout['name']}: {world_visual_count(world)} visuals, "
              f"{sum(world.product_counts.values())} product items -> {out.name}")
    # Benchmark scenarios: layout + static obstacles + pedestrian models,
    # pre-generated so runs are reproducible and assets are installed.
    # <name>_semantic.json holds the exact collision boxes (incl. obstacles)
    # that combini_evaluation uses for fixture-clearance metrics.
    scen_dir = root / "worlds" / "scenarios"
    layouts = {}
    for path in sorted((root / "config/scenarios").glob("*.yaml")):
        scenario = load_yaml(path)
        if scenario.get("name") != path.stem:
            raise ValueError(f"{path}: scenario name {scenario.get('name')!r} must match the file name")
        lname = scenario.get("layout", "combini_store")
        layout = layouts.setdefault(lname, load_yaml(resolve_layout(lname)))
        world = build_world(layout, scenario, True, False if args.no_products else None,
                            args.product_granularity)
        write_assets(world, assets)
        keep.update(f"meshes/{name}.obj" for name in world.meshes)
        keep.update(f"materials/textures/{name}" for name in world.textures)
        scen_dir.mkdir(parents=True, exist_ok=True)
        write_if_changed(scen_dir / f"{path.stem}.world", world_sdf(world))
        write_if_changed(scen_dir / f"{path.stem}_semantic.json", semantic_json(world))
        print(f"scenario {path.stem}: layout {lname}, "
              f"{len(scenario.get('pedestrians') or [])} pedestrians, "
              f"{len(scenario.get('static_obstacles') or [])} obstacles")
    pruned = 0
    for sub in ("meshes", "materials/textures"):
        for path in sorted((assets / ASSET_MODEL / sub).glob("*")):
            if f"{sub}/{path.name}" not in keep:
                path.unlink()
                pruned += 1
    print(f"pruned {pruned} unused asset files")
    return 0


def world_visual_count(world):
    return sum(model.count("<visual ") for model in world.models)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--layout", help="layout name (config/layouts/<name>.yaml) or YAML path")
    parser.add_argument("--scenario", help="scenario YAML: adds its static obstacles (and pedestrians with --pedestrians)")
    parser.add_argument("--all", action="store_true",
                        help="regenerate every config/layouts/*.yaml into worlds/<world_file> and "
                             "combini_navigation/maps/<name>_gt.*, then prune unused assets")
    parser.add_argument("--world-out", help="output .world (SDF 1.8)")
    parser.add_argument("--map-out", help="output prefix for <prefix>.pgm/.yaml/_semantic.json")
    parser.add_argument("--assets-dir", help="models directory receiving combini_store_assets/ "
                        "(default: combini_simulation/models next to this script)")
    parser.add_argument("--no-products", action="store_true",
                        help="omit product visuals (perception / render-cost ablation)")
    parser.add_argument("--product-granularity", choices=("level", "facing"),
                        help="override appearance.product_granularity ('facing' = per-facing "
                             "visuals for detection datasets, more draw calls)")
    parser.add_argument("--pedestrians", action="store_true",
                        help="also place a static person model 'ped_<name>' at each pedestrian's first waypoint")
    args = parser.parse_args(argv)
    if args.all:
        return generate_all(args)
    if not args.world_out:
        parser.error("--world-out is required (or use --all)")

    scenario = load_yaml(args.scenario) if args.scenario else None
    layout_ref = args.layout or (scenario or {}).get("layout")
    if not layout_ref:
        parser.error("--layout is required (or a scenario with a 'layout' key)")
    layout = load_yaml(resolve_layout(layout_ref))
    if scenario and scenario.get("layout") and scenario["layout"] != layout["name"]:
        parser.error(f"scenario is for layout {scenario['layout']!r}, not {layout['name']!r}")

    world = build_world(layout, scenario, args.pedestrians, False if args.no_products else None,
                        args.product_granularity)
    assets = Path(args.assets_dir) if args.assets_dir else package_dir() / "models"
    changed = write_assets(world, assets)
    write_if_changed(args.world_out, world_sdf(world))
    if args.map_out:
        pgm, meta = map_files(world, args.map_out)
        write_if_changed(f"{args.map_out}.pgm", pgm)
        write_if_changed(f"{args.map_out}.yaml", meta)
        write_if_changed(f"{args.map_out}_semantic.json", semantic_json(world))
    problems = lidar_band_violations(world)
    for model, name, lo, hi in problems:
        print(f"WARNING lidar band: {model}/{name} visual outside collision footprint", file=sys.stderr)
    total = sum(world.product_counts.values()) if world.products else 0
    print(f"{layout['name']}: {len(world.models)} models, {len(world.collision_boxes)} collision boxes, "
          f"{total} product items, {len(world.meshes)} meshes / {len(world.textures)} textures "
          f"({changed} asset files updated) -> {args.world_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
