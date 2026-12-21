#!/usr/bin/env python3
"""
benchmark_whisper_turbo.py
==========================
Measure Whisper Turbo transcription time per utterance (JA + EN samples)
and report the mean over all files.

Timing rules (so numbers are comparable / reportable in a paper):
  * Model loading is NOT timed.
  * Audio decoding is NOT timed (each file is decoded to 16 kHz float32 first).
  * One warm-up transcription is run and discarded before measuring.
  * Only the transcribe call is timed with time.perf_counter().
    - faster-whisper returns a lazy generator, so segments are consumed
      inside the timed block (otherwise the time would be ~0).
    - On CUDA, torch.cuda.synchronize() is called before stopping the timer.

Usage (run on the PC used for the experiment):
  python scripts/benchmark_whisper_turbo.py \
      --ja-dir data/speech_samples/ja --en-dir data/speech_samples/en

  # openai-whisper instead of faster-whisper:
  python scripts/benchmark_whisper_turbo.py --backend openai

  # several runs per file (mean of runs is used per file):
  python scripts/benchmark_whisper_turbo.py --repeats 3

Results: per-file table + means on stdout, and a CSV (--out).
"""
from __future__ import annotations

import argparse
import csv
import platform
import statistics
import sys
import time
from pathlib import Path

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac"}
SR = 16000


def list_audio(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTS)


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def cuda_sync() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


class FasterWhisperBackend:
    def __init__(self, model: str, device: str, compute_type: str | None, beam_size: int):
        from faster_whisper import WhisperModel, decode_audio
        self._decode = decode_audio
        if compute_type is None:
            compute_type = "float16" if device == "cuda" else "int8"
        self.desc = f"faster-whisper model={model} device={device} compute_type={compute_type} beam={beam_size}"
        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self._beam = beam_size

    def load(self, path: Path):
        return self._decode(str(path), sampling_rate=SR)

    def transcribe(self, audio, language: str | None) -> str:
        segments, _info = self._model.transcribe(audio, language=language, beam_size=self._beam)
        return " ".join(s.text.strip() for s in segments)  # consume generator


class OpenAIWhisperBackend:
    def __init__(self, model: str, device: str, beam_size: int):
        import whisper
        self._whisper = whisper
        self.desc = f"openai-whisper model={model} device={device} beam={beam_size}"
        self._model = whisper.load_model(model, device=device)
        self._fp16 = device == "cuda"
        self._beam = beam_size

    def load(self, path: Path):
        return self._whisper.load_audio(str(path))

    def transcribe(self, audio, language: str | None) -> str:
        opts = {"language": language, "fp16": self._fp16}
        if self._beam > 1:
            opts["beam_size"] = self._beam
        result = self._model.transcribe(audio, **opts)
        return result["text"].strip()


def env_info(backend_desc: str) -> list[str]:
    lines = [
        f"Backend : {backend_desc}",
        f"Python  : {platform.python_version()}",
        f"OS      : {platform.platform()}",
        f"CPU     : {platform.processor() or platform.machine()}",
    ]
    try:
        import torch
        lines.append(f"torch   : {torch.__version__}")
        if torch.cuda.is_available():
            lines.append(f"GPU     : {torch.cuda.get_device_name(0)}")
    except Exception:
        pass
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ja-dir", default="data/speech_samples/ja")
    ap.add_argument("--en-dir", default="data/speech_samples/en")
    ap.add_argument("--backend", choices=["faster", "openai"], default="faster")
    ap.add_argument("--model", default=None,
                    help="default: large-v3-turbo (faster) / turbo (openai)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--compute-type", default=None, help="faster-whisper only (float16, int8, ...)")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--auto-lang", action="store_true",
                    help="let Whisper detect the language (default: ja/en fixed by folder)")
    ap.add_argument("--repeats", type=int, default=1, help="runs per file; per-file time = mean")
    ap.add_argument("--out", default="whisper_turbo_timing.csv")
    args = ap.parse_args()

    device = ("cuda" if cuda_available() else "cpu") if args.device == "auto" else args.device

    files: list[tuple[str, Path]] = []
    for lang, d in (("ja", args.ja_dir), ("en", args.en_dir)):
        found = list_audio(Path(d))
        print(f"[{lang}] {len(found)} file(s) in {d}")
        files += [(lang, p) for p in found]
    if not files:
        print("No audio files found. Check --ja-dir / --en-dir.", file=sys.stderr)
        return 1

    print("Loading model (not timed)...")
    if args.backend == "faster":
        be = FasterWhisperBackend(args.model or "large-v3-turbo", device, args.compute_type, args.beam_size)
    else:
        be = OpenAIWhisperBackend(args.model or "turbo", device, args.beam_size)

    print("Decoding audio (not timed)...")
    audios = [(lang, p, be.load(p)) for lang, p in files]

    print("Warm-up run (discarded)...")
    w_lang, _, w_audio = audios[0]
    be.transcribe(w_audio, None if args.auto_lang else w_lang)
    cuda_sync()

    rows = []
    for lang, path, audio in audios:
        times = []
        text = ""
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            text = be.transcribe(audio, None if args.auto_lang else lang)
            cuda_sync()
            times.append(time.perf_counter() - t0)
        dur = len(audio) / SR
        t = statistics.mean(times)
        rows.append({"lang": lang, "file": path.name, "audio_sec": round(dur, 3),
                     "proc_sec": round(t, 4), "rtf": round(t / dur, 4) if dur else "",
                     "text": text})
        print(f"  {lang} {path.name:<30} audio={dur:6.2f}s  proc={t:7.3f}s  {text[:40]}")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def summary(label: str, rs: list[dict]) -> str:
        if not rs:
            return f"{label}: n=0"
        ts = [r["proc_sec"] for r in rs]
        sd = statistics.stdev(ts) if len(ts) > 1 else 0.0
        return f"{label}: n={len(ts)}  mean={statistics.mean(ts):.3f} s  SD={sd:.3f} s  min={min(ts):.3f}  max={max(ts):.3f}"

    print("\n===== Result =====")
    for line in env_info(be.desc):
        print(line)
    print(summary("Japanese", [r for r in rows if r["lang"] == "ja"]))
    print(summary("English ", [r for r in rows if r["lang"] == "en"]))
    print(summary("ALL     ", rows))
    print(f"CSV saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
