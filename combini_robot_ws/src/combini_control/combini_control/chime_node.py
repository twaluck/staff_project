#!/usr/bin/env python3
"""Play the robot's attention chime ("ti-ni-ni") when it asks for way.

Subscribes to /robot/chime (std_msgs/String; data = reason, e.g.
"obstacle_ahead" or "blocked"), published by combini_brain/bridge_node. On
the PC running the simulation, the chime is played with paplay / pw-play /
aplay (the first one found) when play_audio is true. The scenario launch
sets play_audio only with the GUI, so headless benchmark runs are silent. On
the real robot the same node drives its speaker.

The sound is synthesised once at start-up: three short, soft, rising notes
(C6, E6, G6, 0.11 s each, exponential decay), a common shop-robot cue that
asks for way without alarming anyone.
"""
import math
import os
import shutil
import struct
import subprocess
import tempfile
import wave

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

NOTES_HZ = (1046.5, 1318.5, 1568.0)   # C6 E6 G6
NOTE_S = 0.11
GAP_S = 0.03
RATE = 22050
VOLUME = 0.30


def chime_samples(rate=RATE):
    """Mono 16-bit samples of the chime (list of ints)."""
    out = []
    for f in NOTES_HZ:
        n = int(NOTE_S * rate)
        for k in range(n):
            t = k / rate
            env = math.exp(-t / 0.045) * min(1.0, k / (0.004 * rate))   # 4 ms attack
            v = env * (math.sin(2 * math.pi * f * t) + 0.25 * math.sin(4 * math.pi * f * t))
            out.append(int(max(-1.0, min(1.0, VOLUME * v / 1.25)) * 32767))
        out.extend([0] * int(GAP_S * rate))
    return out


def write_chime(path, rate=RATE):
    samples = chime_samples(rate)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def find_player():
    for name in ("paplay", "pw-play", "aplay"):
        exe = shutil.which(name)
        if exe:
            return [exe] + (["-q"] if name == "aplay" else [])
    return None


class ChimeNode(Node):
    def __init__(self):
        super().__init__("chime_node")
        self.play_audio = bool(self.declare_parameter("play_audio", True).value)
        self.player = find_player() if self.play_audio else None
        self.path = write_chime(os.path.join(tempfile.mkdtemp(prefix="combini_chime_"), "chime.wav"))
        self.proc = None
        self.count = 0
        self.create_subscription(String, "/robot/chime", self.on_chime, 10)
        how = " ".join(self.player) if self.player else ("no audio player found" if self.play_audio
                                                         else "audio off")
        self.get_logger().info(f"chime ready ({how})")

    def on_chime(self, msg):
        self.count += 1
        self.get_logger().info(f"♪ ti-ni-ni ({msg.data or 'chime'}, #{self.count})")
        if not self.player:
            return
        if self.proc is not None and self.proc.poll() is None:
            return                          # still playing the previous one
        try:
            self.proc = subprocess.Popen(self.player + [self.path], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
        except OSError as error:
            self.get_logger().warning(f"cannot play chime: {error}")
            self.player = None


def main(args=None):
    rclpy.init(args=args)
    node = ChimeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
