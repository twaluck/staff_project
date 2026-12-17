#!/usr/bin/env python3
"""combini_audio.stt_node - mic to /speech_text via Vosk."""
import json
import queue
import sys
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import sounddevice as sd
from vosk import Model, KaldiRecognizer


class STTNode(Node):
    def __init__(self):
        super().__init__('stt_node')
        self.declare_parameter('model_path', '')
        self.declare_parameter('samplerate', 16000)
        model_path = self.get_parameter('model_path').value
        self.samplerate = int(self.get_parameter('samplerate').value)
        if not model_path:
            self.get_logger().error("Set -p model_path:=/path/to/model")
            sys.exit(1)
        self.get_logger().info(f'Loading Vosk model from {model_path} ...')
        self.model = Model(model_path)
        self.rec = KaldiRecognizer(self.model, self.samplerate)
        self.q = queue.Queue()
        self.pub = self.create_publisher(String, '/speech_text', 10)
        self.stream = sd.RawInputStream(
            samplerate=self.samplerate, blocksize=8000, dtype='int16',
            channels=1, callback=self._audio_cb)
        self.stream.start()
        self.get_logger().info('STT node ready. Listening... speak now.')
        self.create_timer(0.1, self._process)

    def _audio_cb(self, indata, frames, time, status):
        if status:
            self.get_logger().warn(str(status))
        self.q.put(bytes(indata))

    def _process(self):
        while not self.q.empty():
            data = self.q.get()
            if self.rec.AcceptWaveform(data):
                result = json.loads(self.rec.Result())
                text = result.get('text', '').strip()
                if text:
                    self.get_logger().info(f'Recognized: "{text}"')
                    self.pub.publish(String(data=text))


def main(args=None):
    rclpy.init(args=args)
    node = STTNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
