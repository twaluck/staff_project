#!/usr/bin/env python3
"""combini_audio.tts_node - gives the robot a voice via espeak."""
import subprocess
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TTSNode(Node):
    def __init__(self):
        super().__init__('tts_node')
        self.declare_parameter('speed', 150)
        self.declare_parameter('voice', 'en')
        self.create_subscription(String, '/tts_text', self.on_text, 10)
        self.get_logger().info('TTS node ready. Listening on /tts_text ...')

    def on_text(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        speed = self.get_parameter('speed').value
        voice = self.get_parameter('voice').value
        self.get_logger().info(f'Speaking: "{text}"')
        try:
            subprocess.run(['espeak', '-s', str(speed), '-v', str(voice), text], check=True)
        except FileNotFoundError:
            self.get_logger().error("espeak not found. Install: sudo apt install espeak")
        except subprocess.CalledProcessError as e:
            self.get_logger().error(f'espeak failed: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = TTSNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
