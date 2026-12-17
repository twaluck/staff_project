#!/usr/bin/env python3
"""
combini_brain.brain_node
========================
The decision center of the combini-staff robot.

Inputs (subscribes):
  /speech_text  (std_msgs/String)   - text from the speech-to-text node
  /barcode      (std_msgs/String)   - text from the barcode scanner

Outputs (publishes):
  /cmd_vel      (geometry_msgs/Twist) - movement commands to the base
  /tts_text     (std_msgs/String)     - text for the robot to speak

This is a SKELETON using simple rule-based intent matching.
Later you can swap _parse_intent() for a local LLM call (Ollama) on the PC.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain_node')

        # subscriptions
        self.create_subscription(String, '/speech_text', self.on_speech, 10)
        self.create_subscription(String, '/barcode', self.on_barcode, 10)

        # publishers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tts_pub = self.create_publisher(String, '/tts_text', 10)

        self.get_logger().info('Combini brain node started. Waiting for commands...')

    # ---------- callbacks ----------
    def on_speech(self, msg: String):
        text = msg.data.lower().strip()
        self.get_logger().info(f'Heard: "{text}"')
        intent = self._parse_intent(text)
        self._act(intent, text)

    def on_barcode(self, msg: String):
        code = msg.data.strip()
        self.get_logger().info(f'Scanned barcode: {code}')
        self.speak(f'Scanned item {code}.')
        # TODO: look up item in inventory / POS database

    # ---------- intent logic (rule-based for now) ----------
    def _parse_intent(self, text: str) -> str:
        if any(w in text for w in ['hello', 'hi', 'irasshai', 'welcome']):
            return 'greet'
        if 'stop' in text:
            return 'stop'
        if 'forward' in text or 'go' in text:
            return 'move_forward'
        if 'back' in text:
            return 'move_back'
        if 'turn' in text:
            return 'turn'
        return 'unknown'

    def _act(self, intent: str, raw: str):
        twist = Twist()
        if intent == 'greet':
            self.speak('Irasshaimase! Welcome to the store.')
        elif intent == 'move_forward':
            twist.linear.x = 0.2
            self.cmd_pub.publish(twist)
            self.speak('Moving forward.')
        elif intent == 'move_back':
            twist.linear.x = -0.2
            self.cmd_pub.publish(twist)
            self.speak('Moving back.')
        elif intent == 'turn':
            twist.angular.z = 0.5
            self.cmd_pub.publish(twist)
            self.speak('Turning.')
        elif intent == 'stop':
            self.cmd_pub.publish(Twist())  # all zeros
            self.speak('Stopping.')
        else:
            self.speak("Sorry, I didn't understand that.")

    # ---------- helpers ----------
    def speak(self, text: str):
        self.tts_pub.publish(String(data=text))
        self.get_logger().info(f'Speaking: "{text}"')


def main(args=None):
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
