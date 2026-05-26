"""
gesture_recognizer.py
=====================
MediaPipe Hands + small temporal CNN. Recognises: pointing, waving, hold_up_product.
"""
class GestureRecognizer:
    def recognize(self, frame_sequence):
        raise NotImplementedError
