"""
face_analyzer.py
================
MediaPipe FaceMesh wrapper that provides head pose and a coarse age bracket
(child / adult / elderly). Runs on-device only; never stores face embeddings.
See docs/design Section 5.3.
"""
class FaceAnalyzer:
    def analyze(self, frame, bbox):
        """Return {age_bracket, head_pose_yaw, gaze_at_robot: bool}."""
        raise NotImplementedError
