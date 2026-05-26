"""YAMNet-based classifier for broken_glass, child_crying, falling, door_chime, shouting, alarm."""
class SoundEventDetector:
    def classify(self, audio_chunk) -> list[tuple[str, float]]:
        raise NotImplementedError
