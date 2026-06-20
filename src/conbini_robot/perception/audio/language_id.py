"""Language ID (JA vs EN) from the first 1.5 s of speech."""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

_SAMPLE_RATE = 16_000
_CLIP_SAMPLES = int(_SAMPLE_RATE * 1.5)   # 1.5 s is enough for Whisper to decide
_SUPPORTED = {"ja", "en"}
_FALLBACK = "ja"                           # default for the store when uncertain


class LanguageID:
    """
    Detects whether the speaker is using Japanese or English.

    Pass an existing WhisperModel to share weights with SpeechRecognizer
    and avoid loading a second model into RAM:

        sr  = SpeechRecognizer()
        lid = LanguageID(model=sr._model)

    Or let it build its own tiny model (fast, ~75 MB):

        lid = LanguageID()
    """

    def __init__(
        self,
        model: WhisperModel | None = None,
        device: str = "cpu",
    ):
        self._model = model or WhisperModel("tiny", device=device, compute_type="int8")

    def detect(self, audio) -> dict:
        """
        Identify language from an audio clip (float32, 16 kHz mono).
        Only the first 1.5 s is used for speed.

        Accepts numpy arrays, lists, or any sequence convertible to float32.

        Returns:
          {'lang': 'ja', 'confidence': 0.95}
          {'lang': 'en', 'confidence': 0.88}
          {'lang': 'ja', 'confidence': 0.0}   # fallback when below threshold
        """
        # Defensive: faster-whisper crashes with a confusing "File object has
        # no read() method" if given anything other than a contiguous ndarray.
        audio = np.asarray(audio, dtype=np.float32)
        clip = audio[:_CLIP_SAMPLES]
        _, info = self._model.transcribe(
            clip,
            language=None,    # let Whisper decide
            beam_size=1,
            best_of=1,
        )
        lang = info.language if info.language in _SUPPORTED else _FALLBACK
        conf = round(info.language_probability, 3) if info.language in _SUPPORTED else 0.0
        return {"lang": lang, "confidence": conf}
