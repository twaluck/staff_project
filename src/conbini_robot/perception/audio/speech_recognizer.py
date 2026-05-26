"""
speech_recognizer.py
====================
faster-whisper wrapper. Product vocabulary from the KB is injected as prompt
to improve brand-name recognition (「いろはす」, 'Asahi Super Dry').
"""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

# "base" is fast enough for dev; swap to "large-v3" on the Jetson for production.
_DEFAULT_MODEL = "base"


class SpeechRecognizer:
    def __init__(
        self,
        model_size: str = _DEFAULT_MODEL,
        device: str = "cpu",
        compute_type: str = "int8",
        vocabulary: list[str] | None = None,
    ):
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self._vocabulary: list[str] = vocabulary or []

    def transcribe(self, audio: np.ndarray, language: str = "ja") -> dict:
        """
        Transcribe a float32 16 kHz mono numpy array.

        audio    : numpy float32 array at 16 kHz (from VAD speech_end event)
        language : 'ja' or 'en'  — pass the result of LanguageID.detect()

        Returns:
          {
            'text':     str,            # full transcript
            'language': str,            # language code whisper detected
            'segments': list[dict],     # [{start, end, text}, ...]
          }
        """
        prompt = ", ".join(self._vocabulary) if self._vocabulary else None
        segments_iter, info = self._model.transcribe(
            audio,
            language=language,
            beam_size=5,
            initial_prompt=prompt,
            vad_filter=False,   # VAD already handled upstream by vad.py
        )
        segments = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segments_iter
        ]
        return {
            "text": " ".join(s["text"] for s in segments).strip(),
            "language": info.language,
            "segments": segments,
        }

    def set_vocabulary(self, words: list[str]) -> None:
        """Refresh product vocabulary — called by kb_manager after a POS sync."""
        self._vocabulary = words
