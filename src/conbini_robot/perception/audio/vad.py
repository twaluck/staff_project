"""Silero VAD wrapper; emits speech_start / speech_end events."""
from __future__ import annotations

import numpy as np
import torch
from silero_vad import VADIterator, load_silero_vad

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 512   # the only accepted chunk size at 16 kHz


class VAD:
    """
    Feed raw 16 kHz mono float32 chunks of exactly CHUNK_SAMPLES (512) samples.
    Returns an event dict on state transitions, None otherwise.

    Typical loop:

        vad = VAD()
        while True:
            chunk = mic.read(CHUNK_SAMPLES)           # numpy float32
            event = vad.process(chunk)
            if event and event['type'] == 'speech_end':
                utterance = event['audio']            # numpy float32, full phrase
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_silence_ms: int = 400,
        speech_pad_ms: int = 100,
    ):
        model = load_silero_vad()
        self._iterator = VADIterator(
            model,
            threshold=threshold,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        self._buffer: list[np.ndarray] = []
        self._in_speech = False

    def process(self, chunk: np.ndarray) -> dict | None:
        """
        Feed one CHUNK_SAMPLES-length float32 array.
        Returns one of:
          {'type': 'speech_start'}
          {'type': 'speech_end', 'audio': np.ndarray}   — complete utterance
          None
        """
        tensor = torch.from_numpy(chunk).float()
        result = self._iterator(tensor, return_seconds=False)

        if result is not None and "start" in result:
            self._in_speech = True
            self._buffer = []

        if self._in_speech:
            self._buffer.append(chunk.copy())

        if result is not None and "end" in result and self._in_speech:
            self._in_speech = False
            audio = np.concatenate(self._buffer)
            self._buffer = []
            return {"type": "speech_end", "audio": audio}

        if result is not None and "start" in result:
            return {"type": "speech_start"}

        return None

    def reset(self) -> None:
        """Reset tracker state — call between customer interactions."""
        self._iterator.reset_states()
        self._buffer = []
        self._in_speech = False
