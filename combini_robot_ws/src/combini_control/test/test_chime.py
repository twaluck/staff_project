import wave

from combini_control.chime_node import NOTE_S, GAP_S, NOTES_HZ, RATE, chime_samples, write_chime


def test_chime_is_short_soft_and_three_notes(tmp_path):
    samples = chime_samples()
    assert len(samples) == len(NOTES_HZ) * (int(NOTE_S * RATE) + int(GAP_S * RATE))
    assert len(samples) / RATE < 0.6                  # a short cue, not an alarm
    assert max(abs(s) for s in samples) < 0.35 * 32767  # soft
    path = write_chime(str(tmp_path / "c.wav"))
    with wave.open(path) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, RATE)
        assert w.getnframes() == len(samples)
