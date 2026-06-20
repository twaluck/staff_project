#!/usr/bin/env python3
"""
run_sensor_demo.py — live cam + mic + greeting demo
====================================================
Uses all production classes:
  CustomerDetector → EventBus → WorldState → StateMachine → greeting_policy
  VAD → LanguageID → SpeechRecognizer → WorldState

TTS     : gTTS + pygame (swap to VoiceVox / Piper once tts/ stubs are wired).
Intent  : keyword classifier + Claude Haiku for general questions.

Run:
    python scripts/run_sensor_demo.py

macOS extra (if sounddevice fails):
    brew install portaudio
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime

import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import platform
import cv2

from conbini_robot.perception.vision.customer_detector import CustomerDetector
from conbini_robot.perception.audio.vad import VAD, CHUNK_SAMPLES, SAMPLE_RATE
from conbini_robot.perception.audio.speech_recognizer import SpeechRecognizer
from conbini_robot.perception.audio.language_id import LanguageID
from conbini_robot.perception.fusion.event_bus import EventBus
from conbini_robot.perception.fusion.world_state import WorldState
from conbini_robot.dialog.state_machine import StateMachine, State
from conbini_robot.dialog.greeting_policy import choose_greeting
from conbini_robot.dialog.llm_assistant import LLMAssistant

try:
    import sounddevice as sd
    _HAVE_SD = True
except ImportError:
    _HAVE_SD = False


# ── TTS (serialised — both threads share this lock) ───────────────────────────

_speak_lock    = threading.Lock()
# Half-duplex gate: set while robot is speaking + post-speech cooldown.
# Mic thread discards audio (including robot echo) while this is set.
_robot_speaking = threading.Event()


# TTS priority:
#   macOS  → `say`      (built-in, instant, offline)
#   Linux  → `espeak-ng` (offline, install: sudo apt install espeak-ng)
#   Both   → gTTS+pygame as final internet fallback
_IS_MACOS    = platform.system() == "Darwin"
_HAVE_SAY    = _IS_MACOS and shutil.which("say") is not None
_HAVE_ESPEAK = (not _IS_MACOS) and shutil.which("espeak-ng") is not None

_SAY_VOICES = {
    "ja": "Kyoko",       # default Japanese voice bundled with macOS
    "en": "Samantha",    # default US English voice
}
# espeak-ng voice codes
_ESPEAK_VOICES = {
    "ja": "ja",
    "en": "en-us",
}


def speak(text: str, lang: str = "ja") -> None:
    print(f"  [ROBOT] {text}")

    def _play():
        _robot_speaking.set()
        try:
            with _speak_lock:
                # Path A — macOS `say` (fast, offline, no network)
                _used_tts = False
                if _HAVE_SAY:
                    voice = _SAY_VOICES.get(lang[:2], "Samantha")
                    try:
                        subprocess.run(["say", "-v", voice, text],
                                       check=False, timeout=15)
                        _used_tts = True
                    except Exception as e:
                        print(f"[TTS WARN] `say` failed: {e}; falling back")

                # Path B — Linux espeak-ng (offline, no network)
                if not _used_tts and _HAVE_ESPEAK:
                    voice = _ESPEAK_VOICES.get(lang[:2], "en-us")
                    try:
                        subprocess.run(
                            ["espeak-ng", "-v", voice, "-s", "150", text],
                            check=False, timeout=15,
                        )
                        _used_tts = True
                    except Exception as e:
                        print(f"[TTS WARN] espeak-ng failed: {e}; falling back to gTTS")

                # Path C — gTTS + pygame (needs internet — last resort)
                if not _used_tts:
                    try:
                        from gtts import gTTS
                        import pygame

                        if not pygame.mixer.get_init():
                            pygame.mixer.init()

                        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                            gTTS(text=text, lang=lang[:2]).save(f.name)
                            path = f.name

                        pygame.mixer.music.load(path)
                        pygame.mixer.music.play()

                        while pygame.mixer.music.get_busy():
                            time.sleep(0.05)

                        try:
                            os.unlink(path)
                        except Exception:
                            pass

                    except Exception as e:
                        print(f"[TTS ERROR] {e}")
        finally:
            # Post-speech cooldown: mic stays muted 500 ms so echo doesn't
            # get transcribed as customer speech.
            time.sleep(0.5)
            _robot_speaking.clear()

    threading.Thread(target=_play, daemon=True).start()


# ── Time of day ────────────────────────────────────────────────────────────────

def _time_of_day() -> str:
    h = datetime.now().hour
    if 5  <= h < 11: return "morning"
    if 11 <= h < 17: return "day"
    if 17 <= h < 21: return "evening"
    return "night"


# ── Session language (shared between main + mic threads) ──────────────────────

_lang_lock      = threading.Lock()
_lang_state: dict[str, float] = {}
_lang_locked    = False        # True when customer explicitly requested a language
_lang_preferred: str | None   = None


def _get_lang_conf() -> dict[str, float]:
    with _lang_lock:
        return dict(_lang_state)


def _set_lang(lang: str, confidence: float) -> None:
    with _lang_lock:
        if _lang_locked:
            return    # respect explicit language preference
        other = "en" if lang == "ja" else "ja"
        _lang_state.update({lang: confidence, other: round(1.0 - confidence, 3)})


def _lock_lang(lang: str) -> None:
    global _lang_locked, _lang_preferred
    with _lang_lock:
        _lang_locked    = True
        _lang_preferred = lang
        other = "en" if lang == "ja" else "ja"
        _lang_state.update({lang: 0.99, other: 0.01})


def _dominant_lang() -> str:
    with _lang_lock:
        if _lang_locked and _lang_preferred:
            return _lang_preferred
        conf = dict(_lang_state)
    return max(conf, key=conf.get) if conf else "ja"


# ── Session interaction tracking ──────────────────────────────────────────────
# had_interaction : True once the customer actually spoke and triggered a state
# farewell_spoken : True once farewell has been said, prevents double-farewell

_session_lock = threading.Lock()
_session: dict = {"had_interaction": False, "farewell_spoken": False, "activated": False}


def _reset_session() -> None:
    global _lang_locked, _lang_preferred
    with _session_lock:
        _session["had_interaction"] = False
        _session["farewell_spoken"] = False
        _session["activated"]       = False
    with _lang_lock:
        _lang_locked    = False
        _lang_preferred = None


def _set_had_interaction() -> None:
    with _session_lock:
        _session["had_interaction"] = True


def _set_activated() -> None:
    with _session_lock:
        _session["activated"] = True


def _try_speak_farewell(lang: str) -> None:
    """Speak farewell exactly once per session."""
    with _session_lock:
        if _session["farewell_spoken"]:
            return
        _session["farewell_spoken"] = True
    phrase = "ありがとうございました。またお越しくださいませ。" if lang == "ja" else "Thank you. Please come again."
    speak(phrase, lang=lang[:2])


# ── LLM assistant (initialized in main()) ────────────────────────────────────

_assistant: LLMAssistant | None = None


# ── Intent keyword classifier ─────────────────────────────────────────────────

_KW: dict[str, dict[str, list[str]]] = {
    "age_check":    {"ja": ["タバコ","煙草","たばこ","お酒","ビール","日本酒","ワイン","酒","アルコール"],
                     "en": ["tobacco","cigarette","alcohol","beer","wine","sake","liquor"]},
    "find_product": {"ja": ["どこ","探して","ありますか","売ってますか","場所","教えて"],
                     "en": ["where","find","looking for","do you have","where is","location"]},
    "greeting":     {"ja": ["こんにちは","おはよう","こんばんは","よろしく","どうも"],
                     "en": ["hello","hi","hey","good morning","good evening"]},
    "attention":    {"ja": ["すみません","あのう","ちょっと","もしもし","店員さん",
                             "ちょっといいですか","ちょっとよろしいですか","ねえ","あのー"],
                     "en": ["excuse me","pardon","hey there","can you help","hello there"]},
    "farewell":     {"ja": ["ありがとう","ありがとうございます","さようなら","またね",
                             "バイバイ","わかりました","了解","大丈夫です"],
                     "en": ["thank you","thanks","goodbye","bye","see you","got it","okay"]},
}


def _classify_intent(text: str, lang: str) -> str:
    if len(text.strip()) < 2:
        return "noise"
    t = text if lang == "ja" else text.lower()
    for intent, kw in _KW.items():
        if any(k in t for k in kw.get(lang, [])):
            return intent
    return "unknown"


# ── State transition actions ───────────────────────────────────────────────────

def _on_transition(old: State, new: State, ws: WorldState, sm: StateMachine) -> None:
    """Called once per state change on the main thread."""
    lang = _dominant_lang()
    tl   = lang[:2]

    if new == State.GREETING:
        # Don't interrupt an active conversation — camera may re-detect the
        # same customer and re-trigger GREETING while they're mid-sentence.
        with _session_lock:
            already_active = _session["activated"]
        if already_active:
            return
        _reset_session()
        if _assistant:
            _assistant.reset()
        sm.mark_greeted(ws)   # prevent re-greeting the same person
        phrase = choose_greeting(
            age_bracket="adult",
            time_of_day=_time_of_day(),
            lang_conf=_get_lang_conf(),  # {} → bilingual until customer speaks
        )
        speak(phrase, lang=tl)

    elif new == State.LISTENING:
        # Only speak the prompt if robot hasn't been activated yet.
        with _session_lock:
            already_active = _session["activated"]
        if not already_active:
            speak("何かお探しでしょうか？" if lang == "ja" else "How can I help you?", lang=tl)
            _set_activated()    # robot asked a question — any reply counts as direct address

    elif new == State.ASSISTING:
        _set_had_interaction()
        # Mic thread already spoke the LLM product response — no generic phrase here.

    elif new == State.HANDOFF:
        _set_had_interaction()
        # Mic thread already spoke the age-check handoff phrase.

    elif new == State.ALERTING:
        speak("緊急事態です！スタッフを呼びます。", lang="ja")

    elif new == State.IDLE:
        # Farewell only when the customer physically left AND we had a real interaction
        with _session_lock:
            had = _session["had_interaction"]
        if had and old in (State.ASSISTING, State.CASHIERING, State.HANDOFF):
            _try_speak_farewell(lang)


# ── Microphone thread ──────────────────────────────────────────────────────────

_mic_stop = threading.Event()


def _mic_thread(bus: EventBus) -> None:
    if not _HAVE_SD:
        print("[WARN] sounddevice not installed — mic disabled.")
        return

    try:
        # 600 ms silence: long enough for natural pauses, short enough to feel
        # responsive.  (400 ms cut off mid-sentence; 700 ms felt too sluggish.)
        vad = VAD(min_silence_ms=600)
        # "small" + beam_size=1 (greedy): ~3× faster than medium with minimal
        # accuracy loss for short in-store utterances.
        # Swap to "large-v3" on Jetson GPU for production.
        # On Jetson (CUDA available): use large-v3 + cuda for best accuracy.
        # On Mac/PC dev: keep small for speed.
        import torch
        _is_jetson = torch.cuda.is_available() and "tegra" in open("/proc/cpuinfo").read().lower() if os.path.exists("/proc/cpuinfo") else False
        _model_size   = "large-v3" if _is_jetson else "small"
        _device       = "cuda"     if _is_jetson else "cpu"
        _compute_type = "float16"  if _is_jetson else "int8"
        sr  = SpeechRecognizer(model_size=_model_size, device=_device, compute_type=_compute_type)
        print("[INFO] Audio pipeline ready (VAD + Whisper medium, lang auto-detect).")
    except Exception as e:
        print(f"[WARN] Audio pipeline failed to load: {e}")
        return

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1,
            dtype="float32", blocksize=CHUNK_SAMPLES,
        ) as stream:
            buffer_audio = []
            last_process_time = time.time()
            while not _mic_stop.is_set():
                chunk, _ = stream.read(CHUNK_SAMPLES)

                # Half-duplex: while robot is speaking (or in post-speech
                # cooldown) discard audio so we never transcribe our own voice.
                if _robot_speaking.is_set():
                    vad.reset()          # clear any partial speech state
                    buffer_audio = []
                    continue

                ev = vad.process(chunk.flatten())
                buffer_audio.extend(chunk.flatten())

                # Realtime partial processing was removed: it competed with the
                # speech_end block below and produced duplicate LLM responses
                # for every utterance. The speech_end handler alone is enough.
                # buffer_audio is only flushed so it doesn't grow unbounded
                # during long silent sessions.
                if len(buffer_audio) > 8 * SAMPLE_RATE:    # > 8 s of audio
                    buffer_audio = []

                if ev is None or ev["type"] != "speech_end":
                    continue

                # Single Whisper call does transcription AND language ID.
                # Saves the ~1–2 s the separate LanguageID call used to cost.
                audio  = ev["audio"]
                result = sr.transcribe(audio, language=None)
                text   = result["text"].strip()
                if not text:
                    continue

                detected = result.get("language", "ja")
                lang     = detected if detected in ("ja", "en") else "ja"
                conf     = result.get("language_probability", 0.0)
                _set_lang(lang, conf)

                # ASR correction via LLM was removed — Whisper-medium output
                # is clean enough that the extra LLM round-trip mostly added
                # latency (and occasionally hallucinated wrong corrections).
                print(f"  [CUSTOMER/{lang.upper()}] {text}")

                # ── Explicit language-switch detection ────────────────────────
                t_lower = text.lower()
                if "日本語で" in text or "にほんごで" in text:
                    _lock_lang("ja")
                    if _assistant:
                        _assistant.reset()
                    speak("はい、日本語でお話しします。", lang="ja")
                    continue
                if any(k in t_lower for k in ("in english", "speak english", "english please")):
                    _lock_lang("en")
                    if _assistant:
                        _assistant.reset()
                    speak("Of course, I'll speak in English.", lang="en")
                    continue

                intent = _classify_intent(text, lang)

                if intent == "noise":
                    continue

                # ── Activation gate ───────────────────────────────────────────
                # Ignore speech until the customer directly addresses the robot.
                # This prevents responding to side conversations or phone calls.
                with _session_lock:
                    is_activated = _session["activated"]

                if not is_activated:
                    if intent == "attention":
                        _set_activated()
                        speak("はい、いかがでしょうか？" if lang == "ja"
                              else "Yes, how can I help you?", lang=lang[:2])
                    elif intent == "greeting":
                        _set_activated()
                        speak("いらっしゃいませ！何かお手伝いできますか？" if lang == "ja"
                              else "Welcome! How can I help you?", lang=lang[:2])
                    # All other speech (phone calls, chatting with companions) — ignore
                    continue

                elif intent == "farewell":
                    # Customer said thanks/goodbye — respond immediately and close session
                    _try_speak_farewell(lang)

                elif intent == "greeting":
                    speak("いらっしゃいませ！何かお手伝いできますか？" if lang == "ja"
                          else "Welcome! How can I help you?", lang=lang[:2])

                elif intent == "attention":
                    speak("はい、何でしょうか？" if lang == "ja"
                          else "Yes, how can I help?", lang=lang[:2])

                elif intent == "age_check":
                    # Respond immediately regardless of state-machine state,
                    # then notify state machine to transition to HANDOFF.
                    _set_had_interaction()
                    response = (
                        "お酒・タバコのご購入には年齢確認が必要です。少々お待ちください、スタッフをお呼びします。"
                        if lang == "ja"
                        else "Alcohol and tobacco require age verification. Please wait — I'll call a staff member."
                    )
                    speak(response, lang=lang[:2])
                    bus.publish({"type": "intent_detected", "text": text,
                                 "language": lang, "lang_conf": {lang: conf}, "intent": intent})

                elif intent == "find_product":
                    # Stream LLM response sentence-by-sentence so TTS starts on
                    # the first sentence while the model generates the rest.
                    _set_had_interaction()
                    if _assistant:
                        for sentence in _assistant.ask_stream(text, lang):
                            speak(sentence, lang=lang[:2])
                    else:
                        speak("少々お待ちください。" if lang == "ja" else "One moment, please.", lang=lang[:2])
                    # Flush audio that accumulated while LLM was generating.
                    buffer_audio = []
                    vad.reset()
                    bus.publish({"type": "intent_detected", "text": text,
                                 "language": lang, "lang_conf": {lang: conf}, "intent": intent})

                elif intent == "unknown":
                    if _assistant:
                        for sentence in _assistant.ask_stream(text, lang):
                            speak(sentence, lang=lang[:2])
                    else:
                        speak("少々お待ちください。" if lang == "ja" else "One moment, please.", lang=lang[:2])
                    buffer_audio = []
                    vad.reset()

                else:
                    # Catch-all: forward to state machine (e.g. future intents)
                    bus.publish({
                        "type":      "intent_detected",
                        "text":      text,
                        "language":  lang,
                        "lang_conf": {lang: conf},
                        "intent":    intent,
                    })

    except Exception as e:
        print(f"[WARN] Mic stream error: {e}")


# ── Main loop ──────────────────────────────────────────────────────────────────

def _build_assistant() -> LLMAssistant:
    """Load store + robot configs and return a single configured LLMAssistant.

    NOTE: previously this loaded TWO models (a "corrector" for ASR clean-up and
    a "chat" model for replies), which cost ~8–10 GB of RAM — too much for the
    Jetson Orin NX alongside YOLO + Whisper. The corrector was dropped because
    Whisper-medium output is already clean enough; the chat model now handles
    everything. Recommended model: qwen2.5:3b-instruct-q4_K_M (~2 GB RAM).
    """
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]

    store_cfg  = {}
    robot_cfg  = {}
    try:
        store_cfg = yaml.safe_load((root / "deployment/configs/store_config.yaml").read_text())
    except Exception:
        pass
    try:
        robot_cfg = yaml.safe_load((root / "deployment/configs/robot_config.yaml").read_text())
    except Exception:
        pass

    store      = store_cfg.get("store", {})
    store_name = f"{store.get('chain', 'the store')} ({store.get('id', '')})"
    hours_map  = store.get("opening_hours", {})
    opening_hours = hours_map.get("weekday", "6:00-23:00")

    llm_cfg = robot_cfg.get("llm", {})
    model   = llm_cfg.get("model", "qwen2.5:3b-instruct-q4_K_M")

    return LLMAssistant(
        backend=llm_cfg.get("backend", "auto"),
        model=model,
        store_name=store_name,
        opening_hours=opening_hours,
    )


def main() -> int:
    global _assistant
    print("[INFO] Loading customer detector…")
    detector   = CustomerDetector()
    _assistant = _build_assistant()

    bus = EventBus()
    ws  = WorldState()
    sm  = StateMachine()
    bus.subscribe(ws.update)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return 1

    # macOS needs ~1 s before the camera produces valid frames.
    # Retry up to 3 s; give a clear error with the fix if it still fails.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("[INFO] Waiting for camera to initialise…")
    for _ in range(30):
        ok, _ = cap.read()
        if ok:
            break
        time.sleep(0.1)
    else:
        print(
            "[ERROR] Camera opened but produced no frames.\n"
            "        → macOS: System Settings > Privacy & Security > Camera\n"
            "          and make sure Terminal (or your IDE) is allowed."
        )
        cap.release()
        return 1
    print("[INFO] Camera ready.")

    mic = threading.Thread(target=_mic_thread, args=(bus,), daemon=False)
    mic.start()

    prev_state = sm.state
    print("[INFO] Running. Press 'q' to quit.\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] Camera lost — shutting down.")
                break

            for ev in detector.detect(frame):
                bus.publish(ev)
            ws.prune_stale(max_age_s=1.0)

            new_state = sm.tick(ws)
            if new_state != prev_state:
                _on_transition(prev_state, new_state, ws, sm)
                prev_state = new_state

            # HUD
            w = frame.shape[1]
            cv2.rectangle(frame, (0, 0), (w, 44), (0, 0, 0), -1)
            label = (
                f"state: {sm.state.value}"
                f"  customers: {len(ws.active_customers)}"
                f"  lang: {_dominant_lang()}"
            )
            cv2.putText(frame, label, (8, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 80), 2)
            cv2.imshow("Conbini Robot — sensor demo  (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass
    finally:
        _mic_stop.set()
        if _HAVE_SD:
            try:
                sd.stop()       # interrupt any blocked stream.read()
            except Exception:
                pass
        mic.join(timeout=3.0)   # wait for stream to close cleanly
        cap.release()
        cv2.destroyAllWindows()
        print("\n[システム] シャットダウン完了。またお越しくださいませ！")

    return 0


if __name__ == "__main__":
    sys.exit(main())
