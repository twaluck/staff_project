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
import sys
import tempfile
import threading
import time
from datetime import datetime

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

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

_speak_lock = threading.Lock()


def speak(text: str, lang: str = "ja") -> None:
    print(f"  [ROBOT] {text}")

    def _play():
        with _speak_lock:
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
                except Exception as e:
                    print(f"[WARN] file cleanup: {e}")

            except Exception as e:
                print(f"[TTS ERROR] {e}")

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

_assistant: dict | None = None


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
        _reset_session()
        if _assistant:
            _assistant["corrector"].reset()
            _assistant["chat"].reset()
        sm.mark_greeted(ws)   # prevent re-greeting the same person
        phrase = choose_greeting(
            age_bracket="adult",
            time_of_day=_time_of_day(),
            lang_conf=_get_lang_conf(),  # {} → bilingual until customer speaks
        )
        speak(phrase, lang=tl)

    elif new == State.LISTENING:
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
        vad = VAD()
        sr  = SpeechRecognizer(model_size="medium")
        lid = LanguageID(model=sr._model)
        print("[INFO] Audio pipeline ready (VAD + Whisper medium + ASR correction).")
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
                ev = vad.process(chunk.flatten())
                buffer_audio.extend(chunk.flatten())

                # --- Real-time partial processing every 0.5s ---
                if time.time() - last_process_time > 0.5 and len(buffer_audio) > 0:
                    audio_partial = buffer_audio.copy()
                    buffer_audio = []
                    last_process_time = time.time()

                    try:
                        lid_result = lid.detect(audio_partial)
                        lang       = lid_result["lang"]
                        conf       = lid_result["confidence"]
                        _set_lang(lang, conf)

                        result = sr.transcribe(audio_partial, language=lang)
                        text   = result["text"].strip()
                        if not text:
                            continue

                        # --- ASR Correction using LLM ---
                        if _assistant:
                            try:
                                corrected = _assistant["corrector"].ask(
                                    f"音声認識結果を自然な文章に修正してください:\n{text}",
                                    lang
                                )
                                if corrected:
                                    text = corrected.strip()
                            except Exception as e:
                                print(f"[ASR CORRECTION ERROR] {e}")

                        print(f"  [REALTIME/{lang.upper()}] {text}")

                        # Quick response only when customer has addressed the robot
                        with _session_lock:
                            is_activated = _session["activated"]
                        if is_activated and _assistant:
                            response = _assistant["chat"].ask(text, lang)
                            speak(response, lang=lang[:2])

                    except Exception as e:
                        print(f"[REALTIME ERROR] {e}")

                if ev is None or ev["type"] != "speech_end":
                    continue

                audio      = ev["audio"]
                lid_result = lid.detect(audio)
                lang       = lid_result["lang"]
                conf       = lid_result["confidence"]
                _set_lang(lang, conf)

                result = sr.transcribe(audio, language=lang)
                text   = result["text"].strip()
                if not text:
                    continue

                # --- ASR Correction using LLM ---
                if _assistant:
                    try:
                        corrected = _assistant["corrector"].ask(
                            f"""
以下は音声認識結果です。発音の違いや誤認識が含まれている可能性があります。
自然で正しい{ '日本語' if lang == 'ja' else 'English' }に修正してください。

{text}
""",
                            lang
                        )
                        if corrected:
                            text = corrected.strip()
                    except Exception as e:
                        print(f"[ASR CORRECTION ERROR] {e}")

                print(f"  [CUSTOMER/{lang.upper()}] {text}")

                # ── Explicit language-switch detection ────────────────────────
                t_lower = text.lower()
                if "日本語で" in text or "にほんごで" in text:
                    _lock_lang("ja")
                    if _assistant:
                        _assistant["corrector"].reset()
                        _assistant["chat"].reset()
                    speak("はい、日本語でお話しします。", lang="ja")
                    continue
                if any(k in t_lower for k in ("in english", "speak english", "english please")):
                    _lock_lang("en")
                    if _assistant:
                        _assistant["corrector"].reset()
                        _assistant["chat"].reset()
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
                    # Use LLM for a specific, natural product-search response
                    # regardless of which state the robot is currently in.
                    _set_had_interaction()
                    if _assistant:
                        response = _assistant["chat"].ask(text, lang)
                    else:
                        response = "少々お待ちください。" if lang == "ja" else "One moment, please."
                    speak(response, lang=lang[:2])
                    bus.publish({"type": "intent_detected", "text": text,
                                 "language": lang, "lang_conf": {lang: conf}, "intent": intent})

                elif intent == "unknown":
                    if _assistant:
                        response = _assistant["chat"].ask(text, lang)
                    else:
                        response = "少々お待ちください。" if lang == "ja" else "One moment, please."
                    speak(response, lang=lang[:2])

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
    """Load store + robot configs and return a configured LLMAssistant."""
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

    llm_cfg    = robot_cfg.get("llm", {})
    # --- Two-model setup ---
    correction_model = llm_cfg.get("correction_model", "qwen2.5:7b")
    chat_model       = llm_cfg.get("chat_model", "llama3:8b")

    assistant = {
        "corrector": LLMAssistant(
            backend=llm_cfg.get("backend", "auto"),
            model=correction_model,
            store_name=store_name,
            opening_hours=opening_hours,
        ),
        "chat": LLMAssistant(
            backend=llm_cfg.get("backend", "auto"),
            model=chat_model,
            store_name=store_name,
            opening_hours=opening_hours,
        )
    }

    return assistant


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
