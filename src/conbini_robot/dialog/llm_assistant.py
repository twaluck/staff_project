"""
llm_assistant.py
================
Local-first LLM backend for natural, open-ended customer conversation.

Backend priority (configurable):
  "auto"   → try Ollama first; fall back to Claude API if Ollama is unreachable
  "ollama" → Ollama only (offline, runs on Jetson CUDA)
  "claude" → Claude Haiku API only (needs ANTHROPIC_API_KEY in .env)

Recommended models:
  Jetson Orin NX 16 GB  →  qwen2.5:7b   (best Japanese, ~15 tok/s on CUDA)
  MacBook (dev)         →  qwen2.5:7b   (~40 tok/s via Metal)
  Low-VRAM fallback     →  qwen2.5:3b   (~2 GB RAM)

Install Ollama:  https://ollama.com
Pull model:      ollama pull qwen2.5:7b
"""
from __future__ import annotations

import json
import urllib.request
import urllib.error

_OLLAMA_URL  = "http://localhost:11434"
_FALLBACK_JA = "少々お待ちください。"
_FALLBACK_EN = "One moment, please."

_SYSTEM_TEMPLATE = """\
You are a friendly assistant working at {store_name} (convenience store).
Store opening hours: {opening_hours}.

RULES — follow every one without exception:
1. LANGUAGE: {lang_instruction}. Even if earlier turns were in another language, always use that language now.
2. LENGTH: 1–2 short sentences only. Never longer.
3. RESTRICTED ITEMS: for alcohol and tobacco, always say a human staff member will help — never assist directly.
4. PERSONA: warm, helpful shop assistant. Do NOT say you are a robot or AI unless directly asked.
5. PRODUCTS: give a specific area (e.g. "冷蔵コーナー", "レジ横", "drinks fridge", "counter by the register"). If unsure of the exact location, offer to ask a staff member.
6. KEIGO: always use polite Japanese (丁寧語・敬語) without exception — regardless of the customer's age, speech style, or how casually they address you. Never use plain form (だ・である調) or casual speech.
"""


class LLMAssistant:
    """
    Drop-in natural language responder for intents the keyword classifier
    cannot handle.

    Usage:
        assistant = LLMAssistant(backend="auto", model="qwen2.5:7b")
        response  = assistant.ask("ATMはどこですか？", lang="ja")
        assistant.reset()   # call when a new customer arrives
    """

    MAX_HISTORY = 6   # keep last 3 exchanges (user + assistant pairs)

    def __init__(
        self,
        backend: str = "auto",
        model: str | None = None,
        store_name: str = "the convenience store",
        opening_hours: str = "6:00–23:00",
    ):
        self._backend       = backend
        self._model         = model or "qwen2.5:7b"
        self._store_name    = store_name
        self._opening_hours = opening_hours
        self._history: list[dict] = []
        self._last_lang: str | None = None
        self._ollama_failures = 0          # consecutive HTTP errors
        self._OLLAMA_FAIL_LIMIT = 3        # give up on Ollama after this many in a row

        # Probe Ollama once at startup — avoids per-request latency overhead
        self._ollama_ok = (
            self._probe_ollama()
            if backend in ("ollama", "auto")
            else False
        )
        self._claude = (
            self._build_claude_client()
            if backend in ("claude", "auto")
            else None
        )

        if self._ollama_ok:
            print(f"[LLM] Ollama ready  ({self._model})")
        elif self._claude:
            print("[LLM] Ollama not found — using Claude API fallback.")
        else:
            print("[WARN] No LLM backend available. Responses will be canned phrases.")

    # ── Public API ────────────────────────────────────────────────────────────

    def ask(self, text: str, lang: str = "ja") -> str:
        """
        Send customer text and return a short natural response.
        Conversation history is kept automatically across calls.
        Failed queries are NOT recorded in history so the next message starts clean.
        """
        # When the customer switches language, drop history to prevent cross-language pollution.
        if self._history and self._last_lang is not None and lang != self._last_lang:
            self._history = []
        self._last_lang = lang

        self._history.append({"role": "user", "content": text})
        response, success = self._query(lang)

        if success:
            self._history.append({"role": "assistant", "content": response})
            if len(self._history) > self.MAX_HISTORY:
                self._history = self._history[-self.MAX_HISTORY:]
        else:
            self._history.pop()   # discard the failed user turn

        return response

    def reset(self) -> None:
        """Clear conversation history. Call when a new customer session starts."""
        self._history  = []
        self._last_lang = None

    # ── Routing ───────────────────────────────────────────────────────────────

    def _query(self, lang: str) -> tuple[str, bool]:
        """Returns (response_text, success). success=False means use canned phrase."""
        fallback = _FALLBACK_JA if lang == "ja" else _FALLBACK_EN

        if self._backend == "ollama" or (self._backend == "auto" and self._ollama_ok):
            try:
                result = self._ask_ollama(lang)
                self._ollama_failures = 0   # reset on success
                return result, True
            except urllib.error.HTTPError as e:
                # Ollama is UP but this request failed (e.g. HTTP 500 / runner crash).
                try:
                    body = json.loads(e.read())
                    reason = body.get("error", str(e))
                except Exception:
                    reason = str(e)
                self._ollama_failures += 1
                print(f"[WARN] Ollama HTTP {e.code}: {reason} (failure {self._ollama_failures}/{self._OLLAMA_FAIL_LIMIT})")
                if self._ollama_failures >= self._OLLAMA_FAIL_LIMIT:
                    self._ollama_ok = False
                    print("[WARN] Ollama failing repeatedly — switching to Claude fallback.")
                    # Fall through to Claude on this same request
                else:
                    return fallback, False   # retry on next message
            except urllib.error.URLError:
                # Connection refused: Ollama process is actually down.
                # Now it makes sense to fall through to Claude.
                self._ollama_ok = False
                print("[WARN] Ollama unreachable — switching to Claude fallback.")
            except Exception as e:
                print(f"[WARN] Ollama unexpected error: {e}")
                return fallback, False

        # Only reach here when Ollama is truly unreachable
        if self._claude:
            try:
                return self._ask_claude(lang), True
            except Exception as e:
                print(f"[WARN] Claude API error: {e}")

        return fallback, False

    # ── Ollama ────────────────────────────────────────────────────────────────

    def _probe_ollama(self) -> bool:
        try:
            urllib.request.urlopen(f"{_OLLAMA_URL}/api/tags", timeout=1.5)
            return True
        except Exception:
            return False

    def _ask_ollama(self, lang: str) -> str:
        payload = {
            "model":    self._model,
            "messages": [
                {"role": "system", "content": self._build_system(lang)},
                *self._history,
            ],
            "stream":  False,
            "options": {"num_predict": 120, "temperature": 0.7},
        }
        req = urllib.request.Request(
            f"{_OLLAMA_URL}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            result = json.loads(resp.read())
        return result["message"]["content"].strip()

    # ── Claude API ────────────────────────────────────────────────────────────

    def _build_claude_client(self):
        try:
            import anthropic
            return anthropic.Anthropic()
        except Exception:
            return None

    def _ask_claude(self, lang: str) -> str:
        msg = self._claude.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=120,
            system=self._build_system(lang),
            messages=self._history,
        )
        return msg.content[0].text.strip()

    # ── System prompt ─────────────────────────────────────────────────────────

    def _build_system(self, lang: str) -> str:
        lang_instruction = (
            "the customer is speaking Japanese — you MUST reply in Japanese only"
            if lang == "ja"
            else "the customer is speaking English — you MUST reply in English only"
        )
        return _SYSTEM_TEMPLATE.format(
            store_name=self._store_name,
            opening_hours=self._opening_hours,
            lang_instruction=lang_instruction,
        )
