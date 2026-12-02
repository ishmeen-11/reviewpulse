"""Minimal client for any OpenAI-compatible chat API with tool calling.

Defaults to Groq (free tier). Gemini and OpenAI also expose
OpenAI-compatible endpoints, so switching is a config change:
    Groq:   base_url=https://api.groq.com/openai/v1   model=openai/gpt-oss-120b
    (Providers retire models; list yours with GET {base_url}/models and set LLM_MODEL.)
    Gemini: base_url=https://generativelanguage.googleapis.com/v1beta/openai
            model=gemini-2.0-flash
"""

from __future__ import annotations

import os
import time

import requests

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LLMError(RuntimeError):
    pass


class ChatClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: float = 45, max_retries: int = 3):
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.max_retries = max_retries
        if not self.api_key:
            raise LLMError("No API key. Set GROQ_API_KEY (or LLM_API_KEY).")

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.1, json_mode: bool = False) -> dict:
        """Send one request and return the assistant message dict."""
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        last = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body,
                                  headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                last = str(exc)
            else:
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break  # not retryable (bad key, bad request)
            time.sleep(2 ** attempt)  # 1s, 2s, 4s backoff
        raise LLMError(last or "LLM request failed")
