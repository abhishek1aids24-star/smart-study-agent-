"""Unified LLM provider supporting Offline Grounded mode, Gemini, OpenAI, and local Ollama.

Uses standard REST calls via `requests` to guarantee zero native C++/gRPC build issues
on Apple Silicon (Mac M2 Air, arm64 macOS) across Python 3.10-3.13.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional
import requests

from src.config import AppConfig


class LLMProvider:
    """Thin, reliable adapter over Gemini, OpenAI, Ollama, or Offline Deterministic mode."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()

    @property
    def active_provider(self) -> str:
        provider = (self.config.llm_provider or "offline").lower()
        if provider == "gemini" and not self.config.gemini_api_key:
            return "offline"
        if provider == "openai" and not self.config.openai_api_key:
            return "offline"
        return provider

    @property
    def is_live_llm(self) -> bool:
        return self.active_provider in {"gemini", "openai", "ollama"}

    def status_label(self) -> str:
        p = self.active_provider
        if p == "gemini":
            return f"Google Gemini ({self.config.gemini_model})"
        if p == "openai":
            return f"OpenAI ({self.config.openai_model})"
        if p == "ollama":
            return f"Local Ollama ({self.config.ollama_model})"
        return "Offline Grounded Engine (No API Key Required)"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.15,
        timeout: int = 45,
    ) -> Optional[Dict[str, Any]]:
        """Invoke configured LLM expecting a JSON object; returns None on offline mode or error."""
        if not self.is_live_llm:
            return None

        raw_text = self.generate_text(
            system_prompt=system_prompt + "\nRespond with strictly valid JSON only.",
            user_prompt=user_prompt,
            temperature=temperature,
            timeout=timeout,
            json_mode=True,
        )
        if not raw_text:
            return None
        return self._extract_json(raw_text)

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        timeout: int = 45,
        json_mode: bool = False,
    ) -> Optional[str]:
        provider = self.active_provider
        try:
            if provider == "gemini":
                return self._call_gemini(system_prompt, user_prompt, temperature, timeout, json_mode)
            if provider == "openai":
                return self._call_openai(system_prompt, user_prompt, temperature, timeout, json_mode)
            if provider == "ollama":
                return self._call_ollama(system_prompt, user_prompt, temperature, timeout, json_mode)
        except Exception:
            return None
        return None

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout: int,
        json_mode: bool,
    ) -> Optional[str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_model}:generateContent?key={self.config.gemini_api_key}"
        )
        gen_cfg: Dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip() or None

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout: int,
        json_mode: bool,
    ) -> Optional[str]:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.openai_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _call_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout: int,
        json_mode: bool,
    ) -> Optional[str]:
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.config.ollama_model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip() or None

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        cleaned = text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                    return parsed if isinstance(parsed, dict) else None
                except json.JSONDecodeError:
                    return None
            return None
