from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import LLMConfig, get_logger, stable_cache_key

logger = get_logger("CachedChatLLM")


class CachedChatLLM:
    def __init__(self, config: LLMConfig, *, namespace: str):
        self.config = config
        self.namespace = str(namespace or "default").strip().lower() or "default"
        self.mode = str(config.mode or "mock").strip().lower()
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache")) / self.namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = None
        if self.mode == "api" and config.api_key:
            self.client = self._build_client(config)
            if self.client is None:
                self.mode = "mock"
        else:
            self.mode = "mock"

    @staticmethod
    def _build_client(config: LLMConfig):
        try:
            from openai import OpenAI
        except Exception:
            logger.warning("openai package unavailable, fallback to mock mode.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI client init failed (%s), fallback to mock mode.", exc)
            return None

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        effective_max_tokens = int(max_tokens if max_tokens is not None else getattr(self.config, "max_tokens", 1200))
        cache_path = self._cache_path(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=effective_max_tokens,
        )
        cached = self._load_cache(cache_path)
        if cached is not None:
            return cached
        if self.mode != "api" or self.client is None:
            self._save_cache(cache_path, "")
            return ""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=float(temperature),
                max_tokens=effective_max_tokens,
                timeout=90.0,
            )
            content = (response.choices[0].message.content or "").strip()
            self._save_cache(cache_path, content)
            return content
        except Exception as exc:
            logger.warning("LLM completion failed in namespace=%s (%s).", self.namespace, exc)
            self._save_cache(cache_path, "")
            return ""

    def _cache_path(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Path:
        key = stable_cache_key(
            self.config.model,
            self.namespace,
            system_prompt,
            user_prompt,
            str(temperature),
            str(max_tokens),
        )
        return self.cache_dir / f"{key}.json"

    def _load_cache(self, path: Path) -> str | None:
        if not self.cache_enabled or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if isinstance(payload, dict):
            return str(payload.get("content", ""))
        if isinstance(payload, str):
            return payload
        return None

    def _save_cache(self, path: Path, content: str) -> None:
        if not self.cache_enabled:
            return
        try:
            path.write_text(json.dumps({"content": str(content or "")}, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return


def safe_json_load(content: str) -> Any:
    if not content:
        return None
    try:
        return json.loads(content)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*([\[{][\s\S]*[\]}])\s*```", content)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            return None
    direct = re.search(r"([\[{][\s\S]*[\]}])", content)
    if direct:
        try:
            return json.loads(direct.group(1))
        except Exception:
            return None
    return None
