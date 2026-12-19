"""Async OpenAI-compatible AI client with fallback support for TokenRouter."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AIResponse:
    """Result returned by a chat completion call."""

    text: str
    model: str
    total_tokens: int = 0
    reasoning: str = ""


class AIClientError(RuntimeError):
    """Raised when all configured AI models fail to return a valid response."""


class AIClient:
    """Wrapper over AsyncOpenAI supporting primary + fallback model chain."""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        if client is not None:
            self._client = client
        else:
            if not settings.ai_api_key:
                raise ValueError("AI_API_KEY is not set in environment / .env")
            self._client = AsyncOpenAI(
                base_url=settings.ai_base_url,
                api_key=settings.ai_api_key,
                timeout=settings.ai_timeout_seconds,
                max_retries=0,
            )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        models: tuple[str, ...] | None = None,
    ) -> AIResponse:
        """Run chat completion trying primary model then fallback models."""
        model_chain = models or self._settings.model_chain
        temp = self._settings.ai_temperature if temperature is None else temperature
        tokens = max(800, self._settings.ai_max_tokens if max_tokens is None else max_tokens)

        errors: list[str] = []
        for model in model_chain:
            try:
                resp = await self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=tokens,
                )
                choice = resp.choices[0] if resp.choices else None
                msg = choice.message if choice else None
                content = (msg.content or "").strip() if msg else ""
                if not content:
                    errors.append(f"{model}: empty content (reasoning exhausted or blank reply)")
                    logger.warning("Model %s returned empty content, trying fallback", model)
                    continue

                reasoning = (getattr(msg, "reasoning_content", None) or "").strip()
                total_tokens = getattr(resp.usage, "total_tokens", 0) or 0
                return AIResponse(
                    text=content,
                    model=model,
                    total_tokens=total_tokens,
                    reasoning=reasoning,
                )
            except Exception as exc:
                errors.append(f"{model}: {exc}")
                logger.warning("Model %s failed: %s", model, exc)

        raise AIClientError("All AI models failed: " + " | ".join(errors))

    async def close(self) -> None:
        """Close underlying HTTP resources."""
        await self._client.close()
