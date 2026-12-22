"""An opt-in, single-text provider outside the chat retry and fallback chain."""

from __future__ import annotations

import asyncio
import os
from typing import Literal

import httpx2
from openai import APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_gateway.core.daily_tokens import DailyTokens
from llm_gateway.models import BackendResult, UsageInfo


class PublicText(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    information_class: Literal["public"]
    text: str = Field(min_length=1, max_length=32768)
    max_output_tokens: int = Field(default=512, ge=16, le=4096)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty text")
        return value


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    model: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9._:-]+$")
    ledger: str = Field(min_length=1)
    daily_tokens: int = Field(gt=0)
    max_concurrent: int = Field(default=2, ge=1, le=64)
    timeout: int = Field(default=60, ge=1, le=300)


class ProviderRefusal(Exception):
    pass


class OpenAIResponses:
    def __init__(self, settings: Settings) -> None:
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("Set OPENAI_API_KEY to enable the public text endpoint")
        self.model = settings.model
        self.timeout = settings.timeout
        self._slots = asyncio.Semaphore(settings.max_concurrent)
        self._budget = DailyTokens(settings.ledger, settings.daily_tokens)
        self._client = AsyncOpenAI(
            api_key=key, base_url="https://api.openai.com/v1",
            timeout=settings.timeout, max_retries=0,
            http_client=httpx2.AsyncClient(follow_redirects=False, timeout=settings.timeout),
        )

    async def close(self) -> None:
        await self._client.close()

    async def generate(self, request: PublicText) -> BackendResult:
        async with self._slots:
            day, reserved = await self._budget.reserve(request.text, request.max_output_tokens)
            try:
                async with asyncio.timeout(self.timeout):
                    result = await self._client.responses.create(
                        input=request.text, model=self.model, store=False,
                        max_output_tokens=request.max_output_tokens,
                    )
            except APIStatusError as exc:
                if exc.code in {"content_policy_violation", "safety_violation", "content_filter"}:
                    raise ProviderRefusal from None
                raise

            usage = UsageInfo()
            if result.usage is not None:
                source = result.usage
                cached = getattr(source.input_tokens_details, "cached_tokens", 0) or 0
                total = source.input_tokens + source.output_tokens
                await self._budget.settle(day, reserved, total)
                usage = UsageInfo(
                    prompt_tokens=source.input_tokens, completion_tokens=source.output_tokens,
                    total_tokens=total, cache_hit_tokens=cached,
                    cache_miss_tokens=max(0, source.input_tokens - cached),
                )
            if (getattr(result.incomplete_details, "reason", None) == "content_filter"
                    or getattr(result.error, "code", None) == "content_filter"
                    or any(part.type == "refusal" for item in result.output
                           if item.type == "message" for part in item.content)):
                raise ProviderRefusal
            if result.status != "completed" or result.error or not result.output_text.strip():
                raise RuntimeError("No complete response")
            return BackendResult(content=result.output_text, usage=usage)
