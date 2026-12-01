"""Single LLM wrapper: provider swap, SQLite cache, daily budget, pacing, retry.

Design for the Gemini free tier (about 20 requests/day, 5/min):
  * every identical request is cached, so a repeat never costs quota
  * a hard daily budget raises BudgetExceeded before the API does
  * calls are paced to stay under the per-minute limit
  * 429s and malformed output are retried with backoff (each attempt counts)
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from pydantic import BaseModel

PACIFIC = ZoneInfo("America/Los_Angeles")  # Gemini daily quota resets at midnight Pacific


class BudgetExceeded(RuntimeError):
    """Daily request budget used up."""


class LLMError(RuntimeError):
    """All retries failed."""


class Provider:
    name = "base"
    metered = True  # counts against the daily budget

    def generate(self, model: str, system: str, prompt: str,
                 schema: type[BaseModel], temperature: float) -> BaseModel:
        raise NotImplementedError


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, api_key: str | None = None):
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (get one at aistudio.google.com).")
        from google.genai import types

        # 60 s cap so a stalled connection fails loudly instead of hanging forever
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))

    def generate(self, model, system, prompt, schema, temperature):
        from google.genai import types

        resp = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        return schema.model_validate_json(resp.text)


class ClaudeProvider(Provider):
    """Forced tool call gives schema-shaped JSON without relying on any beta feature."""

    name = "claude"

    def __init__(self, api_key: str | None = None):
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("Set ANTHROPIC_API_KEY.")
        self.client = anthropic.Anthropic(api_key=key)

    def generate(self, model, system, prompt, schema, temperature):
        resp = self.client.messages.create(
            model=model,
            max_tokens=2000,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            tools=[{
                "name": "emit",
                "description": "Return the result in the required structure.",
                "input_schema": schema.model_json_schema(),
            }],
            tool_choice={"type": "tool", "name": "emit"},
        )
        for block in resp.content:
            if block.type == "tool_use":
                return schema.model_validate(block.input)
        raise ValueError("No tool_use block in response")


DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "claude": "claude-haiku-5-5",
    "mock": "mock",
}


def make_provider(name: str, api_key: str | None = None) -> Provider:
    if name == "gemini":
        return GeminiProvider(api_key)
    if name == "claude":
        return ClaudeProvider(api_key)
    if name == "mock":
        from .mock import MockProvider

        return MockProvider()
    raise ValueError(f"Unknown provider {name!r}")


class LLM:
    def __init__(
        self,
        provider: Provider,
        model: str | None = None,
        db_path: str | Path = "data/llm_cache.sqlite",
        daily_budget: int = 18,
        rpm: float = 4,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], str] | None = None,
    ):
        self.provider = provider
        self.model = model or DEFAULT_MODELS.get(provider.name, "mock")
        self.daily_budget = daily_budget
        self.min_gap = 60.0 / rpm if rpm else 0.0
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._today = today or (lambda: datetime.now(PACIFIC).strftime("%Y-%m-%d"))
        self._last_call: float | None = None
        self.stats = {"live_calls": 0, "cache_hits": 0}

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS cache(
                key TEXT PRIMARY KEY, response TEXT, created TEXT);
            CREATE TABLE IF NOT EXISTS usage(
                day TEXT, provider TEXT, count INTEGER, PRIMARY KEY(day, provider));
            """
        )

    # ---- budget -------------------------------------------------------
    def used_today(self) -> int:
        row = self.db.execute(
            "SELECT count FROM usage WHERE day=? AND provider=?",
            (self._today(), self.provider.name),
        ).fetchone()
        return row[0] if row else 0

    def remaining(self) -> int | None:
        if not self.provider.metered:
            return None
        return max(0, self.daily_budget - self.used_today())

    def _reserve(self) -> None:
        if not self.provider.metered:
            return
        if self.used_today() >= self.daily_budget:
            raise BudgetExceeded(
                f"Daily budget of {self.daily_budget} requests reached. "
                "Cached results still work; try again after midnight Pacific "
                "or raise the budget."
            )
        self.db.execute(
            "INSERT INTO usage(day, provider, count) VALUES(?,?,1) "
            "ON CONFLICT(day, provider) DO UPDATE SET count=count+1",
            (self._today(), self.provider.name),
        )
        self.db.commit()
        if self._last_call is not None:
            wait = self.min_gap - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def _refund(self) -> None:
        if self.provider.metered:
            self.db.execute(
                "UPDATE usage SET count=MAX(0,count-1) WHERE day=? AND provider=?",
                (self._today(), self.provider.name))
            self.db.commit()

    @staticmethod
    def _is_fatal(text: str) -> bool:
        """Config errors that retrying cannot fix (bad model name, bad key, bad schema)."""
        return bool(re.search(r"\b(400|401|403|404)\b", text[:60])) or any(
            w in text for w in ("NOT_FOUND", "PERMISSION_DENIED", "UNAUTHENTICATED",
                                "INVALID_ARGUMENT", "API key not valid"))

    # ---- cache --------------------------------------------------------
    def _key(self, system, prompt, schema, temperature) -> str:
        raw = "\x1f".join([self.provider.name, self.model, schema.__name__,
                           str(temperature), system, prompt])
        return hashlib.sha256(raw.encode()).hexdigest()

    # ---- main entry ---------------------------------------------------
    def call(self, system: str, prompt: str, schema: type[BaseModel],
             temperature: float = 0.2, force: bool = False) -> BaseModel:
        """Run one request. `force=True` skips the cache *read* so a fresh answer is
        generated (it still costs quota, and the new answer replaces the cached one)."""
        key = self._key(system, prompt, schema, temperature)
        row = None if force else self.db.execute(
            "SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        if row:
            try:
                out = schema.model_validate_json(row[0])
                self.stats["cache_hits"] += 1
                return out
            except Exception:
                pass  # corrupt or schema changed: fall through to a live call

        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._reserve()
            try:
                out = self.provider.generate(self.model, system, prompt, schema, temperature)
                self.stats["live_calls"] += 1
                self.db.execute(
                    "INSERT OR REPLACE INTO cache(key, response, created) VALUES(?,?,?)",
                    (key, out.model_dump_json(), datetime.now().isoformat()),
                )
                self.db.commit()
                return out
            except BudgetExceeded:
                raise
            except Exception as e:  # rate limit, bad JSON, network
                last = e
                text = str(e)
                if self._is_fatal(text):
                    self._refund()  # no quota was used
                    raise LLMError(f"Request rejected (not retried): {text[:400]}")
                if attempt == self.max_retries:
                    break
                if "429" in text or "RESOURCE_EXHAUSTED" in text:
                    if "per day" in text.lower() or "PerDay" in text:
                        raise BudgetExceeded(f"Provider says daily quota is gone: {text[:200]}")
                    self._sleep(30 * (attempt + 1))
                else:
                    self._sleep(2 ** (attempt + 1))
        raise LLMError(f"LLM call failed after {self.max_retries + 1} attempts: {last}")


def make_llm(provider: str = "mock", model: str | None = None, api_key: str | None = None,
             **kw) -> LLM:
    return LLM(make_provider(provider, api_key), model=model, **kw)
