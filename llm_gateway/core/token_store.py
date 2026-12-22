"""Single-worker token counters with an atomic, versioned snapshot."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import tempfile
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("llm-gw.token_store")

_MAX_SNAPSHOT = 8 * 1024 * 1024


class _CallerBucket:
    """Mutable counters for a single (caller, model, date) triple."""

    __slots__ = (
        "caller", "model", "date",
        "calls", "prompt_tokens", "completion_tokens",
        "cache_hit_tokens", "cache_miss_tokens",
    )

    def __init__(self, caller: str, model: str, date: str) -> None:
        self.caller = caller
        self.model = model
        self.date = date
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cache_hit_tokens = 0
        self.cache_miss_tokens = 0

    def to_dict(self) -> dict:
        return {
            "caller": self.caller,
            "model": self.model,
            "date": self.date,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }

class TokenStore:
    """Central token accounting store."""

    def __init__(
        self,
        stats_file: str = "logs/token_stats.json",
        flush_interval_s: int = 300,
        retention_days: int = 7,
        pricing: dict | None = None,
    ) -> None:
        # Never overwrite a legacy append-only export.
        stats_file = os.fspath(stats_file)
        if stats_file.endswith(".jsonl"):
            stats_file += ".snapshot.json"
        self._stats_file = Path(stats_file)
        self._stopping = asyncio.Event()
        if type(flush_interval_s) is not int or flush_interval_s <= 0:
            raise ValueError("Set a positive flush interval in seconds")
        self._flush_interval_s = flush_interval_s
        self._retention_days = retention_days
        self._pricing = pricing or {}

        self._buckets: dict[tuple[str, str, str], _CallerBucket] = {}
        self._lock = asyncio.Lock()

        self._total_calls = 0
        self._hourly_calls: list[float] = []

        self._flush_task: asyncio.Task | None = None

    def start_flush_loop(self) -> None:
        """Start the background flush task. Call once at app startup."""
        if self._flush_task is None:
            self._read_snapshot()
            self._stopping.clear()
            self._flush_task = asyncio.create_task(self._flush_loop())

    async def shutdown(self) -> None:
        """Flush remaining data and cancel the background task."""
        if self._flush_task:
            self._stopping.set()
            await self._flush_task
            self._flush_task = None
        await self._prune_old_data()
        await self._flush_to_disk()

    async def record(
        self,
        caller: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_hit_tokens: int = 0,
        cache_miss_tokens: int = 0,
    ) -> None:
        """Record a single LLM call's token usage. Thread-safe."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = (caller, model, today)
        now = time.monotonic()

        async with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _CallerBucket(caller, model, today)
                self._buckets[key] = bucket

            bucket.calls += 1
            bucket.prompt_tokens += prompt_tokens
            bucket.completion_tokens += completion_tokens
            bucket.cache_hit_tokens += cache_hit_tokens
            bucket.cache_miss_tokens += cache_miss_tokens

            self._total_calls += 1
            self._hourly_calls.append(now)

    @property
    def total_calls(self) -> int:
        return self._total_calls

    @property
    def calls_last_1h(self) -> int:
        cutoff = time.monotonic() - 3600
        self._hourly_calls = [t for t in self._hourly_calls if t > cutoff]
        return len(self._hourly_calls)

    async def get_stats(
        self,
        since: datetime | None = None,
        group_by: str = "caller",
    ) -> dict:
        """Aggregate stats for the /stats endpoint."""
        if since is None:
            since = datetime.now(timezone.utc) - timedelta(hours=24)

        since_date = since.strftime("%Y-%m-%d")
        now_str = datetime.now(timezone.utc).isoformat(timespec="seconds")

        async with self._lock:
            filtered = [
                b for b in self._buckets.values()
                if b.date >= since_date
            ]

        total_calls = sum(b.calls for b in filtered)
        total_prompt = sum(b.prompt_tokens for b in filtered)
        total_completion = sum(b.completion_tokens for b in filtered)
        total_cache_hit = sum(b.cache_hit_tokens for b in filtered)
        total_tokens = total_prompt + total_completion

        costs = [self._estimate_cost(b) for b in filtered]
        estimated_cost = None if None in costs else round(sum(costs), 6)

        grouped: dict[str, dict] = defaultdict(lambda: {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "cache_hit_tokens": 0,
        })
        for bucket in filtered:
            group_key = bucket.caller if group_by == "caller" else bucket.model
            entry = grouped[group_key]
            entry["calls"] += bucket.calls
            entry["prompt_tokens"] += bucket.prompt_tokens
            entry["completion_tokens"] += bucket.completion_tokens
            entry["total_tokens"] += bucket.prompt_tokens + bucket.completion_tokens
            entry["cache_hit_tokens"] += bucket.cache_hit_tokens

        by_group = [
            {"caller" if group_by == "caller" else "model": key, **vals}
            for key, vals in sorted(grouped.items(), key=lambda x: -x[1]["calls"])
        ]

        return {
            "period": f"{since.isoformat(timespec='seconds')} / {now_str}",
            "total": {
                "calls": total_calls,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "total_tokens": total_tokens,
                "cache_hit_tokens": total_cache_hit,
                "estimated_cost_usd": estimated_cost,
            },
            f"by_{group_by}": by_group,
        }

    async def get_recent_entries(self) -> list[dict]:
        """Return all current bucket data (for /logs fallback)."""
        async with self._lock:
            return [b.to_dict() for b in self._buckets.values()]

    def _estimate_cost(self, bucket: _CallerBucket) -> float | None:
        rates = self._pricing.get(bucket.model)
        if not isinstance(rates, dict):
            return None
        input_rate = rates.get("input_per_1m")
        output_rate = rates.get("output_per_1m")
        if not all(type(n) in (float, int) and n >= 0 for n in (input_rate, output_rate)):
            return None
        return (bucket.prompt_tokens * input_rate + bucket.completion_tokens * output_rate) / 1_000_000

    async def _flush_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=self._flush_interval_s)
            except TimeoutError:
                try:
                    await self._prune_old_data()
                    await self._flush_to_disk()
                except (OSError, ValueError):
                    logger.warning("Could not update token snapshot")

    async def _flush_to_disk(self) -> None:
        async with self._lock:
            rows = [bucket.to_dict() for bucket in self._buckets.values()]
        await asyncio.to_thread(self._write_snapshot, rows)

    def _write_snapshot(self, rows: list[dict]) -> None:
        payload = json.dumps({"version": 1, "buckets": rows}, separators=(",", ":")).encode()
        if len(payload) > _MAX_SNAPSHOT:
            raise ValueError("Token snapshot too large")
        parent = self._stats_file.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=parent, delete=False) as out:
            temporary = Path(out.name)
            try:
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
                out.close()
                os.replace(temporary, self._stats_file)
            finally:
                temporary.unlink(missing_ok=True)

    def _read_snapshot(self) -> None:
        if not self._stats_file.exists():
            return
        with self._stats_file.open("rb") as stream:
            raw = stream.read(_MAX_SNAPSHOT + 1)
        if len(raw) > _MAX_SNAPSHOT:
            raise ValueError("Token snapshot too large")
        data = json.loads(raw)
        if (not isinstance(data, dict) or data.get("version") != 1
                or not isinstance(data.get("buckets"), list)):
            raise ValueError("Invalid token snapshot")
        today = datetime.now(timezone.utc).date()
        cutoff = today - timedelta(days=self._retention_days)
        restored = {}
        for row in data["buckets"]:
            fields = ("caller", "model", "date")
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in fields):
                raise ValueError("Invalid token bucket")
            day = datetime.strptime(row["date"], "%Y-%m-%d").date()
            if not cutoff <= day <= today:
                continue
            key = row["caller"], row["model"], row["date"]
            bucket = _CallerBucket(*key)
            for field in ("calls", "prompt_tokens", "completion_tokens",
                          "cache_hit_tokens", "cache_miss_tokens"):
                if type(row.get(field)) is not int or row[field] < 0:
                    raise ValueError("Invalid token counter")
                setattr(bucket, field, row[field])
            restored[key] = bucket
        self._buckets = restored

    async def _prune_old_data(self) -> None:
        """Remove buckets older than retention_days."""
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=self._retention_days)
        ).strftime("%Y-%m-%d")

        async with self._lock:
            stale_keys = [k for k, b in self._buckets.items() if b.date < cutoff]
            for key in stale_keys:
                del self._buckets[key]
            if stale_keys:
                logger.debug("[LLM-GW] token_store pruned %d stale buckets", len(stale_keys))
