"""Single-host admission control. Keeps no text, identities or provider credentials."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


class BudgetExceeded(Exception):
    pass


class DailyTokens:
    """Reserve before sending. Keep reservations when usage is unknown."""

    def __init__(self, ledger: str, limit: int) -> None:
        if type(limit) is not int or limit <= 0 or not ledger.strip() or ledger == ":memory:":
            raise ValueError("Set a positive daily token limit and a persistent SQLite path")
        self.path = Path(ledger)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.limit = limit

    def _apply(self, day: str, delta: int, enforce_limit: bool) -> None:
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS daily (day TEXT PRIMARY KEY, "
                       "tokens INTEGER NOT NULL CHECK (tokens >= 0))")
            db.execute("INSERT OR IGNORE INTO daily VALUES (?, 0)", (day,))
            db.execute("UPDATE daily SET tokens = tokens + ? WHERE day = ?", (delta, day))
            used, = db.execute("SELECT tokens FROM daily WHERE day = ?", (day,)).fetchone()
            if enforce_limit and used > self.limit:
                raise BudgetExceeded  # rollback also undoes the increment

    async def reserve(self, text: str, max_output: int) -> tuple[str, int]:
        day = datetime.now(timezone.utc).date().isoformat()
        # Conservative text estimate with framing headroom, not provider billing.
        estimate = len(text.encode("utf-8")) + 1024 + max_output
        await asyncio.to_thread(self._apply, day, estimate, True)
        return day, estimate

    async def settle(self, day: str, reserved: int, actual: int) -> None:
        if type(actual) is not int or actual < 0:
            raise ValueError("Invalid provider usage")
        # Charge the original UTC day, even across midnight. Record overages in full.
        await asyncio.to_thread(self._apply, day, actual - reserved, False)
