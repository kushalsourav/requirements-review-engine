"""Per-model circuit breaker.

After BREAKER_FAILURES failures in a row (default 3), a model is skipped for BREAKER_COOLDOWN_S
seconds (default 300) instead of being tried, retried and timed out on every review. After the
cooldown one call is let through ("half open"): success closes the circuit, failure opens it again.

MemoryBreaker is for tests and single runs; PgBreaker shares the state between workers through the
`circuit_breakers` table, so one worker's failures protect the others."""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone


def _limits() -> tuple[int, float]:
    return int(os.environ.get("BREAKER_FAILURES", "3")), float(os.environ.get("BREAKER_COOLDOWN_S", "300"))


class MemoryBreaker:
    def __init__(self, failures: int | None = None, cooldown_s: float | None = None, clock=time.time):
        f, c = _limits()
        self.max_failures, self.cooldown = failures or f, cooldown_s or c
        self.clock = clock
        self.rows: dict[str, dict] = {}

    def allow(self, model: str) -> bool:
        r = self.rows.get(model)
        return not r or not r["open_until"] or self.clock() >= r["open_until"]

    def state(self, model: str) -> dict:
        r = self.rows.get(model) or {}
        until = r.get("open_until")
        return {"failures": r.get("failures", 0), "retry_in_s": max(0, round(until - self.clock())) if until else 0,
                "last_error": r.get("last_error")}

    def success(self, model: str) -> None:
        self.rows.pop(model, None)

    def failure(self, model: str, error: str = "") -> None:
        r = self.rows.setdefault(model, {"failures": 0, "open_until": None, "last_error": None})
        r["failures"] += 1
        r["last_error"] = error
        if r["failures"] >= self.max_failures:
            r["open_until"] = self.clock() + self.cooldown


class PgBreaker:
    """Same behaviour, state in Postgres (one row per model). Opens its own autocommit connection."""

    def __init__(self, dsn: str, failures: int | None = None, cooldown_s: float | None = None):
        import psycopg
        f, c = _limits()
        self.max_failures, self.cooldown = failures or f, cooldown_s or c
        self.conn = psycopg.connect(dsn, autocommit=True)

    def allow(self, model: str) -> bool:
        row = self.conn.execute("SELECT open_until FROM circuit_breakers WHERE model = %s", (model,)).fetchone()
        return not row or row[0] is None or row[0] <= datetime.now(timezone.utc)

    def state(self, model: str) -> dict:
        row = self.conn.execute("SELECT failures, open_until, last_error FROM circuit_breakers WHERE model = %s",
                                (model,)).fetchone()
        if not row:
            return {"failures": 0, "retry_in_s": 0, "last_error": None}
        until = row[1]
        left = max(0, round((until - datetime.now(timezone.utc)).total_seconds())) if until else 0
        return {"failures": row[0], "retry_in_s": left, "last_error": row[2]}

    def success(self, model: str) -> None:
        self.conn.execute("DELETE FROM circuit_breakers WHERE model = %s", (model,))

    def failure(self, model: str, error: str = "") -> None:
        self.conn.execute(
            """INSERT INTO circuit_breakers (model, failures, last_error, updated_at) VALUES (%s, 1, %s, now())
               ON CONFLICT (model) DO UPDATE SET failures = circuit_breakers.failures + 1,
                   last_error = EXCLUDED.last_error, updated_at = now(),
                   open_until = CASE WHEN circuit_breakers.failures + 1 >= %s
                                     THEN now() + make_interval(secs => %s) ELSE circuit_breakers.open_until END""",
            (model, error[:500], self.max_failures, self.cooldown))
