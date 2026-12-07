"""Postgres-backed job queue.

- claim:   FOR UPDATE SKIP LOCKED so many workers can run safely in parallel
- retry:   exponential backoff (10s, 20s, 40s ...) up to max_attempts
- dead:    after max_attempts the job is 'dead' and the review is 'failed'
- reaper:  jobs stuck in 'running' (worker crashed) are put back in the queue
"""
from __future__ import annotations

import json

import psycopg
from psycopg.rows import dict_row

from .schemas import SCHEMA_VERSION, policies

STALE_AFTER = "5 minutes"


def claim(conn: psycopg.Connection) -> dict | None:
    with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            UPDATE jobs SET status = 'running', locked_at = now(), attempts = attempts + 1
            WHERE id = (
              SELECT id FROM jobs
              WHERE status = 'queued' AND run_after <= now()
              ORDER BY created_at
              FOR UPDATE SKIP LOCKED
              LIMIT 1
            )
            RETURNING id, review_id, attempts, max_attempts, kind, payload
            """
        )
        job = cur.fetchone()
        if not job:
            return None
        cur.execute("UPDATE reviews SET status = 'processing', updated_at = now() WHERE id = %s", (job["review_id"],))
        cur.execute("SELECT contract_text, policy FROM reviews WHERE id = %s", (job["review_id"],))
        job.update(cur.fetchone())
        return job


def complete(conn: psycopg.Connection, job: dict, result: dict) -> None:
    """Write requirements, policy terms and findings, then mark done — all in one transaction."""
    review_id = job["review_id"]
    with conn.transaction(), conn.cursor() as cur:
        # Clear partial output from an earlier failed attempt
        for table in ("findings", "requirements", "policy_terms"):
            cur.execute(f"DELETE FROM {table} WHERE review_id = %s", (review_id,))

        for policy in policies(result["policy"]):
            for cov in policy.coverages:
                cur.execute(
                    "INSERT INTO policy_terms (review_id, line, term, source_ref) VALUES (%s, %s, %s, %s)",
                    (review_id, cov.line, json.dumps(cov.model_dump()), f"{policy.policy_number} · {cov.form or cov.line}"),
                )

        req_ids: list[str] = []
        for index, req in enumerate(result["requirements"]):
            cur.execute(
                """INSERT INTO requirements (review_id, line, kind, value, source_text, source_anchor, confidence, finding_index)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (review_id, req.line, req.kind, json.dumps(req.value), req.source_text, req.source_anchor, req.confidence, index),
            )
            req_ids.append(cur.fetchone()[0])

        for f in result["findings"]:
            req = result["requirements"][f.requirement_index]
            cur.execute(
                """INSERT INTO findings (review_id, requirement_id, status, reason, contract_citation, policy_citation, rule, actual_label)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (review_id, req_ids[f.requirement_index], f.status, f.reason,
                 f"{req.source_anchor}: {req.source_text}", f.policy_citation, f.rule, f.actual_label),
            )

        cur.execute(
            """UPDATE reviews SET status = %s, summary = %s, prompt_version = %s, schema_version = %s,
                      extractor = %s, report = %s, live_eval = %s, error = NULL, pending_review = NULL, updated_at = now() WHERE id = %s""",
            (result["status"], json.dumps(result["summary"]), result["prompt_version"], SCHEMA_VERSION,
             result["extractor"], json.dumps(result.get("report"), default=str) if result.get("report") else None,
             json.dumps(result.get("live_eval"), default=str) if result.get("live_eval") else None, review_id),
        )
        cur.execute("UPDATE jobs SET status = 'done', locked_at = NULL, last_error = NULL WHERE id = %s", (job["id"],))
        cur.execute("DELETE FROM agent_progress WHERE review_id = %s", (review_id,))


def pause(conn: psycopg.Connection, job: dict, result: dict) -> None:
    """The run stopped at the human-review step: the checkpoint holds its state; store what was asked."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("""UPDATE reviews SET status = 'awaiting_human', pending_review = %s, extractor = %s,
                              live_eval = %s, error = NULL, updated_at = now() WHERE id = %s""",
                    (json.dumps(result["interrupt"], default=str), result.get("extractor"),
                     json.dumps(result.get("live_eval"), default=str) if result.get("live_eval") else None, job["review_id"]))
        cur.execute("UPDATE jobs SET status = 'done', locked_at = NULL, last_error = NULL WHERE id = %s", (job["id"],))


def fail(conn: psycopg.Connection, job: dict, error: str) -> str:
    """Retry with backoff, or mark dead after max_attempts. Returns the new job status."""
    dead = job["attempts"] >= job["max_attempts"]
    with conn.transaction(), conn.cursor() as cur:
        if dead:
            cur.execute("UPDATE jobs SET status = 'dead', locked_at = NULL, last_error = %s WHERE id = %s",
                        (error, job["id"]))
            cur.execute("UPDATE reviews SET status = 'failed', error = %s, updated_at = now() WHERE id = %s",
                        (error, job["review_id"]))
        else:
            delay = 10 * 2 ** (job["attempts"] - 1)
            cur.execute(
                """UPDATE jobs SET status = 'queued', locked_at = NULL, last_error = %s,
                          run_after = now() + make_interval(secs => %s) WHERE id = %s""",
                (error, delay, job["id"]),
            )
            cur.execute("UPDATE reviews SET status = 'queued', updated_at = now() WHERE id = %s", (job["review_id"],))
    return "dead" if dead else "queued"


def reap_stale(conn: psycopg.Connection) -> int:
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            f"""UPDATE jobs SET status = 'queued', locked_at = NULL,
                       last_error = coalesce(last_error, 'worker lost lock; requeued')
                WHERE status = 'running' AND locked_at < now() - interval '{STALE_AFTER}'"""
        )
        return cur.rowcount


def record_event(conn: psycopg.Connection, review_id, stage: str, status: str = "ok",
                 detail: dict | None = None, duration_ms: float | None = None, worker: str | None = None) -> None:
    """Written outside the job transaction so progress is visible while the review runs."""
    conn.execute(
        "INSERT INTO review_events (review_id, stage, status, detail, duration_ms, worker) VALUES (%s,%s,%s,%s,%s,%s)",
        (review_id, stage, status, json.dumps(detail) if detail is not None else None, duration_ms, worker),
    )


def agui_writer(conn: psycopg.Connection, review_id):
    """Store an AG-UI event and wake the API's SSE streams (payload stays tiny: NOTIFY caps at 8 KB)."""
    def write(event: dict) -> None:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO agui_events (review_id, type, event) VALUES (%s, %s, %s) RETURNING id",
                        (review_id, event.get("type"), json.dumps(event, default=str)))
            eid = cur.fetchone()[0]
            cur.execute("SELECT pg_notify('agui_events', %s)", (json.dumps({"review_id": str(review_id), "id": eid}),))
    return write


# ---------- v0.7.2: cancel, agent progress, model call recordings ----------

def cancel_requested(conn: psycopg.Connection, review_id) -> bool:
    row = conn.execute("SELECT cancel_requested FROM reviews WHERE id = %s", (review_id,)).fetchone()
    return bool(row and row[0])


def mark_cancelled(conn: psycopg.Connection, job: dict) -> None:
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("UPDATE jobs SET status = 'cancelled', locked_at = NULL WHERE id = %s", (job["id"],))
        cur.execute("""UPDATE reviews SET status = 'cancelled', error = 'cancelled by user', pending_review = NULL,
                              updated_at = now() WHERE id = %s""", (job["review_id"],))
        cur.execute("DELETE FROM agent_progress WHERE review_id = %s", (job["review_id"],))


class PgProgress:
    """agent_progress row for one review: saved after every agent tool call, read by a retried attempt."""

    def __init__(self, conn: psycopg.Connection, review_id):
        self.conn, self.review_id = conn, review_id

    def load(self) -> dict | None:
        row = self.conn.execute("SELECT state FROM agent_progress WHERE review_id = %s", (self.review_id,)).fetchone()
        return row[0] if row else None

    def save(self, state: dict) -> None:
        self.conn.execute(
            """INSERT INTO agent_progress (review_id, state, updated_at) VALUES (%s, %s, now())
               ON CONFLICT (review_id) DO UPDATE SET state = EXCLUDED.state, updated_at = now()""",
            (self.review_id, json.dumps(state, default=str)))

    def clear(self) -> None:
        self.conn.execute("DELETE FROM agent_progress WHERE review_id = %s", (self.review_id,))


def model_call_recorder(conn: psycopg.Connection, review_id, attempt: int, role: str = "main"):
    def record(call: dict) -> None:
        conn.execute(
            """INSERT INTO model_calls (review_id, attempt, step, model, planning, ms, request, response, role)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (review_id, attempt, call["step"], call.get("model"), bool(call.get("planning")), call.get("ms"),
             json.dumps(call["request"], default=str), json.dumps(call["response"], default=str), role))
    return record



def auxiliary_recorder(conn: psycopg.Connection, review_id, attempt: int):
    from collections import Counter
    from langchain_core.messages import message_to_dict, messages_to_dict

    steps = Counter()

    def record(stage, name, messages, reply, elapsed_ms):
        steps[stage] += 1
        model_call_recorder(conn, review_id, attempt, role=stage)({
            "step": steps[stage], "model": name, "ms": elapsed_ms,
            "request": {"messages": messages_to_dict(messages)},
            "response": [message_to_dict(reply)] if reply is not None else [],
        })
    return record
