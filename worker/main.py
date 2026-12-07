"""Worker loop: claim a job, run the review pipeline as one AG-UI run, store results; retry on failure.

Every event of the run (pipeline stages and the agent's streamed thinking / tool calls) is written
to agui_events and announced with NOTIFY, so the API can push it to the browser over SSE.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import time
import traceback

import psycopg
from psycopg.rows import dict_row

from reviewer.agui import AguiSink
from reviewer.pipeline import make_serializer, run_review
from reviewer.breaker import PgBreaker
from reviewer.errors import Cancelled
from reviewer import eval as evaluation, gold
from reviewer.queue import (PgProgress, agui_writer, auxiliary_recorder, cancel_requested, claim, complete, fail, mark_cancelled,
                            model_call_recorder, pause, reap_stale)
from reviewer.version import ENGINE_VERSION

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()   # DEBUG also prints full LLM prompts and raw responses
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)-7s %(name)-17s %(message)s")
for noisy in ("httpx", "httpcore", "openai._base_client"):
    logging.getLogger(noisy).setLevel(logging.WARNING if LOG_LEVEL != "DEBUG" else logging.DEBUG)
log = logging.getLogger("worker")

DATABASE_URL = os.environ.get("DATABASE_URL", "postgres://review:review@localhost:5433/review")
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "1"))
WORKER_ID = os.environ.get("WORKER_ID") or f"{socket.gethostname()}:{os.getpid()}"

_running = True


def _stop(*_):
    global _running
    _running = False
    log.info("shutting down after current job")


def _logging_writer(base, rid):
    """Write the AG-UI event, and log the interesting ones to the terminal."""
    short = str(rid)[:8]
    text_buf: dict[str, str] = {}

    def write(ev: dict) -> None:
        base(ev)
        t = ev.get("type")
        if t == "TEXT_MESSAGE_CONTENT":
            text_buf[ev["messageId"]] = text_buf.get(ev["messageId"], "") + ev.get("delta", "")
        elif t == "TEXT_MESSAGE_END" and text_buf.get(ev["messageId"], "").strip():
            log.info("review=%s agent says: %s", short, text_buf.pop(ev["messageId"]).strip()[:300])
        elif t == "TOOL_CALL_START":
            log.info("review=%s tool call → %s", short, ev.get("toolCallName"))
        elif t == "TOOL_CALL_RESULT":
            log.info("review=%s tool result ← %s", short, str(ev.get("content"))[:200].replace("\n", " | "))
        elif t == "STATE_DELTA":
            for op in ev.get("delta", []):
                v = op.get("value") or {}
                if v.get("status") not in (None, "running"):
                    lvl = logging.WARNING if v["status"] in ("warn", "error") else logging.INFO
                    log.log(lvl, "review=%s stage=%-9s %-7s %s %s", short, op["path"].split("/")[-1], v["status"],
                            f"{v['ms']:.0f}ms" if v.get("ms") is not None else "", json.dumps(v.get("detail"), default=str)[:600])
        elif t in ("CUSTOM", "RUN_STARTED", "RUN_FINISHED", "RUN_ERROR"):
            lvl = logging.WARNING if t == "RUN_ERROR" or str(ev.get("name", "")).startswith("harness.") else logging.INFO
            log.log(lvl, "review=%s %s %s", short, t, json.dumps({k: v for k, v in ev.items() if k not in ("type", "timestamp")}, default=str)[:600])
    return write


def make_checkpointer():
    """LangGraph checkpoints in the same Postgres: a crashed run continues from its last finished stage,
    and a run paused for a reviewer resumes from the review step (thread_id = review id)."""
    from langgraph.checkpoint.postgres import PostgresSaver
    cp_conn = psycopg.connect(DATABASE_URL, autocommit=True, prepare_threshold=0, row_factory=dict_row)
    saver = PostgresSaver(cp_conn, serde=make_serializer())
    saver.setup()
    return saver


_BREAKER = None


def _breaker():
    global _BREAKER
    if _BREAKER is None and os.environ.get("BREAKER", "on").lower() != "off":
        _BREAKER = PgBreaker(DATABASE_URL)
    return _BREAKER


def process_one(conn: psycopg.Connection, checkpointer=None) -> bool:
    job = claim(conn)
    if not job:
        return False
    rid = job["review_id"]
    trial = evaluation.load_trial(conn, rid)
    if trial:
        evaluation.start_trial(conn, trial)
    sink = AguiSink(_logging_writer(agui_writer(conn, rid), rid), thread_id=str(rid),
                    run_id=f"{job['id']}:{job['attempts']}")
    sink.run_started(job["attempts"], job["max_attempts"])
    sink.start("claim")
    sink("claim", detail={"attempt": job["attempts"], "max_attempts": job["max_attempts"], "worker": WORKER_ID})
    started = time.perf_counter()
    try:
        resume = (job.get("payload") or {}).get("answers") if job.get("kind") == "resume" else None
        if resume is not None:
            sink.custom("review.resumed", {"answers": len(resume)})
        hooks = {"should_cancel": lambda: cancel_requested(conn, rid),
                 "progress": PgProgress(conn, rid), "breaker": _breaker()}
        if trial or os.environ.get("RECORD_MODEL_CALLS", "on") != "off":
            hooks.update(recorder=model_call_recorder(conn, rid, job["attempts"]),
                         evaluator_recorder=model_call_recorder(conn, rid, job["attempts"], role="evaluator"),
                         auxiliary_recorder=auxiliary_recorder(conn, rid, job["attempts"]))
        args = (job["contract_text"], job["policy"])
        options = dict(emit=sink, checkpointer=checkpointer, thread_id=str(rid), resume=resume, hooks=hooks)
        result = evaluation.run_trial(run_review, trial, args, options) if trial else run_review(*args, **options)
        with conn.transaction():
            if trial:
                sink.custom("eval.runtime", {"seconds": time.perf_counter() - started})
            if result.get("interrupt"):
                pause(conn, job, result)
                sink.custom("review.awaiting_human", result["interrupt"])
                sink.run_finished({"status": "awaiting_human", "items": len(result["interrupt"]["items"]),
                                   "extractor": result.get("extractor"), "engine_version": ENGINE_VERSION})
                if trial and trial["config"]["simulate_reviewer"]:
                    evaluation.enqueue_resume(conn, rid, evaluation.simulated_answers(trial, result))
                elif trial:
                    evaluation.finish_trial(conn, trial, rid, result)
                log.info("review %s paused for a reviewer: %d items", rid, len(result["interrupt"]["items"]))
                return True
            sink.start("persist")
            complete(conn, job, result)
            if gold.capture(conn, job, result):
                sink.custom("gold.candidate", {"status": "unreviewed"})
            sink("persist", detail={"findings": len(result["findings"]), "status": result["status"]})
            sink.run_finished({"status": result["status"], "summary": result["summary"], "extractor": result["extractor"],
                               "engine_version": ENGINE_VERSION})
            if trial:
                evaluation.finish_trial(conn, trial, rid, result)
        log.info("review %s -> %s %s via %s (%.0f ms)", rid, result["status"], result["summary"],
                 result["extractor"], (time.perf_counter() - started) * 1000)
    except Cancelled as exc:
        with conn.transaction():
            mark_cancelled(conn, job)
            sink.run_error(str(exc), code="cancelled")
            if trial:
                evaluation.finish_trial(conn, trial, rid, error="Review cancelled")
        log.info("review %s cancelled: %s", rid, exc)
    except Exception as exc:  # noqa: BLE001 — any failure is retried, then dead-lettered
        msg = f"{type(exc).__name__}: {exc}"
        with conn.transaction():
            new_status = fail(conn, job, msg)
            sink.run_error(msg[:500], code="dead" if new_status == "dead" else "retrying")
            if trial and new_status == "dead":
                evaluation.finish_trial(conn, trial, rid, error=msg[:500])
        log.error("review %s failed (attempt %s): %s -> %s\n%s", rid, job["attempts"], msg,
                  new_status, traceback.format_exc())
    return True


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        checkpointer = make_checkpointer()
        log.info("worker %s started · engine v%s · human review %s", WORKER_ID, ENGINE_VERSION,
                 os.environ.get("HUMAN_REVIEW", "on"))
        last_reap = 0.0
        while _running:
            if time.monotonic() - last_reap > 60:
                if n := reap_stale(conn):
                    log.warning("requeued %d stale jobs", n)
                last_reap = time.monotonic()
            evaluation.process_background(conn)
            gold.sync_one(conn)
            if not process_one(conn, checkpointer):
                time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
