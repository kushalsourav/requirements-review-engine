"""Hooks for evaluation trials executed by the ordinary review queue."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .agent.models import ScriptedChatModel
from .agent.scripts import _say
from .compare import compare
from .eval_metrics import aggregate, field_pairs, match, score
from .evaluate import observe_call, total_if_known
from .replay import _env

log = logging.getLogger(__name__)
PROVIDERS = {"openrouter", "gemini", "openai", "anthropic"}


def load_trial(conn, review_id):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("""
            SELECT t.id, t.run_id, t.gold, r.config
              FROM eval_results t JOIN eval_runs r ON r.id = t.run_id WHERE t.review_id = %s
        """, (review_id,)).fetchone()


def start_trial(conn, trial):
    conn.execute("""
        UPDATE eval_runs SET status = 'running', started_at = now()
         WHERE id = %s AND status = 'queued'
    """, (trial["run_id"],))


def _provider(model):
    provider, _, name = model.partition(":")
    if provider in PROVIDERS:
        return provider, name
    return "openrouter", model


def _flags(cfg):
    names = {"plan": "AGENT_PLAN", "self_review": "AGENT_SELF_REVIEW", "audit": "AUDIT", "verify": "VERIFY"}
    return {env: "on" if cfg[k] else "off" for k, env in names.items()}


def _scripted(trial):
    cfg, gold = trial["config"], trial["gold"]
    scripts = json.loads((Path(__file__).parent / "agent" / "eval_scripts.json").read_text())
    items = scripts[gold["contract"]]
    plan = [_say("Review the listed insurance clauses and their evidence.")] if cfg["plan"] else []
    finish = _say("All recorded obligations are grounded.", ("finish", {"notes": "Scripted evaluation fixture"}))
    return ScriptedChatModel(script=[
        *plan, _say("Record the fixture obligations.", ("record_requirements", {"items": items})),
        finish, _say("Finished the self-review.", ("finish", {"notes": "Scripted evaluation fixture"})),
    ]), "scripted-evaluation"


def _scripted_check(stage):
    value = {"missing": []} if stage == "audit" else {"concerns": []}
    return ScriptedChatModel(script=[_say(json.dumps(value))]), f"scripted-{stage}"


def run_trial(run_review, trial, args, options):
    cfg = trial["config"]
    is_scripted = cfg["model"] == "scripted"
    provider, model = ("scripted", "") if is_scripted else _provider(cfg["model"])
    env = {**_flags(cfg), "EXTRACTOR": cfg["extractor"], "LLM_PROVIDER": provider, "LLM_MODEL": model,
           "LLM_FALLBACKS": ",".join(cfg["fallbacks"]), "REPORT": "off"}
    if cfg["extractor"] == "rules":
        env.update(LLM_PROVIDER="", AUDIT="off", VERIFY="off")
    elif is_scripted:
        options.update(agent_model_factory=lambda: _scripted(trial), fallback_factory=lambda: [])
        options["hooks"].update(audit_model_factory=lambda: _scripted_check("audit"),
                                verify_model_factory=lambda: _scripted_check("verify"), breaker=None)
    if cfg["extractor"] == "agent":
        def observe(stage, name, message):
            data = []
            observe_call(data, stage, name, message)
            options["emit"].custom("eval.model_call", data[0])

        options["hooks"]["observe_model_call"] = observe
    # A worker can stop after the graph committed its final checkpoint but before
    # the job transaction persisted findings. Reuse that checkpoint on retry.
    if options["resume"] is None:
        checkpoint = options["checkpointer"].get_tuple({"configurable": {"thread_id": options["thread_id"]}})
        if checkpoint:
            state = checkpoint.checkpoint["channel_values"]
            if "report" in state:
                return state
    with _env(env):
        return run_review(*args, human_review=True, **options)


def _predictions(requirements, findings):
    return [
        {"index": f.requirement_index, "line": r.line, "kind": r.kind, "value": r.value,
         "anchor": r.source_anchor, "quote": r.source_text, "origin": r.origin,
         "status": f.status, "rule": f.rule, "reason": f.reason}
        for f in findings for r in [requirements[f.requirement_index]]
    ]


def simulated_answers(trial, result):
    predicted = _predictions(result["requirements"], result["findings"])
    gold = trial["gold"]["expected"]
    pairs = field_pairs(gold, predicted, match(gold, predicted))
    labels = {predicted[pi]["index"]: gold[gi] for gi, pi in pairs.items()}
    answers = []
    for item in result["interrupt"]["items"]:
        label = labels.get(item["index"], {})
        answer = label.get("reviewer_answer") or label.get("status") or "not_a_requirement"
        answers.append({"index": item["index"], "decision": answer, "note": label.get("note") or "Gold simulation"})
    return answers


def enqueue_resume(conn, review_id, answers):
    conn.execute("INSERT INTO jobs (review_id, kind, payload) VALUES (%s, 'resume', %s)",
                 (review_id, Jsonb({"answers": answers, "reviewer": "evaluation-gold"})))
    conn.execute("UPDATE reviews SET status = 'queued', updated_at = now() WHERE id = %s", (review_id,))


def _operations(conn, trial, review_id, result):
    state = result.get("extract_stats") or {}
    has_usage = any(u.get("input") or u.get("output") for u in (state.get("usage") or {}).values())
    if state.get("steps"):
        found = state.get("tokens") if has_usage else None
        usage = state.get("cost_usd")
    else:
        found = usage = 0
    records = conn.execute("""
        SELECT event->>'name', event->'value' FROM agui_events
        WHERE review_id = %s AND type = 'CUSTOM'
          AND event->>'name' IN ('eval.model_call','eval.runtime','harness.repetition')
    """, (review_id,)).fetchall()
    aux = [value for name, value in records if name == "eval.model_call"]
    seconds = sum(value["seconds"] for name, value in records if name == "eval.runtime")
    agent_calls = conn.execute("SELECT count(*) FROM model_calls WHERE review_id = %s", (review_id,)).fetchone()[0]
    return {
        "calls": agent_calls + len(aux),
        "tokens": total_if_known([found] + [call["tokens"] for call in aux]),
        "seconds": round(seconds, 3),
        "cost_usd": total_if_known([usage] + [call["cost_usd"] for call in aux]),
        "fallbacks": int(trial["config"]["extractor"] == "agent" and (
            not result.get("extractor", "").startswith("agent ·"))),
        "repetition_stops": sum(name == "harness.repetition" for name, _ in records),
        "rejections": state.get("rejected", 0),
        "audit_additions": (result.get("audit") or {}).get("added", 0),
        "verify_concerns": len(result.get("concerns", [])),
    }


def finish_trial(conn, trial, review_id, result=None, error=None):
    """Store scoring and recalculate progress under the parent lock, in the caller's transaction."""
    run_id = trial["run_id"]
    with conn.cursor(row_factory=dict_row) as cur:
        run = cur.execute("SELECT config FROM eval_runs WHERE id = %s FOR UPDATE", (run_id,)).fetchone()
        metrics, diff = None, None
        if result is not None:
            requirements, findings = result["requirements"], result["findings"]
            predicted = _predictions(requirements, findings)
            automated = compare(requirements, result["policy"], flags=result.get("flags") or [])
            auto_by_index = {f.requirement_index: f for f in automated}
            for item in predicted:
                auto = auto_by_index[item["index"]]
                item["automated_status"] = auto.status
                item["automated_rule"] = auto.rule
            metrics, diff = score(trial["gold"]["expected"], predicted, _operations(conn, trial, review_id, result))
        cur.execute("""
            UPDATE eval_results SET metrics = %s, diff = %s, error = %s
            WHERE id = %s AND metrics IS NULL AND error IS NULL
        """, (Jsonb(metrics) if metrics is not None else None, Jsonb(diff) if diff is not None else None, error, trial["id"]))
        rows = cur.execute("SELECT case_id, gold, metrics, diff, error FROM eval_results WHERE run_id = %s", (run_id,)).fetchall()
        totals = aggregate(rows, run["config"]["repeats"])
        done = totals["completed"] == totals["trial_count"]
        status = ("failed" if totals["failed"] == totals["trial_count"] else "completed") if done else "running"
        cur.execute("""
            UPDATE eval_runs SET totals = %s, status = %s, finished_at = CASE WHEN %s THEN now() END
            WHERE id = %s
        """, (Jsonb(totals), status, done, run_id))


def process_background(conn):
    """Settle cancellations and service one optional replay-fixture export."""
    from .replay import _load_from_db, save_fixture

    with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
        cancelled = cur.execute("""
            SELECT t.id, t.run_id, t.review_id FROM eval_results t JOIN reviews r ON r.id = t.review_id
             WHERE t.metrics IS NULL AND t.error IS NULL AND r.status = 'cancelled'
             FOR UPDATE OF r SKIP LOCKED LIMIT 1
        """).fetchone()
        if cancelled:
            finish_trial(conn, cancelled, cancelled["review_id"], error="Review cancelled")
        requested = cur.execute("""
            SELECT t.id, t.review_id, t.run_id FROM eval_results t
             WHERE regression_requested AND regression_path IS NULL AND regression_error IS NULL
             FOR UPDATE SKIP LOCKED LIMIT 1
        """).fetchone()
        if requested:
            path = f"eval-{requested['review_id']}.json"
            try:
                fixture = _load_from_db(str(requested["review_id"]))
                directory = Path(os.environ.get("REPLAY_FIXTURES_DIR", "tests/fixtures/replays"))
                save_fixture(fixture, directory / path)
                cur.execute("UPDATE eval_results SET regression_path = %s WHERE id = %s", (path, requested["id"]))
            except (Exception, SystemExit) as exc:
                log.warning("could not export eval fixture: %s", exc)
                cur.execute("UPDATE eval_results SET regression_error = %s WHERE id = %s",
                            (str(exc)[:280], requested["id"]))
            cur.execute("UPDATE eval_runs SET totals = totals WHERE id = %s", (requested["run_id"],))
