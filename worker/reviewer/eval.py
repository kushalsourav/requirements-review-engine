"""Queue and score evaluations through the ordinary review jobs."""
from __future__ import annotations

import argparse
import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .agent.models import ScriptedChatModel
from .agent.scripts import _say
from .compare import compare
from .crosscheck import shadow_index
from .eval_metrics import aggregate, field_pairs, match, score, score_evaluator
from .cost import observe_call, total_if_known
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
    if cfg.get("evaluator_model"):
        options["hooks"]["evaluator_model"] = cfg["evaluator_model"]
    if cfg.get("evaluator_enabled") is False or is_scripted and cfg["extractor"] == "agent":
        options["hooks"]["evaluator_enabled"] = False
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
            if (state.get("live_eval") or {}).get("report_faithfulness"):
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
    calls = conn.execute("SELECT count(*) FROM model_calls WHERE review_id = %s", (review_id,)).fetchone()[0]
    evaluator = (result.get("evaluator") or {}).get("stats") or {}
    eval_tokens = evaluator.get("tokens") if evaluator.get("steps") else 0
    eval_cost = evaluator.get("cost_usd") if evaluator.get("steps") else 0
    return {
        "calls": calls,
        "tokens": total_if_known([found, eval_tokens] + [call["tokens"] for call in aux]),
        "seconds": round(seconds, 3),
        "cost_usd": total_if_known([usage, eval_cost] + [call["cost_usd"] for call in aux]),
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
            automated = compare(requirements, result["policy"], flags=result.get("flags") or [],
                                shadow=shadow_index(result.get("live_eval")))
            auto_by_index = {f.requirement_index: f for f in automated}
            for item in predicted:
                auto = auto_by_index[item["index"]]
                item["automated_status"] = auto.status
                item["automated_rule"] = auto.rule
            metrics, diff = score(trial["gold"]["expected"], predicted, _operations(conn, trial, review_id, result))
            metrics["evaluator"] = score_evaluator(trial["gold"]["expected"], result.get("live_eval") or {})
            diff["live_eval"] = result.get("live_eval")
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


def request(path: str, payload: dict | None = None):
    url = os.environ.get("EVAL_API_URL", "http://localhost:3000").rstrip("/") + path
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    data = json.dumps(payload).encode() if payload is not None else None
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=45)


def get(path):
    with request(path) as result:
        return json.load(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cases", default="all", help="all, baseline (six sample pairs), or comma-separated case IDs")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--extractor", choices=("agent", "rules"), default="agent")
    parser.add_argument("--model", default="scripted", help="scripted or provider:model (openrouter IDs may be unprefixed)")
    parser.add_argument("--evaluator-model", help="Independent evaluator provider:model")
    parser.add_argument("--no-evaluator", dest="evaluator_enabled", action="store_false", default=None)
    parser.add_argument("--fallbacks", default="", help="Comma-separated provider:model entries")
    parser.add_argument("--simulate-reviewer", action="store_true")
    for flag in ("plan", "self-review", "audit", "verify"):
        parser.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enqueue", action="store_true", help="Return after creating the run")
    args = parser.parse_args()
    try:
        if args.cases == "baseline":
            cases = [case["id"] for case in get("/evals/cases") if case.get("baseline")]
        else:
            cases = args.cases if args.cases == "all" else [s.strip() for s in args.cases.split(",")]
        payload = {k: v for k, v in vars(args).items() if k not in ("enqueue", "fallbacks", "cases") and v is not None}
        payload.update(fallbacks=[s.strip() for s in args.fallbacks.split(",") if s.strip()], cases=cases)
        with request("/evals", payload) as response:
            run = json.load(response)
        path = "/evals/" + run["id"]
        plumbing = args.extractor == "agent" and args.model == "scripted"
        label = f"{run['label']} · {run['id']}"
        print(f"{label} · PLUMBING CHECK (not a model)" if plumbing else label, flush=True)
        if args.enqueue:
            return
        last = None
        while True:
            with request("/evals/stream") as stream:
                for line in stream:
                    if not line.startswith(b"data:"):
                        continue
                    state = get(path)
                    totals = state["totals"]
                    progress = (state["status"], totals.get("completed", 0), totals.get("trial_count", 0))
                    if last != progress:
                        print(f"{progress[0]} · {progress[1]}/{progress[2]} trials", flush=True)
                        last = progress
                    if state["status"] in ("completed", "failed"):
                        keys = ("completed", "failed") if plumbing else (
                            "verdict_accuracy", "dangerous_passes", "false_failures",
                            "recall", "precision", "f1", "evaluator", "failed",
                        )
                        print(json.dumps({key: totals.get(key) for key in keys}), flush=True)
                        raise SystemExit(1 if totals.get("failed", 0) else 0)
    except urllib.error.HTTPError as exc:
        parser.exit(1, f"Evaluation API returned {exc.code}: {exc.read().decode()}\n")
    except urllib.error.URLError as exc:
        parser.exit(1, f"Evaluation API unavailable: {exc.reason}\n")


if __name__ == "__main__":
    main()
