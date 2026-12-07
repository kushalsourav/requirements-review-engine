"""Replay a recorded review: the model's recorded answers are played back in order, everything else
(tools, grounding, harness, decision rules) runs for real. Same answers in → same findings out, so
a failed or surprising run becomes a test case.

    python -m reviewer.replay <review_id>                       # re-run and compare with stored findings
    python -m reviewer.replay <review_id> --save tests/fixtures/replays/my_case.json
    python -m reviewer.replay --fixture tests/fixtures/replays/my_case.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_core.messages import AIMessage, messages_from_dict


def _expected(result: dict) -> list[dict]:
    return [{"line": r.line, "kind": r.kind, "value": r.value, "status": f.status, "rule": f.rule}
            for r, f in zip(result["requirements"], result["findings"])]


def fixture_from_calls(contract_text: str, policy: dict, calls: list[dict], expected: list[dict],
                       note: str = "", *, audit: dict | None = None, verify: dict | None = None,
                       answers: list | None = None) -> dict:
    responses = [m for c in sorted(calls, key=lambda c: c["step"]) for m in c["response"]]
    later = json.dumps([c["request"] for c in calls], default=str)
    return {"note": note, "contract_text": contract_text, "policy": policy, "responses": responses,
            "env": {"AGENT_PLAN": "on" if any(c.get("planning") for c in calls) else "off",
                    "AGENT_SELF_REVIEW": "on" if "SELF-REVIEW" in later else "off"},
            "expected": expected, "audit": audit, "verify": verify, "answers": answers or []}


@contextmanager
def _env(values: dict):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def replay(fixture: dict) -> tuple[dict, list[str]]:
    """Returns (result, differences from the fixture's expected findings)."""
    from langgraph.checkpoint.memory import InMemorySaver

    from .agent.models import ScriptedChatModel
    from .pipeline import make_serializer, run_review

    script = [m for m in messages_from_dict(fixture["responses"]) if isinstance(m, AIMessage)]
    hooks = {}

    def check_factory(stage, response):
        return lambda: (ScriptedChatModel(script=[AIMessage(content=json.dumps(response))]), f"replay-{stage}")

    for stage in ("audit", "verify", "report", "judge"):
        captured = fixture.get("auxiliary", {}).get(stage) or []
        if captured:
            hooks[f"{stage}_model_factory"] = lambda stage=stage, captured=captured: (
                ScriptedChatModel(script=messages_from_dict(captured)), f"replay-{stage}")
        elif fixture.get(stage) is not None:
            hooks[f"{stage}_model_factory"] = check_factory(stage, fixture[stage])
    live = fixture.get("live_evaluation", False)
    hooks["legacy_review"] = not live
    hooks["evaluator_enabled"] = bool(fixture.get("evaluator_responses"))
    if hooks["evaluator_enabled"]:
        evaluator_script = messages_from_dict(fixture["evaluator_responses"])
        hooks["evaluator_factory"] = lambda: (ScriptedChatModel(script=evaluator_script), "replay-evaluator")
    answers = fixture.get("answers") or []
    options = {
        "human_review": bool(answers), "hooks": hooks,
        "fallback_factory": lambda: [],
    }
    extractor = fixture.get("extractor", "agent")
    if extractor == "agent":
        options["agent_model_factory"] = lambda: (ScriptedChatModel(script=script), "replay")
    if answers or fixture.get("paused"):
        options.update(checkpointer=InMemorySaver(serde=make_serializer()), thread_id="replay", human_review=True)
    args = (fixture["contract_text"], fixture["policy"])
    env = {**fixture.get("env", {}), "OPENROUTER_PRICING": "off", "EXTRACTOR": extractor,
           "LLM_PROVIDER": "", "REPORT": "on" if "report_model_factory" in hooks else "off",
           "AUDIT": "on" if "audit_model_factory" in hooks else "off",
           "VERIFY": "on" if "verify_model_factory" in hooks else "off"}
    diffs = []
    with _env(env):
        result = run_review(*args, **options)
        for round_answers in answers:
            pending = {item["index"] for item in (result.get("interrupt") or {}).get("items", [])}
            if not pending or any(answer["index"] not in pending for answer in round_answers):
                diffs.append("review pause differs from the recording")
                break
            result = run_review(*args, **options, resume=round_answers)
        if bool(result.get("interrupt")) != bool(fixture.get("paused")):
            diffs.append("replayed review wait state differs from the recording")
    key = lambda d: json.dumps(d, sort_keys=True, default=str)
    got, want = Counter(map(key, _expected(result))), Counter(map(key, fixture["expected"]))
    diffs.extend(f"only in replay:   {g}" for g in sorted((got - want).elements()))
    diffs.extend(f"only in recorded: {w}" for w in sorted((want - got).elements()))
    return result, diffs


def _audit_fixture(state: dict) -> dict | None:
    if not state.get("audit", {}).get("ok"):
        return None
    items = []
    for req in state.get("requirements", []):
        if req.origin != "audit":
            continue
        item = {**req.value, "line": req.line, "kind": req.kind,
                "quote": req.source_text, "anchor": req.source_anchor}
        if item.get("min_size"):
            item["min_rating"] += " " + item["min_size"]
        items.append(item)
    return {"missing": items}


def _load_from_db(review_id: str) -> dict:
    import psycopg
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver

    from .pipeline import make_serializer
    dsn = os.environ.get("DATABASE_URL", "postgres://review:review@localhost:5433/review")
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        rev = conn.execute("SELECT contract_text, policy, status, extractor, live_eval FROM reviews WHERE id = %s", (review_id,)).fetchone()
        if not rev:
            sys.exit(f"review {review_id} not found")
        paused = rev["status"] == "awaiting_human"
        if not paused and rev["status"] not in ("completed", "needs_human"):
            sys.exit("only finished or paused reviews can be saved")
        extractor = "rules" if rev["extractor"] == "rules" else "agent"
        all_calls = conn.execute("""SELECT role, attempt, step, model, planning, request, response FROM model_calls
                                    WHERE review_id = %s AND jsonb_array_length(response) > 0 ORDER BY id""",
                                 (review_id,)).fetchall()
        main = [c for c in all_calls if c["role"] == "main"]
        attempt = max((c["attempt"] for c in main), default=None)
        if attempt is None and extractor != "rules":
            sys.exit("no recorded model calls for this review (RECORD_MODEL_CALLS was off, or it used the rules extractor)")
        calls = [c for c in main if c["attempt"] == attempt]
        aux = {role: [m for c in all_calls if c["role"] == role for m in c["response"]]
               for role in ("audit", "verify", "report", "judge")}
        evaluator = [c for c in all_calls if c["role"] == "evaluator"]
        evaluator_attempt = max((c["attempt"] for c in evaluator), default=None)
        tape = [m for c in evaluator if c["attempt"] == evaluator_attempt for m in c["response"]]
        live = rev.get("live_eval") or {}
        if live.get("status") == "available" and not tape:
            sys.exit("no evaluator calls were recorded for this review")
        rows = conn.execute("""SELECT r.line, r.kind, r.value, f.status, f.rule FROM requirements r
                               JOIN findings f ON f.requirement_id = r.id WHERE r.review_id = %s""",
                            (review_id,)).fetchall()
        answers = [row["answers"] for row in conn.execute(
            """SELECT payload->'answers' AS answers FROM jobs WHERE review_id = %s
                AND kind = 'resume' AND status = 'done' ORDER BY run_after, id""", (review_id,)
        ).fetchall() if row["answers"] is not None]
        has_checkpoints = conn.execute("SELECT to_regclass('checkpoints') AS present").fetchone()["present"]
        state = {}
        if has_checkpoints:
            saver = PostgresSaver(conn, serde=make_serializer())
            checkpoint = saver.get_tuple({"configurable": {"thread_id": review_id}})
            if checkpoint:
                state = checkpoint.checkpoint["channel_values"]
    if paused and not state.get("findings"):
        sys.exit("paused review has no checkpoint findings")
    expected = [{"line": r["line"], "kind": r["kind"], "value": r["value"], "status": r["status"], "rule": r["rule"]}
                for r in rows]
    if paused:
        expected = _expected(state)
    fixture = fixture_from_calls(rev["contract_text"], rev["policy"], calls, expected,
                              note=f"review {review_id}, attempt {attempt}, status {rev['status']}",
                              audit=_audit_fixture(state),
                              verify={"concerns": state["concerns"]} if state.get("verified") else None,
                              answers=answers)
    return {**fixture, "extractor": extractor, "paused": paused, "live_evaluation": bool(live),
            "evaluator_responses": tape if live.get("status") == "available" else [], "auxiliary": aux}


def save_fixture(fixture: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        draft = Path(out.name)
    try:
        draft.write_text(json.dumps(fixture, indent=1, default=str) + "\n", encoding="utf-8")
        if path.exists():
            draft.chmod(path.stat().st_mode & 0o777)
        else:
            draft.chmod(0o644)
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            owner = path.stat() if path.exists() else path.parent.stat()
            os.chown(draft, owner.st_uid, owner.st_gid)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("review_id", nargs="?")
    ap.add_argument("--fixture")
    ap.add_argument("--save")
    a = ap.parse_args()
    if not (a.review_id or a.fixture):
        ap.error("give a review id or --fixture")
    fixture = json.loads(Path(a.fixture).read_text(encoding="utf-8")) if a.fixture else _load_from_db(a.review_id)
    result, diffs = replay(fixture)
    print(f"replayed {len(fixture['responses'])} model answers → {result['summary']}")
    print("same findings as recorded" if not diffs else "DIFFERENT:\n  " + "\n  ".join(diffs))
    if a.save:
        path = Path(a.save)
        save_fixture(fixture, path)
        print(f"saved {a.save}")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
