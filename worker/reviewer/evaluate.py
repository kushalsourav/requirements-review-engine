"""Run synthetic gold cases through the review pipeline and store one row per trial."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from .cost import price_per_token
from .pipeline import make_serializer, run_review
from .replay import _env
from .schemas import Policy, Requirement
from .version import ENGINE_VERSION

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "evals" / "gold.json"
SAMPLES = ROOT / "samples"
FEATURES = ("plan", "self_review", "audit", "verify", "report")
RULES = {"extractor": "rules", **dict.fromkeys(FEATURES, False)}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def load_cases(gold_path: Path, samples_dir: Path):
    gold = read_json(gold_path)
    # Keep historical batches identifiable if the dataset or its sample inputs change.
    cases = {}
    for case in gold["cases"]:
        contract = gold["contracts"][case["contract"]]
        text = ((samples_dir / contract["sample"]).read_text(encoding="utf-8")
                if "sample" in contract else contract["text"])
        items = contract["requirements"]
        ids = {item["id"] for item in items}
        if len(ids) != len(items) or ids != case["expected"].keys():
            raise ValueError(f"{case['id']}: labels must cover each unique requirement")
        for item in items:
            if not item["quote"] or normalized(item["quote"]) not in normalized(text):
                raise ValueError(f"{case['id']}: missing gold quote for {item['id']}")
            Requirement.model_validate({**item, "source_text": item["quote"], "source_anchor": "", "confidence": 1})
        if set(case["expected"].values()) - {"met", "not_met", "needs_human"}:
            raise ValueError(f"{case['id']}: invalid verdict label")
        if case["id"] in cases:
            raise ValueError(f"duplicate case: {case['id']}")
        policy = read_json(samples_dir / case["policy"])
        Policy.model_validate(policy)
        cases[case["id"]] = {**case, "items": items, "text": text, "policy": policy}
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()[:12]
    return f"{gold['version']}:{digest}", cases


def load_profiles(path: Path | None) -> dict:
    profiles = {"rules": RULES}
    if path:
        for name, options in read_json(path).items():
            if name == "rules":
                raise ValueError("'rules' is reserved for the offline baseline")
            if not isinstance(options, dict) or options.keys() - {"provider", "model", *FEATURES}:
                raise ValueError(f"invalid profile settings for {name}")
            if options.get("provider") not in {"openrouter", "gemini", "openai", "anthropic"}:
                raise ValueError(f"unsupported provider in {name}")
            if not isinstance(options.get("model"), str) or not options["model"].strip():
                raise ValueError(f"a model ID is required in {name}")
            if any(flag in options and type(options[flag]) is not bool for flag in FEATURES):
                raise ValueError(f"feature switches must be booleans in {name}")
            profiles[name] = {"extractor": "agent", **dict.fromkeys(FEATURES, True),
                              "report": False, **options}
    return profiles


def environment(profile: dict) -> dict:
    flag = lambda key: "on" if profile[key] else "off"
    return {
        "EXTRACTOR": profile["extractor"], "LLM_PROVIDER": profile.get("provider", ""),
        "LLM_MODEL": profile.get("model", ""), "LLM_FALLBACKS": "",
        "AGENT_PLAN": flag("plan"), "AGENT_SELF_REVIEW": flag("self_review"),
        "AUDIT": flag("audit"), "VERIFY": flag("verify"), "REPORT": flag("report"),
    }


def match_requirements(items: list[dict], requirements: list[Requirement]) -> dict[int, int]:
    """Match quoted obligations one-to-one. Field agreement breaks ties between overlapping quotes."""
    edges = []
    for i, actual in enumerate(requirements):
        quote = normalized(actual.source_text)
        if not quote:
            continue
        for j, gold in enumerate(items):
            evidence = normalized(gold["quote"])
            if gold["kind"] != actual.kind:
                continue
            if evidence not in quote and (len(quote.split()) < 3 or quote not in evidence):
                continue
            fields = gold["value"]
            score = (quote == evidence, gold["line"] == actual.line,
                     sum(actual.value.get(k) == v for k, v in fields.items()),
                     -abs(len(quote) - len(evidence)))
            edges.append((score, i, j))
    candidates = defaultdict(list)
    matched = {}
    used = set()
    for _, i, j in sorted(edges, reverse=True):
        candidates[i].append(j)
        if i not in used and j not in matched:
            matched[j] = i
            used.add(i)

    def augment(i, seen):
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or augment(matched[j], seen):
                matched[j] = i
                return True
        return False

    for i in candidates.keys() - used:
        augment(i, set())
    return {i: j for j, i in matched.items()}


def score(case: dict, requirements, before, after, matching) -> tuple[dict, dict]:
    items, labels = case["items"], case["expected"]
    counts = Counter(gold=len(items), extracted=len(requirements), matched=len(matching))
    counts["human_expected"] = sum(v == "needs_human" for v in labels.values())
    counts["human_routed"] = sum(v.status == "needs_human" for v in before.values())
    observed = []
    outcomes = {item["id"]: None for item in items}
    for i, req in enumerate(requirements):
        gold = items[matching[i]] if i in matching else None
        actual, final = before[i].status, after[i].status
        differences = {}
        if gold:
            outcomes[gold["id"]] = actual
            expected = labels[gold["id"]]
            counts["verdict_correct"] += actual == expected
            counts["final_correct"] += final == expected
            counts["human_correct"] += actual == expected == "needs_human"
            fields = {"line": gold["line"], **gold["value"]}
            values = {"line": req.line, **req.value}
            fields.update({k: None for k in req.value if k not in fields and k != "description"})
            for field, value in fields.items():
                counts[f"{field}_checked"] += 1
                counts[f"{field}_correct"] += values.get(field) == value
                if values.get(field) != value:
                    differences[field] = {"expected": value, "actual": values.get(field)}
        observed.append({"gold_id": gold["id"] if gold else None, "line": req.line,
                         "kind": req.kind, "value": req.value, "quote": req.source_text,
                         "anchor": req.source_anchor, "origin": req.origin, "status": actual,
                         "rule": before[i].rule, "final_status": final, "field_errors": differences})
    unexpected = sorted(
        json.dumps([row["line"], row["kind"], row["value"], normalized(row["quote"]), row["status"]], sort_keys=True)
        for row in observed if row["gold_id"] is None
    )
    # Include field differences to catch consistently wrong values and trial-to-trial extraction drift.
    signature = {"gold": outcomes, "unexpected": unexpected,
                 "fields": {row["gold_id"]: row["field_errors"] for row in observed if row["field_errors"]}}
    counts["false_alarms"] = counts["human_routed"] - counts["human_correct"]
    details = {"expected": labels, "observed": observed,
               "missing": [key for key, value in outcomes.items() if value is None],
               "signature": hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()}
    return dict(counts), details


def observe_call(calls: list[dict], stage: str, model: str, message) -> None:
    usage = getattr(message, "usage_metadata", None) or {}
    meta = getattr(message, "response_metadata", None) or {}
    cost = meta.get("cost")
    if cost is None:
        cost = (meta.get("token_usage") or meta.get("usage") or {}).get("cost")
    tokens = usage.get("total_tokens")
    price = price_per_token(model) if message is not None and cost is None else None
    if price == (0, 0):
        cost = 0
    elif price and "input_tokens" in usage and "output_tokens" in usage:
        cost = price[0] * usage["input_tokens"] + price[1] * usage["output_tokens"]
    calls.append({"stage": stage, "model": model, "tokens": tokens, "cost_usd": cost})


def total_if_known(values: list):
    return sum(values) if all(v is not None for v in values) else None


def run_case(case: dict, profile: dict, challenge: bool = False) -> tuple[dict, dict]:
    calls = []
    options = dict(checkpointer=InMemorySaver(serde=make_serializer()), thread_id=str(uuid.uuid4()),
                   human_review=True, fallback_factory=lambda: [],
                   hooks={"observe_model_call": lambda *args: observe_call(calls, *args)})
    started = time.monotonic()
    with _env(environment(profile)):
        state = run_review(case["text"], case["policy"], **options)
        requirements = state["requirements"]
        before = {f.requirement_index: f for f in state["findings"]}
        matching = match_requirements(case["items"], requirements)
        labels = {i: case["expected"][case["items"][j]["id"]] for i, j in matching.items()}
        challenged = None
        if "interrupt" in state:
            answers = []
            for item in state["interrupt"]["items"]:
                i = item["index"]
                verdict = labels.get(i, "not_a_requirement")
                if challenge and challenged is None and verdict in ("met", "not_met"):
                    challenged = i
                    verdict = "met" if verdict == "not_met" else "not_met"
                answers.append({"index": i, "decision": verdict})
            state = run_review(case["text"], case["policy"], resume=answers, **options)
        if state.get("interrupt"):
            answers = [{"index": item["index"], "decision": labels.get(item["index"], "not_a_requirement")}
                       for item in state["interrupt"]["items"]]
            state = run_review(case["text"], case["policy"], resume=answers, **options)
    after = {f.requirement_index: f for f in state["findings"]}
    metrics, details = score(case, requirements, before, after, matching)
    stats = state.get("extract_stats") or {}
    fell_back = profile["extractor"] == "agent" and not state["extractor"].startswith("agent ·")
    agent_steps = stats.get("steps", 0)
    has_agent_usage = any(u.get("input") or u.get("output") for u in (stats.get("usage") or {}).values())
    agent_tokens = (stats.get("tokens") if has_agent_usage else None) if agent_steps or fell_back else 0
    agent_cost = stats.get("cost_usd") if agent_steps or fell_back else 0
    if not has_agent_usage and agent_cost == 0 and agent_steps:
        models = stats.get("models_used") or []
        if any(price_per_token(model) != (0, 0) for model in models):
            agent_cost = None
    concerns = state.get("concerns", [])
    caught = any(c["index"] == challenged and c["suggested"] == labels.get(challenged) for c in concerns)
    metrics.update(steps=agent_steps + len(calls), tokens=total_if_known([agent_tokens] + [c["tokens"] for c in calls]),
                   seconds=round(time.monotonic() - started, 3),
                   cost_usd=total_if_known([agent_cost] + [c["cost_usd"] for c in calls]),
                   challenged=int(challenged is not None), challenge_caught=int(caught))
    audit = state.get("audit") or {}
    details.update(extractor=state["extractor"], review_status=state["status"], stop_reason=stats.get("stop_reason"),
                   audit={k: audit[k] for k in ("ok", "added", "error", "skipped") if k in audit},
                   model_calls=calls, concerns=concerns)
    return metrics, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--samples", type=Path, default=SAMPLES)
    parser.add_argument("--profiles", type=Path, help="JSON profile definitions (rules baseline is built in)")
    parser.add_argument("--profile", action="append", help="Select a profile; repeat to compare. Defaults to rules.")
    parser.add_argument("--case", action="append", help="Select a case; repeat to compare. Defaults to all.")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--challenge-reviewer", action="store_true", help="Inject one wrong first-round answer per eligible trial")
    parser.add_argument("--dry-run", action="store_true", help="Print trial summaries without writing to Postgres")
    args = parser.parse_args()
    gold_version, cases = load_cases(args.gold, args.samples)
    profiles = load_profiles(args.profiles)
    names = list(dict.fromkeys(args.profile or ["rules"]))
    case_ids = list(dict.fromkeys(args.case or cases))
    if args.repeat < 1 or set(names) - profiles.keys() or set(case_ids) - cases.keys():
        parser.error("choose known profiles and cases, with --repeat at least 1")
    from psycopg import connect
    from psycopg.types.json import Jsonb

    batch = uuid.uuid4()
    print(f"Evaluation batch {batch}", flush=True)
    dsn = os.environ.get("DATABASE_URL", "postgres://review:review@localhost:5433/review")
    session = nullcontext() if args.dry_run else connect(dsn, autocommit=True)
    failures = 0
    with session as conn:
        if conn:
            conn.execute("SELECT 1 FROM eval_trials_legacy LIMIT 0")
        for name in names:
            for case_id in case_ids:
                for trial in range(1, args.repeat + 1):
                    profile = profiles[name]
                    try:
                        metrics, details = run_case(cases[case_id], profile, args.challenge_reviewer)
                    except Exception as exc:
                        failures += 1
                        metrics, details = None, {"error": f"{type(exc).__name__}: {str(exc)[:250]}"}
                    if conn:
                        config = {**profile, "challenge_reviewer": args.challenge_reviewer}
                        conn.execute("""INSERT INTO eval_trials_legacy
                            (batch_id, case_id, profile, trial, engine_version, gold_version, configuration, metrics, details)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                                     (batch, case_id, name, trial, ENGINE_VERSION, gold_version, Jsonb(config),
                                      Jsonb(metrics) if metrics is not None else None, Jsonb(details)))
                    print(f"{name} {case_id} #{trial} {json.dumps(metrics or details)}", flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
