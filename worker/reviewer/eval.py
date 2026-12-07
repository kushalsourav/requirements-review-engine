"""Queue and follow a labeled evaluation through the same API as the browser."""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request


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
        payload = {k: v for k, v in vars(args).items() if k not in ("enqueue", "fallbacks", "cases")}
        payload.update(fallbacks=[s.strip() for s in args.fallbacks.split(",") if s.strip()], cases=cases)
        with request("/evals", payload) as response:
            run = json.load(response)
        path = "/evals/" + run["id"]
        print(f"{run['label']} · {run['id']}", flush=True)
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
                        print(json.dumps({key: totals.get(key) for key in (
                            "verdict_accuracy", "dangerous_passes", "false_failures", "recall", "precision", "f1", "failed",
                        )}), flush=True)
                        raise SystemExit(1 if totals.get("failed", 0) else 0)
    except urllib.error.HTTPError as exc:
        parser.exit(1, f"Evaluation API returned {exc.code}: {exc.read().decode()}\n")
    except urllib.error.URLError as exc:
        parser.exit(1, f"Evaluation API unavailable: {exc.reason}\n")


if __name__ == "__main__":
    main()
