"""Persist adjudicated cross-check items and export their gold case document."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .crosscheck import shadow_index
from .schemas import dump_policy, policies

log = logging.getLogger(__name__)


def candidate(review_id: str, result: dict) -> dict | None:
    human = result.get("human") or {}
    compared = shadow_index(result.get("live_eval"))
    disputed = {int(i): answer for i, answer in human.items()
                if int(i) in compared and compared[int(i)]["state"] != "AGREE"}
    if not disputed:
        return None
    expected, dismissed = [], []
    counts = dict.fromkeys(("met", "not_met", "needs_human"), 0)
    for f in result["findings"]:
        i = f.requirement_index
        r = result["requirements"][i]
        answered = disputed.get(i)
        item = {"id": f"item-{i + 1}", "line": r.line, "kind": r.kind, "value": r.value,
                "anchor": r.source_anchor, "quote": r.source_text,
                "status": f.status, "rule_family": f.rule.split(".")[0],
                "note": (answered or {}).get("note", ""),
                "label_source": "reviewer" if answered else "review_result"}
        if answered:
            item["reviewer_answer"] = answered["decision"]
            if answered.get("reading"):
                item["preferred_reader"] = answered["reading"]
        if f.status == "dismissed":
            if answered:
                dismissed.append(item)
            continue
        counts[f.status] += 1
        expected.append(item)
    return {"id": "auto_" + review_id.replace("-", "_"), "status": "unreviewed", "review_id": review_id,
            "contract": f"Review {review_id[:8]}", "contract_text": result["contract_text"],
            "policy": ", ".join(p.policy_number for p in policies(result["policy"])),
            "policy_data": dump_policy(result["policy"]), "expected": expected, "dismissed": dismissed,
            "expected_counts": counts, "tags": ["adjudicated"], "baseline": False}


def capture(conn, job, result):
    if (job.get("payload") or {}).get("reviewer") == "evaluation-gold":
        return False
    review_id = str(job["review_id"])
    document = candidate(review_id, result)
    if document is None:
        return False
    conn.execute("""
        INSERT INTO review_gold (review_id, status, document) VALUES (%s, 'unreviewed', %s)
        ON CONFLICT (review_id) DO UPDATE
          SET document = EXCLUDED.document, status = 'unreviewed', file_synced = false, updated_at = now()
          WHERE review_gold.document IS DISTINCT FROM EXCLUDED.document AND review_gold.status = 'unreviewed'
    """, (review_id, Jsonb(document)))
    return True


def sync_one(conn):
    from .replay import save_fixture

    try:
        with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute("""
                SELECT review_id, document FROM review_gold WHERE NOT file_synced
                ORDER BY updated_at FOR UPDATE SKIP LOCKED LIMIT 1
            """).fetchone()
            if not row:
                return
            root = Path(os.environ.get("GOLD_DIR", "/evals/gold"))
            save_fixture(row["document"], root / "auto" / f"{row['review_id']}.json")
            cur.execute("UPDATE review_gold SET file_synced = true WHERE review_id = %s", (row["review_id"],))
    except OSError as exc:
        log.warning("Could not export adjudicated gold file: %s", exc)
