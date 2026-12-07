from reviewer.eval_metrics import aggregate, match, score


def item(id, status="met", anchor="Section 1", amount=1_000_000, line="general_liability", **rest):
    return {"id": id, "line": line, "kind": "coverage_limit", "status": status,
            "anchor": anchor, "value": {"amount": amount, "basis": "aggregate"}, **rest}


def test_score_counts_critical_missing_extra_and_routing():
    gold = [item("dangerous", "not_met"), item("false-denial", amount=2),
            item("missing", "needs_human", amount=3), item("missed-route", "needs_human", amount=4),
            item("over-route", amount=5)]
    predicted = [item("p1"), item("p2", "not_met", amount=2), item("p4", amount=4),
                 item("p5", amount=5, automated_status="needs_human"), item("extra", amount=6)]
    scorecard, diff = score(gold, predicted)
    assert scorecard["recall"] == scorecard["precision"] == scorecard["f1"] == 0.8
    assert scorecard["dangerous_passes"] == 1 and scorecard["false_failures"] == 1
    assert scorecard["critical_errors"] == 2 and scorecard["verdict_accuracy"] == 0.25
    assert scorecard["confusion"]["needs_human"]["missing"] == 1
    assert scorecard["confusion"]["missing"]["met"] == 1
    assert scorecard["unnecessary_escalations"] == scorecard["missed_escalations"] == 1
    assert diff["items"][2]["predicted"] is None and len(diff["extra"]) == 1


def test_anchor_breaks_ties_and_field_accuracy_detects_misread_amount():
    gold = [item("a", amount=1), item("b", anchor="Section 2", amount=1),
            item("bad-amount", anchor="Section 3", amount=10)]
    predicted = [item("b", anchor="Section 2", amount=1), item("a", anchor="Other anchor", amount=1),
                 item("wrong", anchor="Section 3", amount=15)]
    assert match(gold, predicted) == {0: 1, 1: 0}
    metrics, _ = score(gold, predicted)
    assert metrics["field_accuracy"] == {"line": 1, "basis": 1, "amount": 2 / 3}


def test_consistency_is_per_item_and_only_measured_across_repeats():
    labels = [item("steady"), item("flaky", amount=2)]
    gold = {"tags": ["sample"], "expected_counts": {"met": 2, "not_met": 0, "needs_human": 0}}
    rows = []
    for second in ("met", "not_met", "met"):
        metric, diff = score(labels, [item("p1"), item("p2", second, amount=2)])
        rows.append({"case_id": "sample", "gold": gold, "metrics": metric, "diff": diff, "error": None})
    assert aggregate(rows[:1], 3)["consistency"] is None
    result = aggregate(rows, 3)
    assert result["consistency"] == 0.5
    assert result["cases"][0]["flaky"] == ["flaky"] and result["cases"][0]["status"] == "flaky"
    assert result["cases"][0]["got"]["met"] == {"min": 1, "max": 2, "mean": 5 / 3}
