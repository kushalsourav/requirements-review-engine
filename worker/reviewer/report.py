"""Report agent: writes the outcome in plain language AFTER the code (and the reviewer) decided.

It gets the final findings and writes a summary, the gaps with what would fix them, what is still
open, and a draft email to the client. It cannot change a verdict: its text is shown next to the
findings, the counts come from code. If no model is configured, or the model fails, a template
report is built from the same findings (labelled as such)."""
from __future__ import annotations

import logging
import os
import re

log = logging.getLogger("reviewer.report")
REPORT_VERSION = "report-v1"

SYSTEM = """You write the outcome of an insurance requirements review for an account manager at an
insurance carrier. The verdicts below were decided by code and a human reviewer. Never change a
verdict, never add a requirement, never invent numbers: use only the facts given.

Answer in exactly these four parts, each starting with its label on its own line:
SUMMARY:
2-3 sentences: is the policy compliant, and the biggest gaps.
GAPS:
one "- " bullet per NOT MET item: what the contract requires, what the policy has, what would fix it.
The fix is something the insured client does: raise a limit, add an endorsement, or place the coverage
with a carrier that qualifies (for example "place this coverage with an insurer admitted in New York").
Never ask a carrier to change its own rating, admission or status.
OPEN:
one "- " bullet per item that still needs a person, with what to ask for. "- none" if there are none.
EMAIL:
a short plain-text email to the insured client listing what they must change or send. No subject line or Markdown fences."""


def _line(f: dict) -> str:
    return (f"[{f['status'].upper()}] {f['what']} ({f['anchor']}: \"{f['quote'][:160]}\") "
            f"rule {f['rule']}: {f['reason']}")


def _facts(findings: list[dict], summary: dict) -> str:
    counts = {k: summary.get(k, 0) for k in ("met", "not_met", "needs_human", "dismissed")}
    return f"Counts: {counts}\nFindings:\n" + "\n".join(_line(f) for f in findings if f["status"] != "dismissed")


def parse(text: str) -> dict:
    text = "\n".join(text.splitlines())
    text = re.sub(r"(?m)^[ \t]*(?:`{3,}|~{3,})[^\S\n]*[\w+-]*[ \t]*$", "", text)
    parts: dict[str, str] = {}
    label = r"^[ \t]*\**(SUMMARY|GAPS|OPEN|EMAIL)\**[ \t]*:\**[ \t]*"
    headers = list(re.finditer(label, text, re.I | re.M))
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        parts[m.group(1).lower()] = text[m.end():end].strip()
    bullets = lambda s: [b.strip()[2:].strip() for b in (s or "").splitlines() if b.strip().startswith(("- ", "* "))]
    open_items = [b for b in bullets(parts.get("open")) if b.lower() not in ("none", "none.")]
    return {"summary": parts.get("summary") or text.strip()[:2000], "gaps": bullets(parts.get("gaps")), "open": open_items,
            "email": parts.get("email", "")}


def template(findings: list[dict], summary: dict) -> dict:
    gaps = [f"{f['what']}: {f['reason']}" for f in findings if f["status"] == "not_met"]
    open_items = [f"{f['what']} ({f['anchor']}): {f['reason']}" for f in findings if f["status"] == "needs_human"]
    met, nm, nh = summary.get("met", 0), summary.get("not_met", 0), summary.get("needs_human", 0)
    need = lambda n: f"{n} {'needs' if n == 1 else 'need'} a person"
    verdict = ("The policy meets every requirement found." if not nm and not nh else
               (f"The policy does not meet {nm} requirement(s)" if nm else "Nothing is clearly unmet")
               + (f"; {need(nh)}." if nh else "."))
    email = ("Hello,\n\nWe reviewed your certificate against the contract's insurance requirements. "
             + ("Everything we checked is in order." if not gaps else "Please arrange the following:\n" +
                "\n".join(f"- {g}" for g in gaps))
             + ("\n\nWe also need you to confirm:\n" + "\n".join(f"- {o}" for o in open_items) if open_items else "")
             + "\n\nThank you.")
    return {"summary": f"{met} met, {nm} not met, {need(nh)}. {verdict}", "gaps": gaps, "open": open_items,
            "email": email}


def _model(cfg: dict, session: str | None):
    if cfg.get("report_model_factory"):
        return cfg["report_model_factory"]()
    from .llm import configured_provider

    provider = configured_provider()
    if not provider or provider == "scripted":
        return None
    from .agent.models import get_chat_model
    return get_chat_model(session_id=session)


def write_report(findings: list[dict], summary: dict, cfg: dict, session: str | None = None) -> dict:
    """findings: [{status, rule, what, anchor, quote, reason}] in display order."""
    base = {"version": REPORT_VERSION, "counts_from": "code"}
    if os.environ.get("REPORT", "on").lower() in ("off", "0", "false"):
        return {**base, "source": "off", **template(findings, summary)}
    try:
        got = _model(cfg, session)
    except Exception as e:  # noqa: BLE001
        log.warning("report model unavailable: %s", e)
        got = None
    if not got:
        return {**base, "source": "template (no model configured)", **template(findings, summary)}
    model, name = got
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from .checks import invoke_check
        msg = invoke_check(model, name, "report", cfg,
                           [SystemMessage(SYSTEM), HumanMessage(_facts(findings, summary))])
        text = msg.text if isinstance(getattr(msg, "text", None), str) else str(msg.content)
        out = parse(text)
        if not out["email"]:
            out["email"] = template(findings, summary)["email"]
        um = getattr(msg, "usage_metadata", None) or {}
        return {**base, "source": name, "tokens": um.get("total_tokens"), **out}
    except Exception as e:  # noqa: BLE001 — the report is a convenience; the review never fails on it
        log.warning("report model failed (%s); using the template", e)
        return {**base, "source": f"template ({name} failed: {type(e).__name__})", **template(findings, summary)}
