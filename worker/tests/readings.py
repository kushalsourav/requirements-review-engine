"""Recorded readings of the three sample contracts (one batch + finish), used as stand-ins for the
main agent and the evaluator in offline tests. They replaced the benchmark scripts in v0.9.1."""
from langchain_core.messages import AIMessage

from reviewer.agent.models import ScriptedChatModel


def _l(line, amount, basis, anchor, quote, **kw):
    return {"line": line, "kind": "coverage_limit", "amount": amount, "basis": basis, "anchor": anchor, "quote": quote, **kw}


READINGS = {
    "msa_insurance_clause.txt": [
        _l("general_liability", 1000000, "per_occurrence", "Section 9.1", "$1,000,000 per occurrence"),
        _l("general_liability", 2000000, "aggregate", "Section 9.1", "$2,000,000 in the aggregate"),
        {"line": "general_liability", "kind": "additional_insured", "anchor": "Section 9.1",
         "quote": "Customer shall be named as an additional insured"},
        {"line": "general_liability", "kind": "primary_noncontributory", "anchor": "Section 9.1",
         "quote": "such coverage shall be primary and non-contributory"},
        _l("tech_eo", 3000000, "per_claim", "Section 9.2", "$3,000,000 per claim"),
        _l("tech_eo", 3000000, "aggregate", "Section 9.2", "$3,000,000 aggregate"),
        _l("cyber", 2000000, "per_claim", "Section 9.3", "$2,000,000 per claim"),
        {"line": "any", "kind": "carrier_rating", "min_rating": "A- VII", "anchor": "Section 9.4",
         "quote": "A.M. Best rating of A- VII or better"},
        {"line": "any", "kind": "admitted_carrier", "state": "New York", "anchor": "Section 9.4",
         "quote": "insurers admitted to do business in the State of New York"},
        {"line": "any", "kind": "admitted_carrier", "anchor": "Section 9.4",
         "quote": "Policies issued by risk retention groups are not acceptable"},
        {"line": "any", "kind": "notice_of_cancellation", "days": 30, "anchor": "Section 9.5",
         "quote": "at least 30 days' prior written notice of cancellation"},
    ],
    "enterprise_dpa_clause.txt": [
        _l("tech_eo", 2000000, "per_claim", "Paragraph 5", "USD 2M each claim"),
        _l("tech_eo", 2000000, "aggregate", "Paragraph 5", "USD 2M annual aggregate"),
        _l("general_liability", 1000000, "per_occurrence", "Paragraph 6", "USD 1M each occurrence"),
        _l("general_liability", 2000000, "aggregate", "Paragraph 6", "USD 2M aggregate"),
        _l("cyber", 3000000, "per_claim", "Paragraph 7", "USD 3M each claim"),
        _l("cyber", 5000000, "per_claim", "Section 12.2", "the greater of $5,000,000 or two times the annual fees"),
        {"line": "any", "kind": "carrier_rating", "min_rating": "A", "anchor": "Paragraph 8",
         "quote": "AM Best financial strength rating of at least A"},
        {"line": "general_liability", "kind": "additional_insured", "anchor": "Paragraph 8",
         "quote": "Certificates naming Customer as additional insured on the CGL policy"},
        {"line": "any", "kind": "other", "description": "keep the insurance for three years after the agreement ends",
         "anchor": "Section 12.1", "quote": "for three years after it ends"},
    ],
    "lease_insurance_clause.txt": [
        _l("general_liability", 2000000, "per_occurrence", "Paragraph 3", "Two Million Dollars ($2,000,000) for each occurrence"),
        _l("general_liability", 4000000, "aggregate", "Paragraph 3", "Four Million Dollars ($4,000,000) general aggregate"),
        _l("umbrella", 5000000, "per_occurrence", "Paragraph 4", "umbrella or excess liability coverage of $5,000,000"),
        {"line": "workers_comp", "kind": "other", "description": "workers' compensation as required by statute",
         "anchor": "Paragraph 5", "quote": "workers' compensation as required by statute"},
        {"line": "general_liability", "kind": "additional_insured", "anchor": "Section 14.2",
         "quote": "Landlord, its property manager and its lender shall be included as additional insureds"},
        {"line": "general_liability", "kind": "waiver_of_subrogation", "anchor": "Section 14.2",
         "quote": "Tenant's insurer shall waive all rights of subrogation against Landlord"},
        {"line": "any", "kind": "carrier_rating", "min_rating": "A-/VIII", "anchor": "Section 14.3",
         "quote": "rated not lower than A-/VIII by A.M. Best"},
        {"line": "any", "kind": "admitted_carrier", "anchor": "Section 14.3",
         "quote": "written by a company licensed in the state where the Premises are located"},
        {"line": "any", "kind": "notice_of_cancellation", "days": 30, "anchor": "Section 14.3",
         "quote": "thirty (30) days' notice prior to any cancellation"},
    ],
}


def reader(contract_file: str, delay: float = 0.0) -> ScriptedChatModel:
    items = READINGS[contract_file]
    return ScriptedChatModel(delay=delay, script=[
        AIMessage(id="r1", content="Recording every obligation.", tool_calls=[
            {"name": "record_requirements", "id": "c1", "args": {"items": items}}]),
        AIMessage(id="r2", content="Done.", tool_calls=[{"name": "finish", "id": "c2", "args": {"notes": "all recorded"}}])])
