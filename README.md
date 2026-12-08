# Requirements Review Engine

**Version:** see [`VERSION`](VERSION) and [`CHANGELOG.md`](CHANGELOG.md). The running version is in `GET /health` and the UI header.

Checks a client contract's insurance requirements against a customer's policy or policy bundle, and says exactly which requirements are met, which aren't, and which need a human, each with a citation to the contract section and the policy field behind it.

**Why:** when a startup's enterprise customer or landlord sends insurance requirements, the insurer has to check the policy against every clause. When that check is wrong, the founder's deal stalls through rounds of email. This engine makes that check fast, cited and auditable.

## Run it locally

This is a local prototype; there is no hosted deployment. You need **Docker Desktop** (with Compose) and a free **OpenRouter** API key from <https://openrouter.ai/keys>.

```bash
cd corgi-review-engine
cp .env.example .env          # then edit .env (next section)
docker compose up -d --build  # Postgres, API on :3000, two workers
```

Open <http://localhost:3000>. Pick a contract and a policy on the left and press **Run review**. Check the version in the header or with `curl localhost:3000/health`.

| Task | Command |
|---|---|
| Follow the worker logs | `docker compose logs -f worker` |
| Stop (keeps your reviews) | `docker compose down` |
| Wipe the database too | `docker compose down -v` |
| Run the tests | `cd worker && pip install -r requirements.txt && pytest -q` |

Postgres is also exposed on `localhost:5433` (user, password and database are all `review`) if you want to look at the tables.

## Configure `.env`

Only the first block is needed. `.env` holds your API keys: it is listed in `.gitignore`, so never commit it or put it in a zip you share.

**Required**

| Variable | Value | What it does |
|---|---|---|
| `LLM_PROVIDER` | `openrouter` | Which provider the agent, audit, verify, report and judge steps use. Also `gemini`, `anthropic`, `openai`, `bedrock`. Unset: the rules-only extractor runs, with no model. |
| `OPENROUTER_API_KEY` | `sk-or-…` | OpenRouter key. Also lets the evaluator default to an OpenRouter model. |
| `LLM_MODEL` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | The main agent's model. Unset: `nvidia/nemotron-3-nano-30b-a3b:free`. |

**Often changed**

| Variable | Default | What it does |
|---|---|---|
| `EVAL_MODEL`, `EVAL_PROVIDER` | `google/gemma-4-26b-a4b-it:free` on `openrouter` | The independent evaluator. Must not be the same model as `LLM_MODEL`; the same vendor is fine. |
| `EVAL_FALLBACKS` | `openrouter:nvidia/nemotron-3.5-super-vl:free` | Tried in order if the evaluator's model fails. Comma-separated `provider:model`. |
| `LLM_FALLBACKS` | none | Fallback chain for the main agent, same format. |
| `GEMINI_API_KEY` | none | Only needed if a provider or fallback is `gemini`. |
| `EVALUATOR` | `on` | `off` hides the independent check. |
| `HUMAN_REVIEW` | `on` | `off` = never pause; unsure findings stay "Needs review". |
| `REPORT`, `AUDIT`, `VERIFY` | `on` | The client report, and the model checks before and after the reviewer's answers. |
| `AGENT_MAX_SECONDS` | `420` | Time budget for the agent. Free models take 2–3 minutes per review. |
| `AGENT_MIN_INTERVAL` | `0` | Seconds between model calls. Set `4` if a free tier rate-limits you. |
| `OPENROUTER_REASONING_EFFORT` | `low` | How much the model thinks; `off` to not ask for reasoning. |
| `LOG_LEVEL` | `INFO` | `DEBUG` also logs full prompts and replies. |

`.env.example` lists the rest (budgets, timeouts, circuit breaker, recording model calls), each with a comment. After changing `.env`, run `docker compose up -d` again so the workers pick it up.

## Models used

| Step | Model (OpenRouter, free tier) | Set by |
|---|---|---|
| Main agent: reads the contract and records requirements with quotes | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | `LLM_MODEL` |
| Independent evaluator: reads the contract only | `google/gemma-4-26b-a4b-it:free` | `EVAL_MODEL` |
| Evaluator fallback | `nvidia/nemotron-3.5-super-vl:free` | `EVAL_FALLBACKS` |
| Audit, verify, client report, report clarity judge | the main agent's model | `LLM_MODEL` |
| Every met / not met decision | **no model**: deterministic rules in `worker/reviewer/compare.py` and `decisions.py` | code |
| Third reader in the cross-check | **no model**: the rules extractor in `worker/reviewer/extract_rules.py` | code |

The Independent check card and each step in the Reasoning tab show which model actually ran, including any fallback and why. Free models on OpenRouter may log prompts, so only use the sample documents or contracts you're allowed to share.

## Add your own contract or policy

**Quickest:** paste into the two text boxes on the left of the Findings screen and press **Run review**. Nothing needs saving.

**To keep it in the dropdowns:** put a file in `samples/` and refresh the page. The folder is mounted into the API container, so there's no rebuild.

- `samples/<name>.txt` shows up under **Client contract**.
- `samples/<name>.json` shows up under **Policy or list of policies**.
- Underscores become spaces in the menu (`acme_msa.txt` shows as "acme msa").

### Contract (`.txt`)

Plain text of the insurance section, copied from the contract. Keep the clause numbers: the parser splits on headings such as `9.1`, `Section 12.2`, `14.1 Required Coverage` and schedule lines (`Commercial General Liability: USD 1M each occurrence / USD 2M aggregate`), and every finding cites the section it came from. PDF input isn't supported yet, so paste the text.

### Policy (`.json`)

One policy object, or a list of them for a bundle (for example a GL policy plus a separate workers' comp policy). Line checks use the policy that carries that line; carrier rules are checked on every policy in the list.

```json
{
  "policy_number": "ABC-2026-0001",
  "carrier": {
    "name": "Example Insurance Company",
    "am_best_rating": "A-",
    "am_best_size": "VIII",
    "admitted": true,
    "admitted_states": ["NY", "NJ"],
    "risk_retention_group": false
  },
  "notice_of_cancellation_days": 30,
  "coverages": [
    { "line": "general_liability", "per_occurrence": 1000000, "aggregate": 2000000,
      "endorsements": ["additional_insured", "waiver_of_subrogation", "primary_noncontributory"] },
    { "line": "tech_eo", "per_claim": 3000000, "aggregate": 3000000, "endorsements": [] },
    { "line": "workers_comp", "statutory": true, "endorsements": [] }
  ]
}
```

| Field | Values |
|---|---|
| `coverages[].line` | `general_liability`, `tech_eo`, `cyber`, `dno`, `epl`, `auto`, `workers_comp`, `umbrella` |
| limits | `per_occurrence`, `per_claim` (claims-made lines; falls back to `per_occurrence`), `aggregate`, in dollars |
| `endorsements` | `additional_insured`, `waiver_of_subrogation`, `primary_noncontributory` |
| `statutory` | `true` if workers' comp is written at statutory limits |
| `carrier.am_best_rating` | `"A-"` or `"A- VIII"`; `null` = unrated |
| `carrier.admitted_states` | two-letter codes; leave it out if you don't know |
| `carrier.risk_retention_group` | `true` / `false`; leave it out to infer from the carrier name |
| `notice_of_cancellation_days` | days of cancellation notice the policy gives |

A policy that doesn't match this shape is rejected when you press Run (`invalid_request`); check it against the table. Requirements the engine can't express (for example "for three years after it ends") always go to a reviewer instead of being guessed.

## How it works

### Design principles

1. **The LLM reads; code decides.** The AI step only extracts requirements from the contract into a strict schema. Whether a requirement is met is decided by deterministic code (`worker/reviewer/compare.py`): limits, endorsements, A.M. Best rating order, admitted status, notice period.
2. **Every finding cites its source**: the contract section and the policy field.
3. **"I'm not sure" is a valid answer.** Any extraction below the confidence threshold becomes `needs_human`, even if the rule would have passed it.
4. **Every LLM quote is grounded.** The extractor must quote the contract word for word; quotes that can't be found in the contract are treated as possible hallucinations and sent to a human.
5. **An LLM outage never fails a review.** The worker falls back to the rules extractor and records it.
6. **Corrections become eval data.** `POST /reviews/:id/feedback` stores human corrections against the exact finding.

### The review agent

When an LLM is configured, extraction is done by a **LangChain `create_agent`** graph (LangGraph underneath), run inside a **harness** and **streamed to the browser as AG-UI events over SSE**.

**Tools** (`worker/reviewer/agent/tools.py`): `record_requirements` (batch: every requirement in one call, each item accepted or rejected on its own), `list_recorded`, `list_sections`, `read_section`, `search_contract`, `record_requirement` (checks the fields the requirement type needs, ignores the ones it doesn't, and verifies the quote is word-for-word in the contract; otherwise `REJECTED: why`), `flag_for_human` (with the requirement ids it concerns), `finish`. The agent never sees the policy: comparing is done by code after it finishes.

**Harness** (`worker/reviewer/agent/harness.py`) = `create_agent(..., middleware=[...])`:
- `FallbackMiddleware`: model fallback chain from `LLM_FALLBACKS`; the next model takes the same request when one fails, is exhausted or times out (sticky for the rest of the run)
- per-call timeout (`AGENT_MODEL_TIMEOUT`) and OpenRouter SDK retries turned off, so a dead endpoint fails over in under a second instead of hanging
- `ContextEditingMiddleware` + `ClearToolUsesEdit`: old tool results are cleared past `AGENT_CONTEXT_TRIGGER` tokens
- `ModelCallLimitMiddleware` / `ToolCallLimitMiddleware` (built in): hard caps on model and tool calls
- `HarnessMiddleware`: visible rate-limit retries with the provider's suggested delay, optional pacing between calls, a budget warning to the agent when 3 model calls are left, loop detection (third identical call blocked), tool errors turned into messages the agent can act on
- a repetition guard that stops a call when the model keeps repeating the same sentence, and a cap on one reply's length (`AGENT_MAX_OUTPUT_TOKENS`)
- a PLAN call without tools before recording; a self-review checklist of every requirement kind × coverage line
- crash resume from the last agent step (`agent_progress`), cancel checks before every model call, a per-model circuit breaker shared by workers, cost per review, and every model call recorded for replay
- a wall-clock time budget around the run
- **coverage cross-check**: after the agent finishes, the rules extractor runs too; anything the agent missed is added as *needs human* with the reason "missed by the agent"
- if the agent fails outright, the review falls back to the rules extractor

- **self-review**: the first `finish` returns a checklist of every requirement type with how many were recorded; the agent checks it against the contract, records or flags what's missing, then finishes (`AGENT_SELF_REVIEW=off` to skip). Once `finish` succeeds the harness ends the loop without another model call.

**Boundary:** the agent gathers evidence; the final met / not met is always recomputed by code.

### Decision tree (`worker/reviewer/decisions.py`)

Every finding records the rule that produced it (`rule` in `GET /reviews/:id`, badge in the UI). First match wins:

| Rule | When | Result |
|---|---|---|
| `R0.human` | a reviewer answered it during the human-review pause | their verdict (`not_a_requirement` → dismissed, left out of the counts) |
| `R1.cross_check` | found by the rules cross-check, missed by the agent | needs human |
| `R1.audit` | found by the audit model after extraction (quote verified) | needs human |
| `R2.other` | a requirement no typed kind can express (statutory cover, a tail period, a state) | needs human |
| `R2.floor` | "the greater of $X or a formula" and the policy is at or above $X | needs human |
| `R2.flag` | the agent flagged the section as conditional or ambiguous | needs human |
| `R4.floor` | "the greater of $X or a formula" and the policy is below $X | not met |
| `R3.confidence` | extraction confidence below 0.75 | needs human |
| `R4.limit` · `R4.endorsement` · `R4.rating` · `R4.admitted` · `R4.notice` · `R4.missing_line` · `R4.no_data` | deterministic check against the policy | met / not met / needs human |

Review status: `V4` the agent failed, only the rules extractor ran and no audit checked it → `needs_human`; `V1` any finding needs a human or an unreviewed flag → `needs_human`; `V2` nothing extracted → `needs_human`; `V3` otherwise → `completed`.

### Human review (pause and resume)

Two model checks sit around it and decide nothing: an **audit** before the pause lists obligations with no finding (each quote verified, then sent to the reviewer), and a **verify** step after the answers re-reads them against the contract and policy data; answers it questions come back to the reviewer once.


With `HUMAN_REVIEW=on` (default) the LangGraph pipeline has a `review` step after the gate. If any finding is one a person can settle (R1, R2, R3, R4.no_data), the run calls LangGraph `interrupt()` and stops:

1. The state is saved by a **`PostgresSaver` checkpointer** in the same database (thread id = review id). The review becomes `awaiting_human`; what was asked is in `pending_review`; the stream ends with `CUSTOM review.awaiting_human` and `RUN_FINISHED {status: "awaiting_human"}`.
2. The reviewer answers in the UI (or `POST /reviews/:id/resume`). The API checks the review is waiting and every answer is for an item it asked about, then queues a `resume` job.
3. The worker resumes with `Command(resume=answers)`. Parse, the agent, grounding and the compare are **not** re-run: only the review step and the summary. Answered items get `R0.human`.

The same checkpoints make crashes cheap: a retried job continues from the last finished stage instead of calling the model again.

**Models:** OpenRouter goes through `ChatOpenRouter` (`langchain-openrouter`): reasoning requested with `reasoning={effort, summary}` and streamed as AG-UI `REASONING_*` events, provider routing via `openrouter_provider` (e.g. `data_collection: deny`), app attribution, and one OpenRouter `session_id` per review so every call of a review is grouped. Gemini, OpenAI and Anthropic use their LangChain chat models.

### Streaming (AG-UI over SSE)

```
LangGraph agent ──ag-ui-langgraph──► AG-UI events ──► worker: INSERT agui_events + NOTIFY
                                                                         │
browser ◄── SSE  GET /reviews/:id/stream ◄── API: LISTEN agui_events ◄──┘
```

- One review attempt = one AG-UI run: `RUN_STARTED` → `STATE_SNAPSHOT` → `STEP_STARTED`/`STEP_FINISHED` per pipeline stage with `STATE_DELTA` (JSON Patch) results → the agent's `TEXT_MESSAGE_*`, `REASONING_*`, `TOOL_CALL_START/ARGS/END/RESULT`, `CUSTOM harness.*` → `RUN_FINISHED` (or `RUN_ERROR` with `code: retrying | dead`).
- The API keeps one `LISTEN` connection and fans events out to SSE clients; the NOTIFY payload is only `{review_id, id}`.
- Every SSE message carries `id:`; a reconnect sends `Last-Event-ID` and gets only what it missed. After the run is over the endpoint answers `204`, which stops `EventSource` from reconnecting.
- Reloading the page with `#<review-id>` in the URL replays the whole run from the stored events.
- No polling anywhere. `GET /reviews/:id/events` still returns the stored AG-UI events as JSON for debugging.

### Architecture

```
POST /reviews ──► API (Bun · Hono · Drizzle) ──► Postgres: reviews + jobs (one transaction)
                                                      │
                     worker(s) claim jobs with FOR UPDATE SKIP LOCKED
                                                      │
                LangGraph: parse ─► extract ─► compare ─► summarize
                                                      │
                     requirements · policy_terms · findings ─► GET /reviews/:id
```

- **Queue:** Postgres-backed, no extra infrastructure. Retries with exponential backoff (10s, 20s, 40s…), dead-letter after `max_attempts`, and a reaper that requeues jobs from crashed workers.
- **Idempotency:** `Idempotency-Key` header plus a unique index; concurrent duplicates return the original review.
- **Atomic results:** a review's requirements, findings and status are written in one transaction; partial output from a failed attempt is cleared on retry.
- **Versioning:** every review stores `prompt_version` and `schema_version`, so results can be reproduced later.

### API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/reviews` | Create a review (`contract_text`, structured `policy`, optional `customer_ref`). Returns `202` + id. |
| `GET` | `/reviews/:id` | Status, summary, findings with citations and the decision `rule`; `pending_review` while `awaiting_human` |
| `GET` | `/reviews/:id/stream` | AG-UI events over SSE (live, with replay via `Last-Event-ID`) |
| `GET` | `/reviews/:id/events` | Stored AG-UI events as JSON (debugging) |
| `POST` | `/reviews/:id/resume` | Answer a review paused for a person: `{answers: [{index, decision: met\|not_met\|not_a_requirement\|needs_human, note?}]}`. `202`, `409` if it isn't waiting, `400` for an item it didn't ask about |
| `POST` | `/reviews/:id/cancel` | Cancel: at once if queued or paused, at the next stage / model call if running. `409` if already finished |
| `GET` | `/reviews/:id/model-calls` | Recorded model requests/responses (`?full=1` includes requests). Replay: `python -m reviewer.replay <id>` |
| `POST` | `/reviews/:id/feedback` | Human correction of one finding |
| `GET` | `/health` | Liveness + DB check |

The policy is sent as structured JSON: the insurer already holds its own policies, so only the contract needs AI extraction. See `samples/`.

### Example result (sample MSA vs. a risk-retention-group policy)

| Status | Requirement | Contract |
|---|---|---|
| met | GL $1M per occurrence | Section 9.1 |
| met | GL $2M aggregate | Section 9.1 |
| met | Additional insured on GL | Section 9.1 |
| **not met** | Primary & non-contributory on GL | Section 9.1 |
| **not met** | Tech E&O $3M per claim (policy: $2M) | Section 9.2 |
| **not met** | Tech E&O $3M aggregate (policy: $2M) | Section 9.2 |
| met | Cyber $2M per claim | Section 9.3 |
| **not met** | A.M. Best A- or better (carrier unrated) | Section 9.4 |
| **not met** | Admitted carrier | Section 9.4 |
| met | 30 days' notice of cancellation | Section 9.5 |

### Live evaluation

The Review screen streams two independent readings after contract parsing. The agent and evaluator use separate prompts and quote-grounded tools. The evaluator receives only the contract. The worker compares the two readings and the rules extractor, shows who supports each finding, and sends disputed rows to the reviewer.

Set `OPENROUTER_API_KEY` in `.env`, then start the app with `docker compose up -d --build`. The evaluator runs on OpenRouter by default: `google/gemma-4-26b-a4b-it:free` (a different vendor from the main Nemotron agent), falling back to `nvidia/nemotron-3.5-super-vl:free` on a timeout or provider error. Fallbacks skip whatever model the main agent uses. Override with `EVAL_PROVIDER`, `EVAL_MODEL` and `EVAL_FALLBACKS` (comma-separated `provider:model`), or set `EVALUATOR=off`. Without an OpenRouter key it uses Gemini if `GEMINI_API_KEY` is set. Same-model configurations, provider errors and an absent evaluator show as **Unavailable** in the Independent check card.

Each finding is read three ways: main agent, evaluator, rules. Two readers that agree settle it (**AGREE**); a reading only the main agent has, or three different readings, goes to the reviewer. The card tracks agreement, possible misses, possible extras and conflicts, plus report checks and run health. The worker validates amounts, day counts and ratings in the client report against evidence and replaces unsupported text with template wording.

A reviewer can pick which grounded reading to use when fields conflict. Their decision keeps the code's own check next to it, so the report still says what the policy has.

Policy input accepts a JSON policy object or a list of policy objects. Line-specific checks use the policy carrying that coverage and carrier requirements are checked across all supplied policies. Try the lease with `samples/policy_lease_bundle.json` to see statutory workers' compensation decided from the separate WC policy.

### Insight cards and reasoning

The Findings screen opens with the **Reasoning** panel: each agent and evaluator step streams its reasoning under "Thinking…", then folds to "Thought for Ns" with the model's reply and its tool calls below. Under it, **Insights** shows typed cards the worker sends as `CUSTOM "insights"` AG-UI events: uncovered limits, each limit gap with the shortfall, missing coverage and endorsements, carrier issues, items for a reviewer, the independent check, reader disagreements and the requests for the client. Code computes every number on a card; the only model-written text is the report summary, which the judge fact-checks.

### Screens

There are two: **Findings** (the review workspace: input, independent check, result, grouped findings table, reviewer pause and client report) and **How it works** (the live system diagram with the event log). The 0.8–0.9 benchmark runner, gold labels and evaluation dashboard were removed in 0.9.1; the live independent evaluator replaces them.

## Status

- [x] Day 1: API, schema, queue (retry, dead-letter, reaper), LangGraph pipeline, deterministic comparison, confidence gate, rule-based baseline extractor, tests
- [x] Day 2: LLM extractor (OpenRouter incl. free Nemotron, Gemini, Anthropic, OpenAI, Bedrock; same schema) with grounding check and rules fallback, per-stage `review_events`, demo UI, `per_claim` limits, harder sample contracts
- [x] Tool-using review agent (LangChain `create_agent`) with a middleware harness, coverage cross-check, and AG-UI streaming over SSE
- [x] Batch tool, context trimming, model fallback chain (0.6.0)
- [x] Decision tree with rule ids, agent self-review, human-review pause/resume on LangGraph checkpoints (0.7.0)
- [x] Scoped flags, repetition guard, A.M. Best size class, admitted state, risk-retention-group ban (0.7.1)
- [x] Plan step, kind × line self-review, structured finish, crash resume mid-agent, cancel, circuit breaker, cost per review, recorded model calls + replay (0.7.2)
- [x] Named rejections with exact-quote hints, unfixed-rejection guard, schedule-line rules, floors, dismissed status, report agent (0.7.3)
- [x] Audit and verify model checks around the human review, repetition retry, V4, rules extractor fixes (0.7.4)
- [x] Gold set, evaluation runner, and dashboard (0.8.0; removed in 0.9.1)
- [x] Independent evaluator, live cross-checks, report faithfulness, and policy bundles (0.9.0)
- [x] Evaluator on OpenRouter with fallback, benchmarks removed, two-screen UI, Findings redesign (0.9.1)
- [ ] PDF input
- [ ] Langfuse or LangSmith tracing
- [x] Tabbed Findings workspace, insight cards, chat-style reasoning (0.10–0.11)
- Local prototype only; no hosted deployment planned
