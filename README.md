# Requirements Review Engine

**Version:** see [`VERSION`](VERSION) and [`CHANGELOG.md`](CHANGELOG.md). The running version is in `GET /health` and the UI header.

Checks a client contract's insurance requirements against a customer's policy or policy bundle, and says exactly which requirements are met, which aren't, and which need a human, each with a citation to the contract section and the policy field behind it.

**Why:** when a startup's enterprise customer or landlord sends insurance requirements, the insurer has to check the policy against every clause. When that check is wrong, the founder's deal stalls through rounds of email. This engine makes that check fast, cited and auditable.

## Design principles

1. **The LLM reads; code decides.** The AI step only extracts requirements from the contract into a strict schema. Whether a requirement is met is decided by deterministic code (`worker/reviewer/compare.py`): limits, endorsements, A.M. Best rating order, admitted status, notice period.
2. **Every finding cites its source**: the contract section and the policy field.
3. **"I'm not sure" is a valid answer.** Any extraction below the confidence threshold becomes `needs_human`, even if the rule would have passed it.
4. **Every LLM quote is grounded.** The extractor must quote the contract word for word; quotes that can't be found in the contract are treated as possible hallucinations and sent to a human.
5. **An LLM outage never fails a review.** The worker falls back to the rules extractor and records it.
6. **Corrections become eval data.** `POST /reviews/:id/feedback` stores human corrections against the exact finding.

## The review agent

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

## Decision tree (`worker/reviewer/decisions.py`)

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

## Human review (pause and resume)

Two model checks sit around it and decide nothing: an **audit** before the pause lists obligations with no finding (each quote verified, then sent to the reviewer), and a **verify** step after the answers re-reads them against the contract and policy data; answers it questions come back to the reviewer once.


With `HUMAN_REVIEW=on` (default) the LangGraph pipeline has a `review` step after the gate. If any finding is one a person can settle (R1, R2, R3, R4.no_data), the run calls LangGraph `interrupt()` and stops:

1. The state is saved by a **`PostgresSaver` checkpointer** in the same database (thread id = review id). The review becomes `awaiting_human`; what was asked is in `pending_review`; the stream ends with `CUSTOM review.awaiting_human` and `RUN_FINISHED {status: "awaiting_human"}`.
2. The reviewer answers in the UI (or `POST /reviews/:id/resume`). The API checks the review is waiting and every answer is for an item it asked about, then queues a `resume` job.
3. The worker resumes with `Command(resume=answers)`. Parse, the agent, grounding and the compare are **not** re-run: only the review step and the summary. Answered items get `R0.human`.

The same checkpoints make crashes cheap: a retried job continues from the last finished stage instead of calling the model again.

**Models:** OpenRouter goes through `ChatOpenRouter` (`langchain-openrouter`): reasoning requested with `reasoning={effort, summary}` and streamed as AG-UI `REASONING_*` events, provider routing via `openrouter_provider` (e.g. `data_collection: deny`), app attribution, and one OpenRouter `session_id` per review so every call of a review is grouped. Gemini, OpenAI and Anthropic use their LangChain chat models.

## Streaming (AG-UI over SSE)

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

## Architecture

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

## API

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

## Run it

```bash
cp .env.example .env        # set LLM_PROVIDER=openrouter + OPENROUTER_API_KEY (free Nemotron) or gemini + GEMINI_API_KEY
docker compose up --build
# open http://localhost:3000  → demo UI (input · live backend pipeline · findings)
# in another terminal
BODY=$(python3 -c "import json;print(json.dumps({'contract_text':open('samples/msa_insurance_clause.txt').read(),'policy':json.load(open('samples/policy_rrg.json'))}))")
curl -s -XPOST localhost:3000/reviews -H 'content-type: application/json' -H 'Idempotency-Key: demo-1' -d "$BODY"
curl -s localhost:3000/reviews/<id>
```

Tests: `cd worker && pip install -r requirements.txt && pytest -q`

## Example result (sample MSA vs. a risk-retention-group policy)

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

## Live evaluation

The Review screen streams two independent readings after contract parsing. The agent and evaluator use separate prompts and quote-grounded tools. The evaluator receives only the contract. The worker compares the two readings and the rules extractor, shows who supports each finding, and sends disputed rows to the reviewer.

Set `OPENROUTER_API_KEY` and `GEMINI_API_KEY` in `.env`, then start the app with `docker compose up -d --build`. With a Gemini key the evaluator defaults to `gemini-3.5-flash`. Otherwise it uses the first configured `LLM_FALLBACKS` entry. Set `EVAL_PROVIDER` and `EVAL_MODEL` to choose it explicitly, or set `EVALUATOR=off` to disable it. The main agent reserves the evaluator model from its fallback chain. Same-model configurations, provider errors, and an absent evaluator appear as **Unavailable** on the Review screen.

The scorecard tracks agreement, misses, extras, and conflicts. It also shows combined run behavior and report checks. The worker validates monetary amounts, day counts, and ratings against evidence and replaces unsupported text with template wording. A separate model call scores the corrected report’s clarity. Pricing depends on the provider’s usage data and configured prices.

A reviewer can choose which grounded reading to use when fields conflict. The answers create an unreviewed record under `evals/gold/auto/`. **Promote to gold** makes it available to future benchmark runs. Promoted documents and their source reviews are stored locally. Auto-generated gold files are ignored by Git.

Policy input accepts a JSON policy object or a list of policy objects. Line-specific checks use the policy carrying that coverage and carrier requirements are checked across all supplied policies. Try the lease with `samples/policy_lease_bundle.json` to see statutory workers' compensation decided from the separate WC policy.

## Evaluations

Open **Benchmark** from the Review header, then follow the link to the full tables. The same page contains the runs list, a scorecard and confusion matrix, sortable case results, and a detail panel with links to each recorded review. Select two runs to compare case and verdict changes. The worker runs each trial through the standard review queue, and the page receives progress over SSE.

### Start offline

```sh
docker compose up -d --build
docker compose exec worker python -m reviewer.eval --label "Offline gold baseline" \
  --cases baseline --repeats 3 --model scripted --simulate-reviewer
docker compose exec worker python -m reviewer.eval --label "Rules baseline" \
  --cases baseline --repeats 3 --extractor rules --simulate-reviewer
```

`baseline` selects the six MSA, lease, and DPA pairs. `all` includes the five harder cases. Use comma-separated IDs, such as `msa_rrg,lease_admitted`, to select a subset. The scripted agent plays fixed, grounded tool calls and uses synthetic token usage. The UI labels these runs **PLUMBING CHECK (not a model)**, hides quality scores and excludes them from trends.

### Compare live models and feature switches

Set the chosen provider key in `.env` and recreate the workers so they see it. Use the provider and model ID as `provider:model`. The Model field in the browser uses the same syntax.

```sh
docker compose exec worker python -m reviewer.eval --label "Nemotron baseline" \
  --cases baseline --repeats 3 --simulate-reviewer \
  --model openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free

docker compose exec worker python -m reviewer.eval --label "Nemotron without audit" \
  --cases baseline --repeats 3 --simulate-reviewer --no-audit \
  --model openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free

docker compose exec worker python -m reviewer.eval --label "Gemini baseline" \
  --cases baseline --repeats 3 --simulate-reviewer --model "gemini:$GEMINI_MODEL_ID"
```

Set `GEMINI_MODEL_ID` to the model you want to compare. `--fallbacks` takes comma-separated provider/model entries. Switch planning, self-review, and verification with `--no-plan`, `--no-self-review`, and `--no-verify`. Omit `--simulate-reviewer` to score the findings at a human pause and leave the linked review available for manual answers. `--enqueue` returns once the run is queued.

### Gold labels and regression fixtures

Gold files live in `samples/gold/`. Evaluation runs keep a snapshot of their labels so a correction affects future runs. The drill-down previews changes before **Correct the gold** writes the case file. **Save as regression test** exports a linked trial through the replay workflow to `worker/tests/fixtures/replays/`. Pytest discovers those JSON files.

The DPA cases assume the personal-data condition applies. The lease checks general admitted status because it does not name a state. Verdict accuracy uses exact requirement matches. The matrix counts missed and extra requirements, and the scorecard highlights incorrect passes before false failures. Routing uses the automated gate before a reviewer answers.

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
- [x] Gold set, evaluation runner, and dashboard for model and rules comparisons (0.8.0)
- [x] Independent evaluator, live cross-checks, adjudicated gold labels, report faithfulness, and policy bundles (0.9.0)
- [ ] PDF input
- [ ] Langfuse or LangSmith tracing
- [ ] Day 4: AWS deployment, demo
