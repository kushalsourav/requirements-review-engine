# Changelog

Versions follow semver. The running version is in `VERSION`, returned by `GET /health`, shown in the UI header and stamped on every AG-UI `RUN_FINISHED` result.

## 0.11.2 — 2026-12-08

- README rewritten for running locally: install, every `.env` setting that matters, which model does what, and how to add your own contract or policy (file formats, policy fields, bundles).
- `samples/` is mounted into the API container: drop a `.txt` contract or `.json` policy there and refresh the page, no rebuild.

## 0.11.1 — 2026-12-07

- The pipeline stepper (Claim, Parse, Agent, Ground, Compare, Gate) only shows progress; clicking a stage no longer changes the tab or filters the reasoning.
- How it works: the Output port's Thinking panel scrolls inside its box, so the agent and evaluator steps are all reachable.
- Agent prompt: a "not met" from `check_requirements` is about the policy, not an error to fix. On the MSA run Nemotron spent a 32 s step re-sending six items that were already recorded.
- Report prompt: fixes are things the client does ("place this coverage with an insurer admitted in New York"), never "the carrier should become admitted".

## 0.11.0 — 2026-12-07

- **Findings workspace redesigned as tabs:** Overview (insight cards), Findings (verdict and table, the reviewer pause), Reasoning (agent and evaluator side by side) and Client report. No more scrolling through one long page. The page moves to Reasoning when a run starts, to Findings when a reviewer is needed, and to Overview when the final cards arrive, unless you picked a tab yourself. A dot marks a tab with something new, and a live dot shows a run in progress.
- **Reasoning as two chat threads:** each reader has its own scrolling panel that follows the stream unless you scroll up, with a step timeline, chat-style "Thinking… / Thought for Ns" blocks and compact tool cards.
- **Cleaner type and tables:** one sans-serif type scale, no sideways scrolling in the findings table (fixed columns, clamped text), short clause labels (§12.2, ¶5), reviewer pause styled as an action card.
- **Fix:** a floored limit recorded as "other" ("the cyber limit … the greater of $5,000,000 or two times the annual fees") is now checked as a $5M floor (`R4.floor`) and lines up with the rules' reading, instead of showing as two separate rows.

## 0.10.0 — 2026-12-07

- **Insight cards (generative UI).** The worker sends typed cards as an AG-UI `CUSTOM "insights"` event: a draft after the cross-check and the final set after the report. Cards: summary, uncovered limits (total shortfall), one card per limit gap (policy has / required / short by, with a meter), missing coverage, missing endorsements, carrier and notice, needs a reviewer, independent check (readers per finding, misses/extras/conflicts, run health, report check, model fallbacks), reader disagreements, and ask the client (copyable email). Every number is computed by code; disagreements a reviewer settled are dropped from the final set. Cards are kept on `live_eval.insights`, so a reload shows them.
- **Reasoning shown like a chat assistant.** Model reasoning streams under a shimmering "Thinking…" and folds to "Thought for 12s" when the step ends; the model's reply text shows as plain text; tool calls are compact cards. The Reasoning panel opens while a run is live and folds when it ends. Durations use the worker's event time (`ts`), so replays are right too.
- **Far fewer events.** Token deltas are merged into ~250 ms / 400-character chunks (a lease run wrote ~9,500 events, nearly all one-token reasoning rows).
- **Evaluator fallbacks are visible.** When the first evaluator model fails, the card says which model failed and why. The evaluator may share a vendor with the main agent but is never the same model.

## 0.9.2 — 2026-12-07

- Statutory workers' comp is decided by code: no Workers' Comp line on the policy → not met (`R4.statutory`), statutory flag unknown → reviewer under `R4.statutory`. No longer the generic "can't check" `R2.other`.
- Cross-check: when every reader reaches the same outcome and they differ only on the coverage line (e.g. a waiver tied to General Liability vs left general), it is AGREE instead of a conflict. A main reading no other reader backs still goes to a person.
- Agent prompt: "line" is the coverage line (general_liability, umbrella, …), never the clause text. Nemotron spent most of a planning step confused by this on the lease run.

## 0.9.1 — 2026-12-07

- Evaluator runs on OpenRouter (`google/gemma-4-26b-a4b-it:free`) with a fallback chain (`nvidia/nemotron-3.5-super-vl:free`) after Gemini timed out (`ReadTimeout`). Fallbacks skip the main agent's model. `EVAL_FALLBACKS` added.
- Removed benchmarks completely: gold labels, eval runner, `/evals` routes, Evaluation page and benchmark drawer. Migration 0011 drops the eval and gold tables.
- Cross-check: two of three readers agreeing is AGREE; a lone main reading or three different readings still go to the reviewer.
- Reviewer decisions keep the code's check in the reason, so reports say what the policy has.
- Two screens only: Findings and How it works. Findings redesigned: verdict panel with filter counts, Independent check card, findings grouped by status with contract/policy/gap columns, expandable detail, reader cards, client report with copyable email.

## 0.9.0 — 2026-12-07

- Run an independent evaluator in parallel, stream the two readers separately, and compare their grounded requirements with the rules extractor. Route mismatches to the reviewer and preserve one finding per obligation.
- Show matching evidence, shadow verdicts, report faithfulness and clarity, and run health on the Review screen. Keep the full benchmark behind a drawer.
- Capture reviewer adjudications as promotable gold labels. Score evaluator recall, precision, and conflict precision in the benchmark.
- Normalize the limit basis using the quote and support multiple policies, including a separate statutory workers' compensation sample.
- Consolidate benchmark runners, routes, and gold files. Migration 0009 imports earlier trials into the current tables before dropping legacy storage, and labels model call roles for replay.

## 0.8.0 — 2026-12-07

- Added one-file-per-case gold labels, a queued evaluation runner, and recorded review links for each trial.
- Added live evaluation progress, scorecard and confusion matrix, per-case diffs, two-run comparisons, and same-label trends in the Review/Evaluation UI.
- Added gold correction previews and replay-fixture exports. Migration 0008 preserves the earlier 0007 benchmark batches and introduces run-level and trial-level tables.
- Added model profiles and feature switches for comparing the agent, rules, and audit/verify ablations.
- Draft reports strip Markdown fences and use the template when the email is missing.
- Audit retries once and keeps bounded failure diagnostics in the stage log.
- The Gate cell renders second-check results for both new and stored events.
- Grounded carrier licensing clauses recorded as other use the admitted-carrier rule.
- Saved replay fixtures run offline and can include the audit additions and reviewer rounds from finished reviews.

## 0.7.4 — 2026-12-07
From a real lease run: Nemotron looped in step 2, the agent fell back to the rules extractor, which missed 4 of 9 requirements and mislabelled two, and the review still said "completed". A reviewer answer was also wrong and went straight into the report.

**Two model checks around the human review** (neither decides anything)
- **audit** (after compare, before the review pause): one model call lists contract obligations that have no finding. Each goes through the agent's own record tool (fields checked, quote verified word for word, duplicates refused) and is sent to the reviewer as `R1.audit`. Made-up quotes are dropped. `AUDIT=on|off`.
- **verify** (after the reviewer's answers, before summarize): one model call checks each answer against the contract quote and the policy data. Answers it questions come back to the reviewer once ("Second check"), showing their answer, the suggestion and the reason; the reviewer's answer stands. `VERIFY=on|off`.
- Graph: `compare → audit → gate → review → verify → (review once more) → summarize → report`.

**Agent / harness**
- After a repetition is stopped, the same model gets one retry with a nudge ("stop re-checking and make the tool call now") before the fallback chain or the rules take over. `CUSTOM harness.repetition_retry`.
- Agent version `agent-v7` (floor + quote hints from 0.7.3 in the prompt).

**Decisions**
- New review rule **V4**: if the agent failed, only the rules extractor ran and no audit checked its list, the review is `needs_human` ("may have missed requirements"), never `completed`.
- An endorsement on line `any` ("Tenant's insurer shall waive…") is checked against every policy line.

**Rules extractor**
- Rating written before "A.M. Best" ("rated not lower than A-/VIII by A.M. Best", with the size class), "thirty (30) days' notice prior to any cancellation", "licensed in the state" as admitted carrier, statutory cover with no amount as `other`.
- No more carrying the previous sentence's coverage line into endorsements (a lease's additional insured was labelled Workers' Comp): additional insured without a line → general liability, waiver without a line → every policy.
- The cross-check treats an endorsement recorded on a line and on `any` as the same requirement.
- On the sample lease the rules alone now find all 9 requirements.

**UI**: review items say who recorded them ("recorded by the rules extractor: check the line and the wording"); second-check round; audit and verify results on the Compare and Gate cells.

## 0.7.3 — 2026-12-07
Fixes from a real Nemotron run on the enterprise DPA, where two aggregate limits were silently lost and the totals were off.

**Lost requirements**
- A REJECTED reply now names the item (`item 2: REJECTED (tech_eo coverage_limit aggregate $2,000,000)`) and gives the exact words to quote from the section (`The section says "USD 2M annual aggregate": use exactly that`). The model had "fixed" the wrong items and spent 5 calls searching.
- Rejected items that were never recorded are listed in the self-review checklist, and `finish` is refused once while any remain. If the agent still drops them they are in the report's `dropped_rejections`.
- The rules extractor reads `USD 2M` amounts and schedule lines (`Line: USD 2M each claim / USD 2M annual aggregate`), so the cross-check catches what the agent drops.
- The cross-check no longer adds a second item for a section the agent recorded as `other` or flagged with ids.

**Decisions**
- "The greater of $5M or 2× fees" is recorded as a $5M limit marked as a floor. Policy below the floor → not met by code (`R4.floor`); at or above it → a person checks the formula (`R2.floor`).
- "Not a requirement" from a reviewer is now status `dismissed`: shown struck through and left out of the counts (it used to count as met).

**Report agent** (new `report` step after `summarize`, also after a reviewer's answers)
- Writes the outcome in plain language: summary, gaps with what would fix them, what is still open, and a draft email to the client. It gets the final findings and cannot change a verdict; counts come from code.
- Uses the configured model; with no model (or if it fails) a template report is built from the same findings and labelled as such. `REPORT=on|off`. Shown as a card at the top of Findings, stored in `reviews.report`.

**Fixes**
- Migrations are applied once each, tracked in `schema_migrations`. Re-running every file on each start broke once a review was `cancelled` (0004 re-created the status check without it).
- The UI no longer shows "step N · waiting for model…" after a resume.

**Database**: migration `0006_report.sql` (`dismissed` finding status, `reviews.report`).

## 0.7.2 — 2026-12-07
Finishes the agent-loop and harness roadmap before the evaluation work.

**Agent loop** (agent version `agent-v6`)
- PLAN step: the first model call gets no tools and lists every obligation by section; the next call records the plan in one batch (`AGENT_PLAN=on|off`). Plan text is kept in the run summary.
- Self-review checklist is now every requirement kind × every coverage line: for each line recorded *or mentioned in the contract*, which limit bases and endorsements are recorded, then the carrier-level rules. A line the contract mentions with nothing recorded shows `limits NONE`.
- Structured finish: `finish` takes a validated report (`notes`, `sections_with_requirements`, `sections_without_requirements`, `open_questions`), stored in the run summary. Done through the finish tool's schema rather than `response_format`, so the self-review step and the jump-to-end stay in one place.
- A batch sent as a JSON string (seen with Nemotron Nano) is parsed instead of rejected.
- `notice_of_cancellation` without `days` takes the number from the quote ("at least 30 days'").

**Harness**
- Crash resume mid-agent: what the agent recorded is saved to `agent_progress` after every tool call. A retried attempt starts with those requirements (`CUSTOM harness.resumed`) and only adds what's missing, instead of starting the agent over.
- Cancel: `POST /reviews/:id/cancel`. Queued or paused reviews are cancelled at once; a running one stops at the next pipeline stage or model call and ends with `RUN_ERROR` code `cancelled` (never retried, no rules fallback). Cancel button in the UI header.
- Per-model circuit breaker (`circuit_breakers` table, shared by workers): after `BREAKER_FAILURES` (3) failures in a row a model is skipped for `BREAKER_COOLDOWN_S` (300s), then one call is let through. `CUSTOM harness.circuit_open`.
- Cost in dollars per review: OpenRouter prices from its models endpoint (cached per process), free models $0, a cost reported by the provider wins, unknown prices show "unknown" (never guessed). In the run summary, the agent card and the findings header.
- Model call recordings: every request and response goes to `model_calls` (`RECORD_MODEL_CALLS=on|off`), listed by `GET /reviews/:id/model-calls`. `python -m reviewer.replay <review_id>` replays the recorded answers through the real tools, harness and rules and checks the findings match; `--save` turns the run into a test fixture (`tests/fixtures/replays/*.json` run in CI). One fixture recorded through `ChatOpenRouter` is included.

**Database**: migration `0005_harness.sql` (`reviews.cancel_requested`, `cancelled` status for reviews and jobs, `agent_progress`, `circuit_breakers`, `model_calls`).

## 0.7.1 — 2026-12-07
Fixes from a real run (free Nemotron Nano, sample MSA vs the risk-retention-group policy), where 9 of 11 items went to a person and the self-review looped until the timeout.

**Agent**
- `check_requirements` removed from the agent. The model read the policy's NOT_MET results as its own mistakes, tried to "fix" correct items and then flagged them. Comparing with the policy is the code's job only; the prompt now says so. Agent version `agent-v5`.
- `flag_for_human` takes `requirement_ids`; a flag only affects the requirements it names (a flag without ids still covers its section). The prompt limits flags to contract wording a person must interpret.
- Repetition guard: the harness watches the streamed text and reasoning and stops a call when the same sentence comes back 6 times. During self-review it keeps what was recorded and finishes; otherwise the next model in the chain takes over. `CUSTOM harness.repetition`, shown in the Thinking panel.
- `AGENT_MAX_OUTPUT_TOKENS` (default 8000) caps one OpenRouter reply, reasoning included.

**Harness / streaming**
- The inner agent's `RUN_ERROR` is no longer forwarded: the UI showed "attempt failed · queued for another attempt" although the job was not retried. The cause is in `agent.summary.stop_reason`.
- Tokens are counted per model call, so a run that ends on an error no longer shows 0 tokens.

**Carrier checks (domain gaps from the evaluation)**
- A.M. Best financial size class: `"A- VII"` is recorded as `{min_rating: "A-", min_size: "VII"}` and checked against `carrier.am_best_size` (or a size inside `am_best_rating`). No size in the policy data → needs human.
- Admitted state: `admitted_carrier {state: "NY"}` checked against `carrier.admitted_states`. No state list → needs human.
- Risk-retention-group ban: `admitted_carrier {no_rrg: true}` checked against `carrier.risk_retention_group` (or the carrier name). A ban recorded as `other` is also checked by code (`R4.admitted`) instead of going to a person.
- The rules extractor reads the same details. The sample MSA is now 11 requirements: 5 met, 6 not met against the RRG policy; 11 met against the admitted policy.
- Policy schema: optional `carrier.am_best_size`, `carrier.admitted_states`, `carrier.risk_retention_group`. Samples updated.

## 0.7.0 — 2026-12-07
**Decision tree**
- `worker/reviewer/decisions.py`: one ordered set of rules decides every finding, and the rule id is stored (`findings.rule`, shown as a badge). R0 human answer → R1 cross-check → R2 other / flag → R3 confidence → R4 policy checks; review status from V1–V3.
- New requirement kind `other` (statutory cover, tail periods, state requirements): recorded with a plain-words description, always sent to a person.

**Agent**
- Self-review: the first `finish` returns a checklist of every requirement type with counts; the agent records or flags what it missed, then finishes. `AGENT_SELF_REVIEW=on|off`. Agent version `agent-v4`.
- The loop now ends through a `before_model` jump once `finish` succeeds (replaces `return_direct`).

**Human review (pause / resume)**
- New pipeline step `review` after the gate. Findings a person can settle pause the run with LangGraph `interrupt()`; state is kept by a `PostgresSaver` checkpointer (thread = review id). Review status `awaiting_human`, `pending_review` holds the questions.
- `POST /reviews/:id/resume`: validated answers queue a `resume` job; the worker continues with `Command(resume=…)` without re-running the agent.
- Crash resume: a retried job continues from its last finished stage.
- The SSE stream stays open while a resume is queued; a reloaded page replays both runs.
- UI: review panel (met / not met / not a requirement / leave open + note), gate cell shows the pause, rule badges on findings.
- `HUMAN_REVIEW=on|off`.

**Database**: migration `0004_human_review.sql` (`findings.rule`, `jobs.kind`/`payload`, `reviews.pending_review`, `awaiting_human` status). Worker needs `langgraph-checkpoint-postgres`; checkpoint tables are created on start.

## 0.6.0 — 2026-12-07
**Agent loop and harness**
- `record_requirements(items=[...])`: record every requirement in one call. Each item is validated on its own, so one bad item can't fail the batch.
- Short tool replies (`OK #3 tech_eo per_claim $3,000,000`) and a `list_recorded` tool, instead of the full list in every reply.
- Context trimming (`ContextEditingMiddleware` + `ClearToolUsesEdit`): old tool results are cleared once the conversation passes `AGENT_CONTEXT_TRIGGER` tokens (default 6000). The contract is never cleared.
- Model fallback chain (`LLM_FALLBACKS`, e.g. `gemini,openrouter:nvidia/…:free`): when a model fails or runs out of rate-limit retries, the next one takes the same request. Sticky for the rest of the run, announced as `CUSTOM harness.model_fallback`.
- Interrupt-safe: the harness re-raises LangGraph's `GraphBubbleUp` instead of swallowing it (needed for the human-review pause in 0.7.0).
- Per-call model timeout (`AGENT_MODEL_TIMEOUT`, default 120s) → fallback. Fixed: the OpenRouter SDK kept retrying connection errors for minutes when `max_retries=0`; its retries are now off, so a dead endpoint fails over in ~0.2s.
- `finish` ends the loop (`return_direct`): no extra model call after finishing.
- The run is labelled with the model that actually answered, not the one configured first.
- UI: batch calls render as a numbered list; fallback / timeout / rate-limit notices sit at the top of the step they belong to.
- Prompt rewritten around the batch tool. Agent version `agent-v3`.
- Measured on the sample MSA (scripted run): 13 → 4 model calls, ≈15.6k → ≈7.2k input tokens. Trimming only kicks in on longer contracts (the sample stays under the threshold).

**Versioning**: `VERSION`, this changelog, version in `/health`, the UI header and `RUN_FINISHED`.

## 0.5.0 — 2026-12-06
- Agent rebuilt on LangChain `create_agent` with a middleware harness (call limits, visible rate-limit retries, pacing, budget warning, loop blocking, tool errors as messages) and a rules **coverage cross-check**.
- **AG-UI over SSE**: `ag-ui-langgraph` adapter → `agui_events` + Postgres `NOTIFY` → `GET /reviews/:id/stream`. Replay via `Last-Event-ID`, 204 when the run is over. Polling removed.
- OpenRouter through `ChatOpenRouter` (`langchain-openrouter`): reasoning, provider routing, `session_id` per review.
- Lenient tool fields (irrelevant fields ignored), batched `check_requirements`.

## 0.4.0 — 2026-12-06
- First tool-using agent (LangGraph) with a harness: budgets, loop detection, rule fallback. Live Thinking panel.

## 0.3.0 — 2026-12-06
- Chip-style UI with the review engine at the center. OpenRouter and Gemini providers. Detailed worker logs and a full-log drawer.

## 0.2.0 — 2026-12-06
- Single-call LLM extractor with a grounding check, per-stage events, first demo UI, `per_claim` limits, harder samples.

## 0.1.0 — 2026-12-06
- API (Bun, Hono, Drizzle), Postgres job queue (SKIP LOCKED, retries, dead-letter, reaper), LangGraph pipeline, deterministic comparison, confidence gate, rule-based extractor, tests.
