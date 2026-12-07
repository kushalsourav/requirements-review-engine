import { Hono } from "hono";
import { streamSSE } from "hono/streaming";
import { ensureListening, subscribe } from "../lib/agui-bus";
import { and, asc, eq, gt, sql as sqlTag } from "drizzle-orm";
import { db, sql } from "../db/client";
import { reviews, jobs, requirements, findings, feedback, aguiEvents } from "../db/schema";
import { CreateReviewSchema, FeedbackSchema, ResumeSchema } from "../lib/validation";

export const reviewRoutes = new Hono();

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

// POST /reviews — create a review and enqueue it. Idempotent via the Idempotency-Key header.
reviewRoutes.post("/", async (c) => {
  const body = await c.req.json().catch(() => null);
  const parsed = CreateReviewSchema.safeParse(body);
  if (!parsed.success) {
    return c.json({ error: "invalid_request", details: parsed.error.flatten() }, 400);
  }
  const key = c.req.header("Idempotency-Key") ?? null;

  if (key) {
    const existing = await db.query.reviews.findFirst({ where: eq(reviews.idempotencyKey, key) });
    if (existing) return c.json({ id: existing.id, status: existing.status, idempotent_replay: true }, 200);
  }

  try {
    const created = await db.transaction(async (tx) => {
      const [review] = await tx
        .insert(reviews)
        .values({
          idempotencyKey: key,
          customerRef: parsed.data.customer_ref,
          contractText: parsed.data.contract_text,
          policy: parsed.data.policy,
        })
        .returning({ id: reviews.id, status: reviews.status });
      await tx.insert(jobs).values({ reviewId: review.id });
      return review;
    });
    return c.json(created, 202);
  } catch (err: any) {
    // Two concurrent requests with the same key: the unique index makes one lose; return the winner.
    if (key && err?.code === "23505") {
      const existing = await db.query.reviews.findFirst({ where: eq(reviews.idempotencyKey, key) });
      if (existing) return c.json({ id: existing.id, status: existing.status, idempotent_replay: true }, 200);
    }
    throw err;
  }
});

// GET /reviews/:id — status, summary, requirements and findings with citations
reviewRoutes.get("/:id", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);

  const review = await db.query.reviews.findFirst({ where: eq(reviews.id, id) });
  if (!review) return c.json({ error: "not_found" }, 404);

  const reqs = await db.select().from(requirements).where(eq(requirements.reviewId, id)).orderBy(asc(requirements.findingIndex));
  const [goldCase] = await sql`SELECT status, document->>'id' AS id FROM review_gold WHERE review_id = ${id}`;
  const crosscheck = (review.liveEval as { items?: { requirement_index: number }[] } | null)?.items ?? [];
  const readings = new Map(crosscheck.map((item) => [item.requirement_index, item]));
  const finds = await db.select().from(findings).where(eq(findings.reviewId, id));
  const byReq = new Map(finds.map((f) => [f.requirementId, f]));

  return c.json({
    id: review.id,
    customer_ref: review.customerRef,
    status: review.status,
    summary: review.summary,
    error: review.error,
    prompt_version: review.promptVersion,
    extractor: review.extractor,
    schema_version: review.schemaVersion,
    created_at: review.createdAt,
    pending_review: review.status === "awaiting_human" ? review.pendingReview : null,
    report: review.report ?? null,
    live_eval: review.liveEval ?? null,
    gold_case: goldCase ?? null,
    cancel_requested: review.cancelRequested,
    findings: reqs.map((r) => {
      const f = byReq.get(r.id);
      return {
        finding_id: f?.id ?? null,
        requirement_index: r.findingIndex,
        actual_label: f?.actualLabel ?? null,
        gap: f?.status === "not_met" || f?.status === "needs_human" ? f.reason : null,
        crosscheck: r.findingIndex == null ? null : readings.get(r.findingIndex) ?? null,
        line: r.line,
        kind: r.kind,
        required: r.value,
        status: f?.status ?? null,
        rule: f?.rule ?? null,
        reason: f?.reason ?? null,
        confidence: r.confidence,
        contract_citation: { anchor: r.sourceAnchor, text: r.sourceText },
        policy_citation: f?.policyCitation ?? null,
      };
    }),
  });
});

// POST /reviews/:id/resume — answer a review paused for a person; the worker continues from its checkpoint.
// Only answers for items the run asked about are accepted. 409 if the review isn't waiting.
reviewRoutes.post("/:id/resume", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const parsed = ResumeSchema.safeParse(await c.req.json().catch(() => null));
  if (!parsed.success) return c.json({ error: "invalid_request", details: parsed.error.flatten() }, 400);

  const result = await db.transaction(async (tx) => {
    // the row lock makes a double-submit queue one resume job, not two
    const [review] = await tx.execute(
      sqlTag`select status, pending_review from reviews where id = ${id} for update`,
    ) as any[];
    if (!review) return { code: 404 as const, body: { error: "not_found" } };
    if (review.status !== "awaiting_human")
      return { code: 409 as const, body: { error: "not_awaiting_human", status: review.status } };
    const items = (review.pending_review?.items ?? []) as { index: number; readings?: Record<string, unknown> }[];
    const asked = new Map(items.map((item) => [item.index, item]));
    const unknown = parsed.data.answers.filter((a) => !asked.has(a.index)
      || (a.reading && !asked.get(a.index)?.readings?.[a.reading])).map((a) => a.index);
    if (unknown.length) return { code: 400 as const, body: { error: "unknown_items", indexes: unknown } };
    await tx.insert(jobs).values({ reviewId: id, kind: "resume", payload: parsed.data });
    await tx.update(reviews).set({ status: "queued", updatedAt: new Date() }).where(eq(reviews.id, id));
    return { code: 202 as const, body: { id, status: "queued", answers: parsed.data.answers.length } };
  });
  return c.json(result.body, result.code);
});

// Promote an adjudicated candidate into the benchmark catalog.
reviewRoutes.post("/:id/gold/promote", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const [gold] = await sql`UPDATE review_gold
    SET status = 'reviewed', document = jsonb_set(document, '{status}', '"reviewed"'::jsonb),
        updated_at = now(), file_synced = false
    WHERE review_id = ${id}
    RETURNING status, document->>'id' AS id`;
  return gold ? c.json(gold) : c.json({ error: "no_gold_candidate" }, 404);
});

// POST /reviews/:id/cancel — stop a review.
// Queued or paused for a person: cancelled at once (and the stream gets RUN_ERROR code "cancelled").
// Running: the worker is asked to stop; it checks before every pipeline stage and every model call,
// then ends the run with RUN_ERROR code "cancelled". Finished reviews can't be cancelled (409).
reviewRoutes.post("/:id/cancel", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const result = await sql.begin(async (tx) => {
    const [r] = await tx`select status from reviews where id = ${id} for update`;
    if (!r) return { code: 404 as const, body: { error: "not_found" } };
    if (["completed", "needs_human", "failed", "cancelled"].includes(r.status))
      return { code: 409 as const, body: { error: "already_finished", status: r.status } };
    if (r.status === "processing") {
      await tx`update reviews set cancel_requested = true, updated_at = now() where id = ${id}`;
      return { code: 202 as const, body: { id, status: "cancelling" } };
    }
    // queued (incl. a queued retry or resume) or awaiting_human: nothing is running, cancel now
    await tx`update jobs set status = 'cancelled', locked_at = null where review_id = ${id} and status = 'queued'`;
    await tx`update reviews set status = 'cancelled', cancel_requested = true, error = 'cancelled by user',
               pending_review = null, updated_at = now() where id = ${id}`;
    const ev = { type: "RUN_ERROR", message: "cancelled by user", code: "cancelled", timestamp: Date.now() };
    const [row] = await tx`insert into agui_events (review_id, type, event) values (${id}, 'RUN_ERROR', ${JSON.stringify(ev)}::jsonb) returning id`;
    await tx`select pg_notify('agui_events', ${JSON.stringify({ review_id: id, id: Number(row.id) })})`;
    return { code: 200 as const, body: { id, status: "cancelled" } };
  });
  return c.json(result.body, result.code);
});

// GET /reviews/:id/model-calls — every recorded model request/response (replay with python -m reviewer.replay <id>)
reviewRoutes.get("/:id/model-calls", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const full = c.req.query("full") === "1";
  const rows = full
    ? await sql`select attempt, step, role, model, planning, ms, request, response, at from model_calls where review_id = ${id} order by attempt, step`
    : await sql`select attempt, step, role, model, planning, ms, response, at from model_calls where review_id = ${id} order by attempt, step`;
  return c.json(rows);
});

// POST /reviews/:id/feedback — a human corrects a finding; stored for the eval set
reviewRoutes.post("/:id/feedback", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const parsed = FeedbackSchema.safeParse(await c.req.json().catch(() => null));
  if (!parsed.success) return c.json({ error: "invalid_request", details: parsed.error.flatten() }, 400);

  const finding = await db.query.findings.findFirst({
    where: and(eq(findings.id, parsed.data.finding_id), eq(findings.reviewId, id)),
  });
  if (!finding) return c.json({ error: "finding_not_found" }, 404);

  const [row] = await db
    .insert(feedback)
    .values({
      reviewId: id,
      findingId: finding.id,
      correctedStatus: parsed.data.corrected_status,
      note: parsed.data.note,
      reviewer: parsed.data.reviewer,
    })
    .returning();
  return c.json({ id: row.id, original_status: finding.status, corrected_status: row.correctedStatus }, 201);
});

// GET /reviews/:id/events?after=<id> — the stored AG-UI events as JSON (audit / debugging)
reviewRoutes.get("/:id/events", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const after = Number(c.req.query("after") ?? 0) || 0;
  const rows = await db
    .select()
    .from(aguiEvents)
    .where(and(eq(aguiEvents.reviewId, id), gt(aguiEvents.id, after)))
    .orderBy(asc(aguiEvents.id));
  return c.json(rows.map((r) => ({ id: r.id, ...(r.event as object) })));
});

const isTerminal = (e: any) =>
  e?.type === "RUN_FINISHED" || (e?.type === "RUN_ERROR" && (e?.code === "dead" || e?.code === "cancelled"));

// GET /reviews/:id/stream — AG-UI events over Server-Sent Events.
// Replays stored events after Last-Event-ID (or ?after), then pushes new ones as the worker
// NOTIFYs them. Closes after RUN_FINISHED or a final RUN_ERROR; answers 204 when there is
// nothing left, which tells EventSource to stop reconnecting.
reviewRoutes.get("/:id/stream", async (c) => {
  const id = c.req.param("id");
  if (!UUID_RE.test(id)) return c.json({ error: "not_found" }, 404);
  const review = await db.query.reviews.findFirst({ where: eq(reviews.id, id) });
  if (!review) return c.json({ error: "not_found" }, 404);
  const after = Number(c.req.header("Last-Event-ID") ?? c.req.query("after") ?? 0) || 0;

  const [lastTerminal] = await sql`
    select id from agui_events where review_id = ${id}
      and (type = 'RUN_FINISHED' or (type = 'RUN_ERROR' and event->>'code' in ('dead', 'cancelled')))
    order by id desc limit 1`;
  // Nothing more will come only when the review is settled (or waiting for a person) and the
  // client has seen the last run's end. A queued resume means a new run is coming: keep the stream open.
  const settled = ["completed", "needs_human", "failed", "awaiting_human", "cancelled"].includes(review.status);
  if (settled && lastTerminal && Number(lastTerminal.id) <= after) return c.body(null, 204);

  await ensureListening();
  return streamSSE(c, async (stream) => {
    let last = after;
    let done = false;
    let chain: Promise<void> = Promise.resolve();
    const flush = async () => {
      if (done) return;
      const rows = await sql`
        select id, event from agui_events where review_id = ${id} and id > ${last} order by id`;
      for (const r of rows) {
        await stream.writeSSE({ id: String(r.id), data: JSON.stringify(r.event) });
        last = Number(r.id);
        if (isTerminal(r.event)) done = true;
      }
    };
    const kick = () => {
      chain = chain.then(flush).catch((err) => console.error("sse flush", err));
    };
    const unsubscribe = subscribe(id, kick);
    stream.onAbort(() => {
      done = true;
      unsubscribe();
    });
    kick();
    let idle = 0;
    while (!done) {
      await stream.sleep(1000);
      if (++idle % 5 === 0) await stream.write(": keep-alive\n\n");
    }
    await chain;
    unsubscribe();
  });
});
