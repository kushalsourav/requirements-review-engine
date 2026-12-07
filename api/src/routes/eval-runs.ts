import { Hono } from "hono";
import { streamSSE } from "hono/streaming";
import { chownSync, readFileSync, readdirSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { resolve, relative, join } from "node:path";
import { z } from "zod";
import { sql } from "../db/client";
import { ensureListening, subscribe } from "../lib/agui-bus";

const samples = resolve(process.env.SAMPLES_DIR ?? join(import.meta.dir, "../../../samples"));
const goldDir = resolve(process.env.GOLD_DIR ?? join(import.meta.dir, "../../../evals/gold"));
const uuid = /^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i;
const caseName = /^[a-z][a-z0-9_]*$/;
const states = ["met", "not_met", "needs_human"] as const;
const modelId = z.string().trim().min(1).max(160).regex(/^[a-zA-Z0-9_./:-]+$/);
const NewRun = z.object({
  label: z.string().trim().min(1).max(100),
  cases: z.union([z.literal("all"), z.array(z.string().regex(caseName)).min(1).max(50)]).default("all"),
  repeats: z.number().int().min(1).max(5).default(3),
  extractor: z.enum(["agent", "rules"]).default("agent"),
  model: modelId.default("scripted"),
  fallbacks: z.array(modelId).max(5).default([]),
  plan: z.boolean().default(true),
  self_review: z.boolean().default(true),
  audit: z.boolean().default(true),
  verify: z.boolean().default(true),
  simulate_reviewer: z.boolean().default(false),
  evaluator_model: modelId.optional(),
  evaluator_enabled: z.boolean().optional(),
});
const Correction = z.object({
  base_status: z.enum(states),
  base_note: z.string().max(1500),
  status: z.enum(states),
  note: z.string().trim().max(1500),
});

type JsonObject = object;
type Gold = {
  id: string;
  contract: string;
  policy: string;
  tags: string[];
  baseline?: boolean;
  review_id?: string;
  contract_text?: string;
  policy_data?: JsonObject;
  expected: { id: string; status: typeof states[number]; note: string; reviewer_answer?: string }[];
  expected_counts: Record<string, number>;
};
async function getGold(id: string): Promise<Gold> {
  if (id.startsWith("auto_")) {
    const [row] = await sql`SELECT document FROM review_gold WHERE status = 'reviewed' AND document->>'id' = ${id}`;
    if (!row) throw Object.assign(new Error("Gold case not found"), { code: "ENOENT" });
    return row.document as Gold;
  }
  return JSON.parse(readFileSync(join(goldDir, id + ".json"), "utf8")) as Gold;
}
async function catalog(): Promise<Gold[]> {
  const files = readdirSync(goldDir).filter((name) => name.endsWith(".json"))
    .map((name) => name.slice(0, -5)).filter((id) => caseName.test(id)).sort();
  const promoted = await sql`SELECT document FROM review_gold WHERE status = 'reviewed' ORDER BY updated_at DESC`;
  return [...await Promise.all(files.map(getGold)), ...promoted.map(({ document }) => document as Gold)];
}
function sample(file: string): string {
  const root = file.startsWith("gold/") ? goldDir : samples;
  const path = resolve(root, root === goldDir ? file.slice(5) : file);
  const local = relative(root, path);
  if (!local || local.startsWith("..")) throw new Error("Invalid sample reference");
  return readFileSync(path, "utf8");
}
const coreFields = sql`id, created_at, label, config, status, started_at, finished_at`;

export const evalRunRoutes = new Hono();

evalRunRoutes.get("/cases", async (c) => c.json((await catalog()).map(({ id, contract, policy, tags, baseline, expected_counts }) =>
  ({ id, contract, policy, tags, baseline, expected_counts }))));

evalRunRoutes.get("/stream", async (c) => {
  await ensureListening();
  return streamSSE(c, async (stream) => {
    let changed = true;
    let wake: (() => void) | undefined;
    const unsubscribe = subscribe("eval-runs", () => { changed = true; wake?.(); });
    stream.onAbort(() => { unsubscribe(); wake?.(); });
    try {
      while (!stream.aborted) {
        if (changed) {
          changed = false;
          await stream.writeSSE({ event: "change", data: "{}" });
        }
        await new Promise<void>((done) => {
          const timer = setTimeout(done, 5_000);
          wake = () => { clearTimeout(timer); done(); };
          if (changed || stream.aborted) wake();
        });
        wake = undefined;
        if (!changed && !stream.aborted) await stream.write(": keep-alive\n\n");
      }
    } finally {
      unsubscribe();
    }
  });
});

evalRunRoutes.get("/", async (c) => c.json(await sql`
  SELECT ${coreFields}, totals - 'cases' AS totals FROM eval_runs ORDER BY created_at DESC LIMIT 100
`));

evalRunRoutes.post("/", async (c) => {
  const parsed = NewRun.safeParse(await c.req.json().catch(() => null));
  if (!parsed.success) return c.json({ error: "invalid_run", details: parsed.error.flatten() }, 400);
  const selected = parsed.data.cases;
  const available = await catalog();
  const wanted = new Set(selected === "all" ? available.map((g) => g.id) : selected);
  const cases = available.filter((g) => wanted.has(g.id));
  if (!cases.length || cases.length !== wanted.size) return c.json({ error: "unknown_case" }, 400);

  const config = { ...parsed.data, cases: cases.map((g) => g.id) };
  const fixtures = cases.map((gold) => ({
    gold, contract: gold.contract_text ?? sample(gold.contract), policy: gold.policy_data ?? JSON.parse(sample(gold.policy)),
  }));
  const run = await sql.begin(async (tx) => {
    const [created] = await tx`INSERT INTO eval_runs (label, config, totals)
      VALUES (${config.label}, ${JSON.stringify(config)}::jsonb,
              ${JSON.stringify({ trial_count: cases.length * config.repeats, completed: 0, cases: [] })}::jsonb)
      RETURNING id, created_at, label, config, status, started_at, finished_at`;
    for (const { gold, contract, policy } of fixtures) {
      for (let repeat = 1; repeat <= config.repeats; repeat++) {
        const [review] = await tx`INSERT INTO reviews (contract_text, policy, customer_ref)
          VALUES (${contract}, ${JSON.stringify(policy)}::jsonb, 'evaluation') RETURNING id`;
        await tx`INSERT INTO eval_results (run_id, case_id, repeat, review_id, gold)
          VALUES (${created.id}, ${gold.id}, ${repeat}, ${review.id}, ${JSON.stringify(gold)}::jsonb)`;
        await tx`INSERT INTO jobs (review_id) VALUES (${review.id})`;
      }
    }
    return created;
  });
  return c.json(run, 202);
});

evalRunRoutes.get("/:id", async (c) => {
  const id = c.req.param("id");
  if (!uuid.test(id)) return c.json({ error: "not_found" }, 404);
  const [run] = await sql`SELECT ${coreFields}, totals FROM eval_runs WHERE id = ${id}`;
  if (!run) return c.json({ error: "not_found" }, 404);
  const history = await sql`
    SELECT id, created_at, totals - 'cases' AS totals FROM eval_runs
    WHERE label = ${run.label} AND status = 'completed'
      AND NOT (config->>'extractor' = 'agent' AND config->>'model' = 'scripted') AND config->>'legacy' IS NULL
    ORDER BY created_at DESC LIMIT 10
  `;
  const [previous] = await sql`
    SELECT id, totals - 'cases' AS totals FROM eval_runs
    WHERE label = ${run.label} AND created_at < ${run.created_at} AND status = 'completed'
      AND NOT (config->>'extractor' = 'agent' AND config->>'model' = 'scripted') AND config->>'legacy' IS NULL
    ORDER BY created_at DESC LIMIT 1
  `;
  return c.json({ ...run, history, previous: previous ?? null });
});

evalRunRoutes.get("/:id/cases/:case_id", async (c) => {
  const id = c.req.param("id");
  const name = c.req.param("case_id");
  if (!uuid.test(id) || !caseName.test(name)) return c.json({ error: "not_found" }, 404);
  const rows = await sql`SELECT t.id, t.repeat, t.review_id, t.metrics, t.diff, t.error, t.gold, t.legacy, r.status AS review_status,
           t.regression_requested, t.regression_path, t.regression_error
      FROM eval_results t LEFT JOIN reviews r ON r.id = t.review_id
      WHERE t.run_id = ${id} AND t.case_id = ${name} ORDER BY t.repeat`;
  if (!rows.length) return c.json({ error: "not_found" }, 404);
  const gold = rows[0].gold;
  if (rows.every((r) => r.legacy)) return c.json({ legacy: true, case_id: name, repeats: rows });
  let current = null;
  try { current = await getGold(name); }
  catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
  return c.json({ gold, current, repeats: rows.map(({ gold, ...run }) => run) });
});

evalRunRoutes.post("/:id/cases/:case_id/regressions/:repeat", async (c) => {
  const { id, case_id: name, repeat } = c.req.param();
  if (!uuid.test(id) || !caseName.test(name) || !/^[1-5]$/.test(repeat)) return c.json({ error: "not_found" }, 404);
  const [trial] = await sql`
    UPDATE eval_results t SET regression_requested = true, regression_error = null
     WHERE run_id = ${id} AND case_id = ${name} AND repeat = ${Number(repeat)}
       AND metrics IS NOT NULL AND review_id IS NOT NULL
    RETURNING regression_path
  `;
  if (!trial) return c.json({ error: "trial_has_no_results" }, 409);
  return c.json({ queued: !trial.regression_path, path: trial.regression_path }, trial.regression_path ? 200 : 202);
});

evalRunRoutes.patch("/:id/cases/:case_id/gold/:item_id", async (c) => {
  const { id, case_id: name, item_id: itemId } = c.req.param();
  if (!uuid.test(id) || !caseName.test(name)) return c.json({ error: "not_found" }, 404);
  const parsed = Correction.safeParse(await c.req.json().catch(() => null));
  if (!parsed.success) return c.json({ error: "invalid_correction" }, 400);
  const [trial] = await sql`SELECT 1 FROM eval_results WHERE run_id = ${id} AND case_id = ${name} LIMIT 1`;
  if (!trial) return c.json({ error: "not_found" }, 404);
  const gold = await getGold(name);
  const item = gold.expected.find((row) => row.id === itemId);
  if (!item) return c.json({ error: "gold_item_not_found" }, 404);
  const { base_status, base_note, status, note } = parsed.data;
  if (item.status !== base_status || item.note !== base_note) return c.json({ error: "gold_changed", item }, 409);

  item.status = status;
  item.note = note;
  if (status === "needs_human") item.reviewer_answer = "needs_human";
  else delete item.reviewer_answer;
  gold.expected_counts = Object.fromEntries(states.map((key) => [key, gold.expected.filter((r) => r.status === key).length]));
  if (gold.review_id) {
    const [stored] = await sql`UPDATE review_gold SET document = ${JSON.stringify(gold)}::jsonb,
      file_synced = false, updated_at = now()
      WHERE review_id = ${gold.review_id} AND EXISTS (
        SELECT 1 FROM jsonb_array_elements(document->'expected') prior
        WHERE prior->>'id' = ${itemId} AND prior->>'status' = ${base_status} AND prior->>'note' = ${base_note}
      ) RETURNING review_id`;
    return stored ? c.json({ item, expected_counts: gold.expected_counts }) : c.json({ error: "gold_changed" }, 409);
  }
  const path = join(goldDir, name + ".json");
  const draft = path + "." + crypto.randomUUID() + ".tmp";
  try {
    const stat = statSync(path);
    writeFileSync(draft, JSON.stringify(gold, null, 2) + "\n", { flag: "wx", mode: stat.mode & 0o777 });
    if (process.getuid?.() === 0) chownSync(draft, stat.uid, stat.gid);
    renameSync(draft, path);
  } catch (error) {
    try { unlinkSync(draft); } catch (e) { if ((e as NodeJS.ErrnoException).code !== "ENOENT") throw e; }
    throw error;
  }
  return c.json({ item, expected_counts: gold.expected_counts });
});
