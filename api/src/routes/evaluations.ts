import { Hono } from "hono";
import { sql } from "../db/client";

export const evaluationRoutes = new Hono();

evaluationRoutes.get("/batches", async (c) => {
  const batches = await sql`
    SELECT batch_id, max(created_at) AS updated_at, count(*)::int AS trials,
           min(engine_version) AS engine_version, min(gold_version) AS gold_version
      FROM eval_trials_legacy
     GROUP BY batch_id
     ORDER BY max(created_at) DESC
     LIMIT 30
  `;
  return c.json(batches);
});

evaluationRoutes.get("/batches/:id", async (c) => {
  const id = c.req.param("id");
  if (!/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(id)) {
    return c.json({ error: "invalid_batch_id" }, 400);
  }
  const trials = await sql`
    SELECT id::text, case_id, profile, trial, configuration, metrics,
           details->>'signature' AS signature, details->>'extractor' AS extractor,
           details->>'error' AS error
      FROM eval_trials_legacy WHERE batch_id = ${id}
     ORDER BY profile, case_id, trial
  `;
  return trials.length ? c.json(trials) : c.json({ error: "not_found" }, 404);
});

evaluationRoutes.get("/trials/:id", async (c) => {
  const id = c.req.param("id");
  if (!/^[1-9]\d{0,18}$/.test(id) || BigInt(id) > 9223372036854775807n) {
    return c.json({ error: "invalid_trial_id" }, 400);
  }
  const [trial] = await sql`SELECT details FROM eval_trials_legacy WHERE id = ${id}`;
  return trial ? c.json(trial.details) : c.json({ error: "not_found" }, 404);
});
