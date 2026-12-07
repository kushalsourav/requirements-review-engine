import { Hono } from "hono";
import { logger } from "hono/logger";
import { readFileSync, existsSync, readdirSync } from "node:fs";
import { join, basename } from "node:path";
import { sql } from "./db/client";
import { evalRunRoutes } from "./routes/eval-runs";
import { evaluationRoutes } from "./routes/evaluations";
import { reviewRoutes } from "./routes/reviews";

const app = new Hono();
app.use("*", logger());

const PUBLIC_DIR = process.env.PUBLIC_DIR ?? join(import.meta.dir, "../public");
const VERSION_FILE = process.env.VERSION_FILE ?? join(import.meta.dir, "../../VERSION");
const VERSION = existsSync(VERSION_FILE) ? readFileSync(VERSION_FILE, "utf8").trim() : "dev";
const SAMPLES_DIR = process.env.SAMPLES_DIR ?? join(import.meta.dir, "../../samples");

// Demo UI: input → live backend pipeline → findings
app.get("/", (c) => c.html(readFileSync(join(PUBLIC_DIR, "index.html"), "utf8")));

app.get("/evaluations", (c) => c.html(readFileSync(join(PUBLIC_DIR, "index.html"), "utf8")));
app.route("/api/evaluations", evaluationRoutes);
app.route("/evals", evalRunRoutes);

app.get("/health", async (c) => {
  await sql`select 1`;
  return c.json({ ok: true, version: VERSION });
});

app.get("/api", (c) =>
  c.json({
    endpoints: [
      "POST /reviews",
      "GET /reviews/:id",
      "GET /reviews/:id/events?after=<id>",
      "POST /reviews/:id/feedback",
      "GET /samples",
      "GET /samples/:file",
      "GET /health",
      "POST /evals",
      "GET /evals",
      "GET /evals/stream",
      "GET /evals/:id",
      "GET /evals/:id/cases/:case_id",
      "GET /api/evaluations/batches",
      "GET /api/evaluations/batches/:id",
      "GET /api/evaluations/trials/:id",
    ],
  }),
);

// Sample contracts and policies for the demo
app.get("/samples", (c) => c.json(readdirSync(SAMPLES_DIR).filter((f) => /\.(txt|json)$/.test(f)).sort()));
app.get("/samples/:file", (c) => {
  const file = basename(c.req.param("file")); // no path traversal
  const path = join(SAMPLES_DIR, file);
  if (!/\.(txt|json)$/.test(file) || !existsSync(path)) return c.json({ error: "not_found" }, 404);
  return c.text(readFileSync(path, "utf8"));
});

app.route("/reviews", reviewRoutes);

app.notFound((c) => c.json({ error: "not_found", see: "GET /api" }, 404));
app.onError((err, c) => {
  console.error(err);
  return c.json({ error: "internal_error" }, 500);
});

const port = Number(process.env.PORT ?? 3000);
console.log(`review-api v${VERSION} listening on :${port}  (UI: http://localhost:${port}/)`);

export default { port, fetch: app.fetch };
