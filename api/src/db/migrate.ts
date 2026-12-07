// Applies each .sql file in db/migrations once, in name order, recorded in schema_migrations.
// (Until v0.7.2 every file ran on every start; that broke once a later file widened a CHECK that an
// earlier file re-created. The files stay idempotent, so the first run on an old database is safe.)
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { sql } from "./client";

const dir = process.env.MIGRATIONS_DIR ?? join(import.meta.dir, "../../../db/migrations");

await sql`create table if not exists schema_migrations (name text primary key, applied_at timestamptz not null default now())`;
const done = new Set((await sql`select name from schema_migrations`).map((r) => r.name as string));

for (const file of readdirSync(dir).filter((f) => f.endsWith(".sql")).sort()) {
  if (done.has(file)) continue;
  await sql.begin(async (tx) => {
    await tx.unsafe(readFileSync(join(dir, file), "utf8"));
    await tx`insert into schema_migrations (name) values (${file})`;
  });
  console.log(`applied ${file}`);
}
await sql.end();
