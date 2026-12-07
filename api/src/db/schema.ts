// Drizzle mirror of db/migrations/0001_init.sql
import {
  boolean, pgTable, uuid, text, jsonb, integer, real, timestamp, bigserial } from "drizzle-orm/pg-core";

export const reviews = pgTable("reviews", {
  id: uuid("id").primaryKey().defaultRandom(),
  idempotencyKey: text("idempotency_key").unique(),
  customerRef: text("customer_ref"),
  status: text("status").notNull().default("queued"),
  contractText: text("contract_text").notNull(),
  policy: jsonb("policy").notNull(),
  promptVersion: text("prompt_version"),
  schemaVersion: text("schema_version"),
  summary: jsonb("summary"),
  error: text("error"),
  extractor: text("extractor"),
  pendingReview: jsonb("pending_review"),
  report: jsonb("report"),
  liveEval: jsonb("live_eval"),
  cancelRequested: boolean("cancel_requested").notNull().default(false),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
});

export const jobs = pgTable("jobs", {
  id: uuid("id").primaryKey().defaultRandom(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  status: text("status").notNull().default("queued"),
  attempts: integer("attempts").notNull().default(0),
  maxAttempts: integer("max_attempts").notNull().default(3),
  runAfter: timestamp("run_after", { withTimezone: true }).notNull().defaultNow(),
  lockedAt: timestamp("locked_at", { withTimezone: true }),
  lastError: text("last_error"),
  kind: text("kind").notNull().default("review"),
  payload: jsonb("payload"),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
});

export const requirements = pgTable("requirements", {
  id: uuid("id").primaryKey().defaultRandom(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  line: text("line").notNull(),
  kind: text("kind").notNull(),
  value: jsonb("value"),
  sourceText: text("source_text").notNull(),
  sourceAnchor: text("source_anchor").notNull(),
  confidence: real("confidence").notNull(),
  findingIndex: integer("finding_index"),
});

export const policyTerms = pgTable("policy_terms", {
  id: uuid("id").primaryKey().defaultRandom(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  line: text("line").notNull(),
  term: jsonb("term").notNull(),
  sourceRef: text("source_ref").notNull(),
});

export const findings = pgTable("findings", {
  id: uuid("id").primaryKey().defaultRandom(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  requirementId: uuid("requirement_id").notNull().references(() => requirements.id, { onDelete: "cascade" }),
  status: text("status").notNull(),
  reason: text("reason").notNull(),
  contractCitation: text("contract_citation").notNull(),
  policyCitation: text("policy_citation"),
  actualLabel: text("actual_label"),
  rule: text("rule"),
});

export const feedback = pgTable("feedback", {
  id: uuid("id").primaryKey().defaultRandom(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  findingId: uuid("finding_id").notNull().references(() => findings.id, { onDelete: "cascade" }),
  correctedStatus: text("corrected_status").notNull(),
  note: text("note"),
  reviewer: text("reviewer"),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
});

export const reviewEvents = pgTable("review_events", {
  id: bigserial("id", { mode: "number" }).primaryKey(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  stage: text("stage").notNull(),
  status: text("status").notNull().default("ok"),
  detail: jsonb("detail"),
  durationMs: real("duration_ms"),
  worker: text("worker"),
  at: timestamp("at", { withTimezone: true }).notNull().defaultNow(),
});

export const aguiEvents = pgTable("agui_events", {
  id: bigserial("id", { mode: "number" }).primaryKey(),
  reviewId: uuid("review_id").notNull().references(() => reviews.id, { onDelete: "cascade" }),
  type: text("type").notNull(),
  event: jsonb("event").notNull(),
  at: timestamp("at", { withTimezone: true }).notNull().defaultNow(),
});
