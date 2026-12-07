-- Corgi Requirements Review Engine: initial schema
-- Shared by the API (Drizzle mirrors these tables) and the Python worker.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS reviews (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  idempotency_key  text UNIQUE,
  customer_ref     text,
  status           text NOT NULL DEFAULT 'queued'
                   CHECK (status IN ('queued','processing','completed','needs_human','failed')),
  contract_text    text NOT NULL,
  policy           jsonb NOT NULL,          -- structured policy from Corgi's policy system
  prompt_version   text,
  schema_version   text,
  summary          jsonb,                   -- counts of met / not_met / needs_human
  error            text,
  created_at       timestamptz NOT NULL DEFAULT now(),
  updated_at       timestamptz NOT NULL DEFAULT now()
);

-- Postgres-backed job queue (claimed with FOR UPDATE SKIP LOCKED)
CREATE TABLE IF NOT EXISTS jobs (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  review_id     uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  status        text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued','running','done','dead')),
  attempts      int  NOT NULL DEFAULT 0,
  max_attempts  int  NOT NULL DEFAULT 3,
  run_after     timestamptz NOT NULL DEFAULT now(),
  locked_at     timestamptz,
  last_error    text,
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS jobs_claim_idx ON jobs (status, run_after);

-- Requirements extracted from the client contract
CREATE TABLE IF NOT EXISTS requirements (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  review_id      uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  line           text NOT NULL,   -- general_liability, tech_eo, cyber, dno, ...
  kind           text NOT NULL,   -- coverage_limit, additional_insured, carrier_rating, ...
  value          jsonb,           -- e.g. {"amount": 2000000} or {"rating": "A-"}
  source_text    text NOT NULL,   -- exact contract text the requirement came from
  source_anchor  text NOT NULL,   -- section / paragraph reference
  confidence     real NOT NULL
);

-- Policy terms normalized from the structured policy
CREATE TABLE IF NOT EXISTS policy_terms (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  review_id   uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  line        text NOT NULL,
  term        jsonb NOT NULL,
  source_ref  text NOT NULL       -- policy number / form / section
);

-- One finding per requirement: decided by deterministic code, not the LLM
CREATE TABLE IF NOT EXISTS findings (
  id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  review_id         uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  requirement_id    uuid NOT NULL REFERENCES requirements(id) ON DELETE CASCADE,
  status            text NOT NULL CHECK (status IN ('met','not_met','needs_human')),
  reason            text NOT NULL,
  contract_citation text NOT NULL,
  policy_citation   text
);

-- Human corrections; these become eval cases
CREATE TABLE IF NOT EXISTS feedback (
  id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  review_id         uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  finding_id        uuid NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
  corrected_status  text NOT NULL CHECK (corrected_status IN ('met','not_met','needs_human')),
  note              text,
  reviewer          text,
  created_at        timestamptz NOT NULL DEFAULT now()
);
