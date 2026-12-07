-- v0.7.2: cancel, mid-agent crash resume, circuit breaker, model call recordings (idempotent)

-- Cancel: a running review is asked to stop; queued / paused ones are cancelled at once
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS cancel_requested boolean NOT NULL DEFAULT false;
ALTER TABLE reviews DROP CONSTRAINT IF EXISTS reviews_status_check;
ALTER TABLE reviews ADD CONSTRAINT reviews_status_check
  CHECK (status IN ('queued', 'processing', 'awaiting_human', 'completed', 'needs_human', 'failed', 'cancelled'));
ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_status_check;
ALTER TABLE jobs ADD CONSTRAINT jobs_status_check CHECK (status IN ('queued', 'running', 'done', 'dead', 'cancelled'));

-- What the agent recorded so far, saved after every tool call: a retried attempt continues from here
CREATE TABLE IF NOT EXISTS agent_progress (
  review_id  uuid PRIMARY KEY REFERENCES reviews(id) ON DELETE CASCADE,
  state      jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Per-model circuit breaker, shared by all workers
CREATE TABLE IF NOT EXISTS circuit_breakers (
  model      text PRIMARY KEY,
  failures   int NOT NULL DEFAULT 0,
  open_until timestamptz,
  last_error text,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Every model request and response, so any run can be replayed exactly (and become a test case)
CREATE TABLE IF NOT EXISTS model_calls (
  id         bigserial PRIMARY KEY,
  review_id  uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  attempt    int NOT NULL,
  step       int NOT NULL,
  model      text,
  planning   boolean NOT NULL DEFAULT false,
  ms         int,
  request    jsonb NOT NULL,
  response   jsonb NOT NULL,
  at         timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS model_calls_review_idx ON model_calls (review_id, attempt, step);
