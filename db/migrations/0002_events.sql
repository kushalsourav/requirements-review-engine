-- Per-stage pipeline events: an audit trail of every review, and what the demo UI animates.
CREATE TABLE IF NOT EXISTS review_events (
  id           bigserial PRIMARY KEY,
  review_id    uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  stage        text NOT NULL,      -- received, queued, claimed, parse, extract, ground, compare, gate, summarize, persisted, failed
  status       text NOT NULL DEFAULT 'ok' CHECK (status IN ('ok','warn','error','skipped')),
  detail       jsonb,
  duration_ms  real,
  worker       text,
  at           timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS review_events_review_idx ON review_events (review_id, id);

ALTER TABLE reviews ADD COLUMN IF NOT EXISTS extractor text;
