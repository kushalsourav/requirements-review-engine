-- v0.7.0: decision rules, human-review pause and resume jobs (idempotent: runs on every API start)

-- Which rule of the decision tree produced each finding (R0.human, R1.cross_check, R2.other, R4.limit, ...)
ALTER TABLE findings ADD COLUMN IF NOT EXISTS rule text;

-- A job either runs a review ('review') or continues a paused one with the reviewer's answers ('resume')
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'review';
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS payload jsonb;
ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_kind_check;
ALTER TABLE jobs ADD CONSTRAINT jobs_kind_check CHECK (kind IN ('review', 'resume'));

-- A review can wait for a person between the gate and the summary
ALTER TABLE reviews DROP CONSTRAINT IF EXISTS reviews_status_check;
ALTER TABLE reviews ADD CONSTRAINT reviews_status_check
  CHECK (status IN ('queued', 'processing', 'awaiting_human', 'completed', 'needs_human', 'failed', 'cancelled'));  -- full set: see 0005

-- What the paused run asked the reviewer (items + flags), so the UI can show it after a reload
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS pending_review jsonb;
