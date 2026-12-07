-- v0.7.3: a reviewer can dismiss an item ("not a requirement"); a written report per review (idempotent)
ALTER TABLE findings DROP CONSTRAINT IF EXISTS findings_status_check;
ALTER TABLE findings ADD CONSTRAINT findings_status_check CHECK (status IN ('met', 'not_met', 'needs_human', 'dismissed'));

-- Plain-language summary written by the report agent after the code has decided (it changes no verdict)
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS report jsonb;
