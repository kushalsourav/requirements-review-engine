-- AG-UI event log: every event of every review run, in order.
-- The worker inserts and NOTIFYs; the API streams them to the browser over SSE
-- (and replays from Last-Event-ID on reconnect).
CREATE TABLE IF NOT EXISTS agui_events (
  id         bigserial PRIMARY KEY,
  review_id  uuid NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
  type       text NOT NULL,
  event      jsonb NOT NULL,
  at         timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS agui_events_review_idx ON agui_events (review_id, id);
