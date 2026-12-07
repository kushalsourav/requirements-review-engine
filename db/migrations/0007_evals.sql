CREATE TABLE IF NOT EXISTS eval_runs (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  batch_id      uuid NOT NULL,
  case_id       text NOT NULL,
  profile       text NOT NULL,
  trial         integer NOT NULL CHECK (trial > 0),
  engine_version text NOT NULL,
  gold_version  text NOT NULL,
  configuration jsonb NOT NULL,
  metrics       jsonb,
  details       jsonb NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (batch_id, case_id, profile, trial)
);
