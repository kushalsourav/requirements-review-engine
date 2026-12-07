-- 0007 shipped with one row per trial. Preserve those batches while introducing queued runs.
ALTER TABLE eval_runs RENAME TO eval_trials_legacy;

CREATE TABLE eval_runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  created_at timestamptz NOT NULL DEFAULT now(),
  label text NOT NULL,
  config jsonb NOT NULL,
  status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','completed','failed')),
  started_at timestamptz,
  finished_at timestamptz,
  totals jsonb NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX eval_runs_history_idx ON eval_runs (label, created_at DESC);

CREATE TABLE eval_results (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id uuid NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
  case_id text NOT NULL,
  repeat int NOT NULL CHECK (repeat BETWEEN 1 AND 5),
  review_id uuid UNIQUE REFERENCES reviews(id) ON DELETE SET NULL,
  gold jsonb NOT NULL,
  metrics jsonb,
  diff jsonb,
  error text,
  regression_requested boolean NOT NULL DEFAULT false,
  regression_path text,
  regression_error text,
  UNIQUE (run_id, case_id, repeat)
);

CREATE FUNCTION notify_eval_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('agui_events', json_build_object('review_id','eval-runs','id',0)::text);
  RETURN NEW;
END;
$$;
CREATE TRIGGER eval_run_changes AFTER INSERT OR UPDATE ON eval_runs
  FOR EACH ROW EXECUTE FUNCTION notify_eval_change();
