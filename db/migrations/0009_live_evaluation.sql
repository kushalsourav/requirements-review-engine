ALTER TABLE reviews ADD COLUMN live_eval jsonb;
ALTER TABLE requirements ADD COLUMN finding_index integer;
ALTER TABLE model_calls ADD COLUMN role text NOT NULL DEFAULT 'main'
  CHECK (role IN ('main','evaluator','audit','verify','report','judge'));
CREATE INDEX model_calls_review_role_idx ON model_calls (review_id, role, attempt, step);

CREATE TABLE review_gold (
  review_id uuid PRIMARY KEY REFERENCES reviews(id) ON DELETE CASCADE,
  status text NOT NULL CHECK (status IN ('unreviewed','reviewed')),
  document jsonb NOT NULL,
  file_synced boolean NOT NULL DEFAULT false,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Import each legacy profile as a run. Keep the original trial ID, version, metrics and
-- details because those old trials had no review IDs or per-item gold snapshots.
ALTER TABLE eval_results DROP CONSTRAINT eval_results_repeat_check;
ALTER TABLE eval_results ADD CONSTRAINT eval_results_repeat_check CHECK (repeat > 0);
ALTER TABLE eval_results ADD COLUMN legacy jsonb;

CREATE TEMP TABLE imported_eval_runs ON COMMIT DROP AS
SELECT batch_id, profile, gen_random_uuid() AS run_id, min(created_at) AS started,
       max(created_at) AS finished, count(*) AS trials, count(*) FILTER (WHERE metrics IS NULL) AS errors,
       max(trial) AS repeats, array_agg(DISTINCT replace(case_id,'-','_')) AS cases,
       (array_agg(configuration ORDER BY id))[1] AS config
  FROM eval_trials_legacy GROUP BY batch_id, profile;

INSERT INTO eval_runs (id, created_at, label, config, status, started_at, finished_at, totals)
SELECT run_id, started, profile || ' · imported', config || jsonb_build_object(
         'cases', cases, 'repeats', repeats, 'legacy_batch_id', batch_id, 'legacy', true),
       CASE WHEN errors = trials THEN 'failed' ELSE 'completed' END, started, finished,
       jsonb_build_object('trial_count', trials, 'completed', trials, 'failed', errors, 'cases', '[]'::jsonb)
  FROM imported_eval_runs;

INSERT INTO eval_results (run_id, case_id, repeat, gold, legacy, error)
SELECT p.run_id, replace(t.case_id,'-','_'), t.trial, '{}'::jsonb,
       jsonb_build_object('id', t.id, 'batch_id', t.batch_id, 'case_id', t.case_id,
                          'profile', t.profile, 'engine_version', t.engine_version,
                          'gold_version', t.gold_version, 'configuration', t.configuration,
                          'metrics', t.metrics, 'details', t.details, 'created_at', t.created_at),
       CASE WHEN t.metrics IS NULL THEN t.details->>'error' END
  FROM eval_trials_legacy t JOIN imported_eval_runs p USING (batch_id, profile);

-- Fail the transaction, rather than drop the old table, if any legacy trial was skipped.
DO $$
BEGIN
  IF (SELECT count(*) FROM eval_trials_legacy) <> (SELECT count(*) FROM eval_results WHERE legacy IS NOT NULL) THEN
    RAISE EXCEPTION 'Legacy evaluation import count did not match';
  END IF;
END
$$;
DROP TABLE eval_trials_legacy;
