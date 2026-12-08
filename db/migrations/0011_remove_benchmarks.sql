-- v0.9.1: the gold-set benchmarks are removed. Live evaluation (reviews.live_eval, model_calls.role)
-- stays. Reviewer corrections stay in feedback.
DROP TABLE IF EXISTS review_gold;
DROP TABLE IF EXISTS eval_results;
DROP TABLE IF EXISTS eval_runs;
DROP TABLE IF EXISTS eval_trials_legacy;
DROP TABLE IF EXISTS eval_trials;
