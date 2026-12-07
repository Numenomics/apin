-- Upgrade existing Flywheel v3 D1 databases whose model_bench_campaigns table
-- predates budget_tier and continuation_turns.
-- Run once on an existing v3 D1 database before deploying:
--   npx wrangler d1 execute apin-flywheel --remote --yes --file=./migrations/0002_model_bench_budget_tier.sql

ALTER TABLE model_bench_campaigns ADD COLUMN budget_tier TEXT;
ALTER TABLE model_bench_campaigns ADD COLUMN continuation_turns INTEGER NOT NULL DEFAULT 1;
