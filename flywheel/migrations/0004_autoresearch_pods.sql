-- Add explicit parent_id and pod_id columns on attempts for exact pod-scoped
-- active-work collision tracking without brittle strategy substring matching.
-- All changes are additive/optional: existing attempt rows preserve NULL values.
-- Run once on an existing v3 D1 database before deploying:
--   npx wrangler d1 execute apin-flywheel --remote --yes --file=./migrations/0004_autoresearch_pods.sql

ALTER TABLE attempts ADD COLUMN parent_id TEXT;
ALTER TABLE attempts ADD COLUMN pod_id TEXT;
CREATE INDEX IF NOT EXISTS idx_attempts_parent_working ON attempts (arena, outcome, parent_id);
