-- Clean-slate reset for apin Flywheel D1 database.
-- Drops all tables/views created by schema.sql and Wrangler migration tracking.
DROP TABLE IF EXISTS model_bench_evals;
DROP TABLE IF EXISTS model_bench_campaigns;
DROP TABLE IF EXISTS attempts;
DROP TABLE IF EXISTS note_links;
DROP TABLE IF EXISTS notes;
DROP TABLE IF EXISTS verification_attempts;
DROP TABLE IF EXISTS verify_leases;
DROP TABLE IF EXISTS verify_queue;
DROP TABLE IF EXISTS claims;
DROP TABLE IF EXISTS submission_parents;
DROP TABLE IF EXISTS rate_limits;
DROP TABLE IF EXISTS api_keys;
DROP TABLE IF EXISTS sources;
DROP TABLE IF EXISTS view_stats;
DROP TABLE IF EXISTS flywheel_counters;
DROP TABLE IF EXISTS submissions;
DROP TABLE IF EXISTS d1_migrations;
