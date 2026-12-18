-- Raw page deleted to save space; everything extracted from it is kept.
ALTER TABLE blobs ADD COLUMN thinned_at timestamptz;
-- "What happened in the last hour" without scanning the log.
CREATE INDEX fetches_time ON fetches USING brin (fetched_at);
-- When the daily jobs last ran (see maintain.py).
CREATE TABLE jobs (name text PRIMARY KEY, last_run timestamptz NOT NULL);
