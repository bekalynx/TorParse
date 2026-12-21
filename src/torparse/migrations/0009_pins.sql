-- Big sites with many pages about the target reached their URL limit, after which
-- enqueue() adds nothing: new threads on the best forums were never seen. Such sites
-- are pinned by a rule (pins.py) or by hand and get their own tier.
-- 'auto' = by the rule, 'on' / 'off' = decided by a person, NULL = not pinned.
INSERT INTO tiers VALUES (4, 10, 100000, 50000, '1 day', '1 day');
ALTER TABLE sites ADD COLUMN pin text CHECK (pin IN ('auto', 'on', 'off'));
DROP INDEX sites_ready;
ALTER TABLE sites DROP COLUMN tier;
ALTER TABLE sites ADD COLUMN tier smallint NOT NULL GENERATED ALWAYS AS (
    CASE WHEN COALESCE(pin, 'off') <> 'off' THEN 4
         WHEN clone_of IS NOT NULL OR relevance = 0 THEN 1
         WHEN relevance = 2 AND NOT off_focus THEN 3 ELSE 2 END) STORED;
CREATE INDEX sites_ready ON sites (tier, ready_at) WHERE ready_at IS NOT NULL;
