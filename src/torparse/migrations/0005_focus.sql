-- A site can contain a relevant page without being about the target: spam farms list
-- every city, eSIM shops every country. Such sites lose the deepest tier.
ALTER TABLE sites ADD COLUMN off_focus boolean NOT NULL DEFAULT false;
DROP INDEX sites_ready;
ALTER TABLE sites DROP COLUMN tier;
ALTER TABLE sites ADD COLUMN tier smallint NOT NULL GENERATED ALWAYS AS (
    CASE WHEN clone_of IS NOT NULL OR relevance = 0 THEN 1
         WHEN relevance = 2 AND NOT off_focus THEN 3 ELSE 2 END) STORED;
CREATE INDEX sites_ready ON sites (tier, ready_at) WHERE ready_at IS NOT NULL;
CREATE INDEX urls_site ON urls (site_id);
