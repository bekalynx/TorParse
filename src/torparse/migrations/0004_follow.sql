-- What we are looking for (see targets.py). Empty = everything is equally interesting.
CREATE TABLE targets (word text PRIMARY KEY, added_at timestamptz NOT NULL DEFAULT now());

-- How deep to crawl a site. 3 = about the target, 2 = mentions it or not known yet,
-- 1 = unrelated (or a clone of a site that is already crawled). Edit freely.
CREATE TABLE tiers (
    tier             smallint PRIMARY KEY,
    max_depth        smallint NOT NULL,
    max_urls         integer NOT NULL,
    max_per_template integer NOT NULL,   -- e.g. /product/{n} or /search?
    revisit_home     interval NOT NULL,
    revisit_depth1   interval
);
INSERT INTO tiers VALUES (3, 8, 20000, 3000, '1 day', '4 days'),
                         (2, 3, 1000, 200, '3 days', '14 days'),
                         (1, 1, 30, 15, '14 days', NULL);

ALTER TABLE sites
    ADD COLUMN relevance    smallint,                 -- NULL unknown, 0 none, 1 mention, 2 strong
    ADD COLUMN clone_of     bigint REFERENCES sites (id),
    ADD COLUMN tier         smallint NOT NULL GENERATED ALWAYS AS (
        CASE WHEN clone_of IS NOT NULL OR relevance = 0 THEN 1 WHEN relevance = 2 THEN 3 ELSE 2 END) STORED,
    ADD COLUMN url_count    integer NOT NULL DEFAULT 0,
    ADD COLUMN home_text    bigint,
    ADD COLUMN home_layout  bigint;
UPDATE sites SET url_count = (SELECT count(*) FROM urls WHERE site_id = sites.id);
DROP INDEX sites_ready;
CREATE INDEX sites_ready ON sites (tier, ready_at) WHERE ready_at IS NOT NULL;

ALTER TABLE urls ADD COLUMN done_at timestamptz;
UPDATE urls SET done_at = (SELECT max(fetched_at) FROM fetches WHERE url_id = urls.id) WHERE state = 'done';
CREATE INDEX urls_revisit ON urls (depth, done_at) WHERE state = 'done' AND depth <= 1;

ALTER TABLE pages ADD COLUMN relevance smallint, ADD COLUMN target_hits text[];

CREATE TABLE url_templates (
    site_id  bigint NOT NULL REFERENCES sites (id),
    template text NOT NULL,
    n        integer NOT NULL,
    PRIMARY KEY (site_id, template)
);

-- Add URLs to the frontier within the limits of each site's tier; returns how many
-- were new. Lock order (new sites by host, then sites by id, then everything that
-- belongs to those sites) is the same for every caller, so calls cannot deadlock.
-- Call it in a transaction that holds no site lock. Priority 5+ ignores max_depth.
CREATE FUNCTION enqueue(p_urls text[], p_hosts text[], p_templates text[], p_depths smallint[],
                        p_priorities smallint[], p_source text, p_parent bigint) RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    ids bigint[];
    added integer;
BEGIN
    INSERT INTO sites (host)
        SELECT h FROM (SELECT DISTINCT unnest(p_hosts) AS h) t
        WHERE NOT EXISTS (SELECT 1 FROM sites WHERE host = h) ORDER BY h
        ON CONFLICT DO NOTHING;
    -- Only lock sites that get something new: popular sites are linked from everywhere.
    SELECT array_agg(DISTINCT s.id) INTO ids
        FROM unnest(p_urls, p_hosts) t(url, host) JOIN sites s ON s.host = t.host
        WHERE s.status <> 'quarantined' AND NOT EXISTS (SELECT 1 FROM urls u WHERE u.url = t.url);
    IF ids IS NULL THEN RETURN 0; END IF;
    PERFORM 1 FROM sites WHERE id = ANY (ids) ORDER BY id FOR NO KEY UPDATE;

    WITH fresh AS (
        SELECT DISTINCT ON (t.url) s.id AS site_id, s.url_count, r.max_depth, r.max_urls, r.max_per_template, t.*
        FROM unnest(p_urls, p_hosts, p_templates, p_depths, p_priorities) WITH ORDINALITY
             t(url, host, template, depth, priority, n)
        JOIN sites s ON s.host = t.host JOIN tiers r ON r.tier = s.tier
        WHERE s.id = ANY (ids) AND s.status <> 'quarantined'
          AND (t.depth <= r.max_depth OR t.priority >= 5)
          AND NOT EXISTS (SELECT 1 FROM urls u WHERE u.url = t.url)
        ORDER BY t.url, t.priority DESC, t.depth
    ), by_template AS (
        SELECT f.*, COALESCE(c.n, 0) + row_number() OVER (
                   PARTITION BY f.site_id, f.template ORDER BY f.priority DESC, f.n) AS template_n
        FROM fresh f LEFT JOIN url_templates c ON c.site_id = f.site_id AND c.template = f.template
    ), by_site AS (
        SELECT *, url_count + row_number() OVER (PARTITION BY site_id ORDER BY priority DESC, n) AS site_n
        FROM by_template WHERE template_n <= max_per_template
    ), ins AS (
        INSERT INTO urls (site_id, url, depth, priority, source, parent_id)
        SELECT site_id, url, depth, priority, p_source, p_parent FROM by_site WHERE site_n <= max_urls
        ORDER BY site_id, n
        ON CONFLICT (url) DO NOTHING RETURNING site_id, url
    ), templates AS (
        INSERT INTO url_templates AS c (site_id, template, n)
        SELECT b.site_id, b.template, count(*) FROM ins JOIN by_site b USING (url) GROUP BY 1, 2
        ON CONFLICT (site_id, template) DO UPDATE SET n = c.n + EXCLUDED.n
    ), upd AS (
        UPDATE sites s SET url_count = s.url_count + i.n,
            -- Leased sites are left alone: releasing the lease recomputes ready_at.
            ready_at = CASE WHEN s.lease_token IS NULL THEN LEAST(s.ready_at, s.allowed_at) ELSE s.ready_at END
        FROM (SELECT site_id, count(*) AS n FROM ins GROUP BY 1) i WHERE s.id = i.site_id
    )
    SELECT count(*) INTO added FROM ins;
    RETURN added;
END $$;
