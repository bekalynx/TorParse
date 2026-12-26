-- docker compose exec -T db psql -X -v ON_ERROR_STOP=1 -U torparse < scripts/archive_report.sql
-- Count the latest parsed version per URL before applying pilot filters.
BEGIN READ ONLY;
SET LOCAL statement_timeout = '5min';
WITH latest AS (
    SELECT DISTINCT ON (url_id) url_id, blob_sha, relevance, lang, text_len, flags, status
    FROM pages
    ORDER BY url_id, last_seen DESC, id DESC
), pilot AS (
    SELECT u.site_id, p.blob_sha, p.text_len, coalesce(p.lang, 'unknown') AS lang,
           CASE p.relevance WHEN 2 THEN 'target' WHEN 1 THEN 'mention' ELSE 'other' END AS category
    FROM latest p
    JOIN urls u ON u.id = p.url_id
    JOIN sites s ON s.id = u.site_id
    JOIN blobs b ON b.sha256 = p.blob_sha
    WHERE s.status <> 'quarantined' AND s.clone_of IS NULL AND b.thinned_at IS NULL
      AND p.status = 200 AND p.text_len >= 300
      AND NOT (p.flags && ARRAY['challenge', 'needs_js'])
)
SELECT coalesce(category, 'ALL') AS category, coalesce(lang, 'ALL') AS lang,
       count(DISTINCT site_id) AS sites, count(*) AS urls,
       count(DISTINCT blob_sha) AS distinct_bodies, sum(text_len) AS characters
FROM pilot
GROUP BY ROLLUP(category, lang)
ORDER BY category NULLS FIRST, lang NULLS FIRST;
COMMIT;
