-- Same pilot selection as scripts/archive_report.sql. Select latest before filtering.
CREATE VIEW snapshot_pages AS
WITH latest AS (
    SELECT DISTINCT ON (url_id) id, url_id, blob_sha, first_seen, last_seen, content_type,
           parser_version, lang, relevance, text_len, status, flags
    FROM pages ORDER BY url_id, last_seen DESC, id DESC
)
SELECT p.id AS page_id, p.url_id, u.site_id, encode(p.blob_sha,'hex') AS sha256,
       p.first_seen, p.last_seen, p.content_type, p.parser_version, p.lang,
       p.relevance, p.text_len
FROM latest p JOIN urls u ON u.id = p.url_id JOIN sites s ON s.id = u.site_id
JOIN blobs b ON b.sha256 = p.blob_sha
WHERE s.status <> 'quarantined' AND s.clone_of IS NULL AND b.thinned_at IS NULL
  AND p.status = 200 AND p.text_len >= 300 AND NOT (p.flags && ARRAY['challenge','needs_js']);
