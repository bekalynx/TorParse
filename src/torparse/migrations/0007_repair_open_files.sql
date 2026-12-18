-- The crawler ran out of open files on 2026-12-17 and blamed the sites. Give every
-- site that was hit a fresh start. The log rows stay: ignore fetches with the error
-- '%Too many open files%' in any analysis of when sites were up.
CREATE TEMP TABLE hit ON COMMIT DROP AS
    SELECT DISTINCT s.id FROM fetches f JOIN urls u ON u.id = f.url_id JOIN sites s ON s.id = u.site_id
    WHERE f.error LIKE '%Too many open files%' AND s.status <> 'quarantined';
UPDATE urls SET state = 'pending', attempts = 0, last_error = NULL, next_attempt_at = '-infinity'
    WHERE site_id IN (SELECT id FROM hit)
      AND (state = 'pending' OR (state = 'failed' AND last_error LIKE '%Too many open files%'));
UPDATE sites s SET fail_streak = 0, allowed_at = now(), lease_token = NULL,
       status = CASE WHEN last_up IS NULL THEN 'new' ELSE 'up' END,
       ready_at = CASE WHEN EXISTS (SELECT 1 FROM urls u WHERE u.site_id = s.id AND u.state = 'pending') THEN now() END
    WHERE id IN (SELECT id FROM hit);
