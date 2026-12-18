-- Until now one page with five mentions blocked the whole site, also on big forums where
-- rules and news mention it. Sites that had worked normally before get a second look
-- under the new rules (guard.abuse_reason, crawler._quarantine). Sites blocked at their
-- first page stay blocked.
CREATE TEMP TABLE second_look ON COMMIT DROP AS
    SELECT id FROM sites WHERE status = 'quarantined' AND last_up IS NOT NULL;
UPDATE urls SET state = 'pending', attempts = 0, last_error = NULL, next_attempt_at = '-infinity'
    WHERE site_id IN (SELECT id FROM second_look) AND state = 'failed' AND last_error = 'quarantined';
UPDATE sites s SET status = 'up', fail_streak = 0, lease_token = NULL, allowed_at = now(),
       ready_at = CASE WHEN EXISTS (SELECT 1 FROM urls u WHERE u.site_id = s.id AND u.state = 'pending') THEN now() END
    WHERE id IN (SELECT id FROM second_look);
