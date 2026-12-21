"""Pinned sites: the few big ones worth crawling first and far beyond the normal limits.

The rule counts pages about the target, because a share alone is misleading: a big forum
can hold thousands of such pages and still be mostly about something else.
"""
from __future__ import annotations

import logging
from typing import Literal

import psycopg

log = logging.getLogger(__name__)
MIN_TARGET_PAGES, MIN_SHARE = 500, 0.10
KEEP_SHARE = 0.05   # released only below this, so that a site does not flip back and forth
MAX_AUTO = 10       # a full pinned site takes about 2.6 GB

_COUNTS = ("SELECT u.site_id, count(DISTINCT p.url_id) AS pages,"
           " count(DISTINCT p.url_id) FILTER (WHERE p.relevance = 2) AS strong"
           " FROM pages p JOIN urls u ON u.id = p.url_id GROUP BY 1")


def requeue_site(conn: psycopg.Connection, site_id: int, skip: tuple[int, bytes] = (0, b"")) -> int:
    """Parse a site's stored pages again, to follow links its old limits skipped.

    Lock order: call it before touching the site row, the same order as record_fetch().
    """
    return conn.execute(
        "INSERT INTO parse_queue (url_id, blob_sha, base_url, content_type, status, first_seen, last_seen)"
        " SELECT p.url_id, p.blob_sha, p.base_url, p.content_type, p.status, p.first_seen, p.last_seen"
        " FROM pages p JOIN urls u ON u.id = p.url_id JOIN blobs b ON b.sha256 = p.blob_sha"
        " WHERE b.thinned_at IS NULL AND u.site_id = %s AND (p.url_id, p.blob_sha) <> (%s, %s) ORDER BY 1, 2"
        " ON CONFLICT (url_id, blob_sha) DO UPDATE SET attempts = 0, ready_at = '-infinity'",
        (site_id, *skip)).rowcount


def set_pin(conn: psycopg.Connection, site_id: int, pin: Literal["auto", "on", "off"] | None) -> int:
    """Change a pin; returns how many stored pages will be parsed again."""
    with conn.transaction():
        before = conn.execute("SELECT tier FROM sites WHERE id = %s", (site_id,)).fetchone()[0]
        n = requeue_site(conn, site_id) if pin in ("auto", "on") and before != 4 else 0
        conn.execute("UPDATE sites SET pin = %s WHERE id = %s", (pin, site_id))
    return n


def apply_rule(conn: psycopg.Connection) -> None:
    """Pin and release sites by the rule. What a person decided ('on', 'off') is left alone."""
    kept = 0
    for site_id, clone, status, pages, strong in conn.execute(
            f"SELECT s.id, s.clone_of IS NOT NULL, s.status, COALESCE(c.pages, 0), COALESCE(c.strong, 0)"
            f" FROM sites s LEFT JOIN ({_COUNTS}) c ON c.site_id = s.id WHERE s.pin = 'auto' ORDER BY s.id").fetchall():
        if clone or status == "quarantined" or strong < KEEP_SHARE * pages or not strong:
            set_pin(conn, site_id, None)
            log.info("site %d is no longer pinned: %d of %d pages about the target", site_id, strong, pages)
        else:
            kept += 1
    for site_id, pages, strong in conn.execute(
            f"SELECT s.id, c.pages, c.strong FROM sites s JOIN ({_COUNTS}) c ON c.site_id = s.id"
            " WHERE s.pin IS NULL AND s.clone_of IS NULL AND s.status = 'up'"
            " AND c.strong >= %s AND c.strong >= %s * c.pages ORDER BY c.strong DESC, s.id LIMIT %s",
            (MIN_TARGET_PAGES, MIN_SHARE, max(MAX_AUTO - kept, 0))).fetchall():
        set_pin(conn, site_id, "auto")
        log.info("site %d pinned: %d of %d pages about the target", site_id, strong, pages)


def pinned(conn: psycopg.Connection) -> list[tuple]:
    """(id, pin, target pages, pages, known URLs, title) of every site with a pin setting."""
    return conn.execute(
        f"SELECT s.id, s.pin, COALESCE(c.strong, 0), COALESCE(c.pages, 0), s.url_count,"
        " (SELECT h.title FROM pages h JOIN urls hu ON hu.id = h.url_id WHERE hu.site_id = s.id AND hu.depth = 0"
        "  AND h.title IS NOT NULL ORDER BY h.last_seen DESC LIMIT 1)"
        f" FROM sites s LEFT JOIN ({_COUNTS}) c ON c.site_id = s.id WHERE s.pin IS NOT NULL"
        " ORDER BY s.pin = 'off', 3 DESC, 1").fetchall()
