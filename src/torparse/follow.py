"""From a parsed page to new work: relevance, clone detection and link following.

Each step commits by itself and can safely run twice, so a crash in between only
means the page is processed again.
"""
from __future__ import annotations

import psycopg

from .frontier import MATCHED_LINK, enqueue_args
from .parse import Page
from .targets import STRONG, Matcher
from .urls import onion_of, origin, worth_following

# A site keeps the deepest tier while this share of its pages is about the target.
FOCUS_SHARE, FOCUS_MIN_PAGES = 0.15, 40

# Two home pages are clones if their structure is the same and their text is close
# (shops often shuffle "featured products", so the text is rarely identical).
CLONE_LAYOUT_BITS, CLONE_TEXT_BITS, CLONE_MIN_TEXT = 3, 16, 500


def update_site(conn: psycopg.Connection, url_id: int, sha: bytes, page: Page, relevance: int | None) -> None:
    site_id, known, home = conn.execute(
        "SELECT s.id, s.relevance, u.url = ANY (ARRAY['http://' || s.host || '/', 'https://' || s.host || '/'])"
        " FROM urls u JOIN sites s ON s.id = u.site_id WHERE u.id = %s", (url_id,)).fetchone()
    if relevance is not None and (known is None or relevance > known):
        with conn.transaction():
            if known is not None:
                # The site may now be crawled deeper: look at the links of its known pages
                # again. Queue rows before the site row, the same order as record_fetch().
                conn.execute(
                    "INSERT INTO parse_queue (url_id, blob_sha, base_url, content_type, status, first_seen, last_seen)"
                    " SELECT p.url_id, p.blob_sha, p.base_url, p.content_type, p.status, p.first_seen, p.last_seen"
                    " FROM pages p JOIN urls u ON u.id = p.url_id JOIN blobs b ON b.sha256 = p.blob_sha"
                    " WHERE b.thinned_at IS NULL AND u.site_id = %s AND (p.url_id, p.blob_sha) <> (%s, %s) ORDER BY 1, 2"
                    " ON CONFLICT (url_id, blob_sha) DO UPDATE SET attempts = 0, ready_at = '-infinity'",
                    (site_id, url_id, sha))
            conn.execute("UPDATE sites SET relevance = GREATEST(relevance, %s) WHERE id = %s", (relevance, site_id))
    if known == STRONG and sha[0] % 8 == 0:  # no need to count after every page
        update_focus(conn, site_id)
    if home and len(page.text) >= CLONE_MIN_TEXT and not page.flags:
        _find_clones(conn, site_id, page)


def update_focus(conn: psycopg.Connection, site_id: int) -> None:
    pages, strong = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE p.relevance = 2) FROM pages p JOIN urls u ON u.id = p.url_id"
        " WHERE u.site_id = %s", (site_id,)).fetchone()
    off = pages >= FOCUS_MIN_PAGES and strong < pages * FOCUS_SHARE
    conn.execute("UPDATE sites SET off_focus = %s WHERE id = %s AND off_focus <> %s", (off, site_id, off))


def _find_clones(conn: psycopg.Connection, site_id: int, page: Page) -> None:
    conn.execute("UPDATE sites SET home_text = %s, home_layout = %s WHERE id = %s",
                 (page.text_simhash, page.layout_simhash, site_id))
    group = [r[0] for r in conn.execute(
        "SELECT id FROM sites WHERE clone_of IS NULL AND status IN ('up', 'new')"
        " AND bit_count((home_layout # %s)::bit(64)) <= %s AND bit_count((home_text # %s)::bit(64)) <= %s ORDER BY id",
        (page.layout_simhash, CLONE_LAYOUT_BITS, page.text_simhash, CLONE_TEXT_BITS))]
    for other in group[1:]:  # the first one found stays the original
        conn.execute("UPDATE sites SET clone_of = %s WHERE id = %s", (group[0], other))


def follow_links(conn: psycopg.Connection, url_id: int, page: Page, matcher: Matcher) -> int:
    """Queue the page's links; the database applies each site's limits."""
    depth, host = conn.execute("SELECT u.depth, s.host FROM urls u JOIN sites s ON s.id = u.site_id"
                               " WHERE u.id = %s", (url_id,)).fetchone()
    links: dict[str, tuple[int, int]] = {}

    def add(url: str, d: int) -> None:
        if url not in links and worth_following(url):
            links[url] = (d, MATCHED_LINK if matcher.link(url, page.anchors.get(url, "")) else 0)
    for url in page.internal:
        add(url, depth + 1)
    for url in page.external:
        if onion_of(url):
            add(origin(url) + "/", 0)
            add(url, 1)
    for kind, value in page.entities:
        if kind == "onion" and value != host:
            add(f"http://{value}/", 0)
    if not links:
        return 0
    return conn.execute(
        "SELECT enqueue(%s::text[], %s::text[], %s::text[], %s::smallint[], %s::smallint[], %s, %s)",
        (*enqueue_args(links), "link", url_id)).fetchone()[0]
