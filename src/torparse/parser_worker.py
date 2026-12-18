"""Parse worker processes: queue -> blob -> parse -> database."""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import time

import psycopg

from . import follow
from .blobs import BlobStore
from .frontier import clean
from .parse import VERSION, Page, host_of, parse
from .targets import Matcher

log = logging.getLogger(__name__)

LEASE_S = 300
PARSE_LIMIT_S = 60
MAX_ATTEMPTS = 3


class TooSlow(Exception):
    pass


def claim(conn: psycopg.Connection, lease_s: float = LEASE_S) -> tuple | None:
    """Lease one page version. Counted first, so a page that kills its parser is given up."""
    return conn.execute(
        "UPDATE parse_queue SET attempts = attempts + 1, ready_at = now() + make_interval(secs => %s)"
        " WHERE (url_id, blob_sha) = (SELECT url_id, blob_sha FROM parse_queue"
        "   WHERE ready_at <= now() AND attempts < %s ORDER BY ready_at LIMIT 1 FOR UPDATE SKIP LOCKED)"
        " RETURNING url_id, blob_sha, base_url, content_type, attempts, status", (lease_s, MAX_ATTEMPTS)).fetchone()


def save(conn: psycopg.Connection, url_id: int, sha: bytes, attempts: int, p: Page,
         relevance: int | None = None, hits: list[str] | None = None) -> bool:
    """Write the result and remove the queue row, atomically. False if the lease was lost."""
    with conn.transaction():
        # Deleting first locks the row; first/last_seen may have grown since the claim.
        q = conn.execute(
            "DELETE FROM parse_queue WHERE url_id = %s AND blob_sha = %s AND attempts = %s"
            " RETURNING base_url, content_type, status, first_seen, last_seen", (url_id, sha, attempts)).fetchone()
        if q is None:
            return False
        page_id = conn.execute(
            "INSERT INTO pages AS p (url_id, blob_sha, base_url, content_type, status, first_seen, last_seen,"
            " parser_version, title, description, generator, lang, text_len, text_simhash, layout_simhash,"
            " links_internal, flags, relevance, target_hits) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
            " ON CONFLICT (url_id, blob_sha) DO UPDATE SET"
            " first_seen = LEAST(p.first_seen, EXCLUDED.first_seen),"
            " last_seen = GREATEST(p.last_seen, EXCLUDED.last_seen), status = EXCLUDED.status,"
            " parser_version = EXCLUDED.parser_version, title = EXCLUDED.title,"
            " description = EXCLUDED.description, generator = EXCLUDED.generator, lang = EXCLUDED.lang,"
            " text_len = EXCLUDED.text_len, text_simhash = EXCLUDED.text_simhash,"
            " layout_simhash = EXCLUDED.layout_simhash, links_internal = EXCLUDED.links_internal,"
            " flags = EXCLUDED.flags, relevance = EXCLUDED.relevance, target_hits = EXCLUDED.target_hits RETURNING id",
            (url_id, sha, *q, VERSION, clean(p.title), clean(p.description), clean(p.generator), p.lang,
             len(p.text), p.text_simhash, p.layout_simhash, len(p.internal), p.flags, relevance, clean(hits or []))).fetchone()[0]
        conn.execute("DELETE FROM page_links WHERE page_id = %s", (page_id,))
        conn.execute("DELETE FROM page_entities WHERE page_id = %s", (page_id,))
        if p.external:
            conn.execute(
                "INSERT INTO page_links (page_id, url, host) SELECT %s, * FROM unnest(%s::text[], %s::text[])",
                (page_id, p.external, [host_of(u) for u in p.external]))
        if p.entities:
            kinds, values = [k for k, _ in p.entities], [v for _, v in p.entities]
            # p.entities is sorted, so parallel workers insert in the same order (no deadlocks).
            conn.execute("INSERT INTO entities (kind, value) SELECT * FROM unnest(%s::text[], %s::text[])"
                         " ON CONFLICT DO NOTHING", (kinds, values))
            conn.execute(
                "INSERT INTO page_entities (page_id, entity_id) SELECT %s, e.id FROM entities e"
                " JOIN unnest(%s::text[], %s::text[]) t(k, v) ON (e.kind, e.value) = (t.k, t.v)",
                (page_id, kinds, values))
    return True


def step(conn: psycopg.Connection, blobs: BlobStore, matcher: Matcher | None = None) -> bool:
    """Parse one page. False if there was nothing to do."""
    job = claim(conn)
    if job is None:
        return False
    url_id, sha, base_url, content_type, attempts, status = job
    matcher = matcher or Matcher.load(conn)
    try:
        signal.alarm(PARSE_LIMIT_S)
        try:
            page = parse(blobs.get(sha), base_url, content_type)
            relevance, hits = matcher.page(page, base_url)
        finally:
            signal.alarm(0)
        if (status or 200) < 400 and "challenge" not in page.flags:
            follow.update_site(conn, url_id, sha, page, relevance)
            follow.follow_links(conn, url_id, page, matcher)
        save(conn, url_id, sha, attempts, page, relevance, hits)
    except psycopg.OperationalError:
        raise
    except Exception as e:
        log.exception("cannot parse %s (attempt %d)", base_url, attempts)
        conn.execute("UPDATE parse_queue SET error = %s, ready_at = now() + interval '1 minute'"
                     " WHERE url_id = %s AND blob_sha = %s AND attempts = %s",
                     (clean(f"{type(e).__name__}: {e}"[:300]), url_id, sha, attempts))
    return True


def _too_slow(*_: object) -> None:
    raise TooSlow(f"more than {PARSE_LIMIT_S} s")


def work(database_url: str, blob_dir: str, stop: mp.synchronize.Event, until_empty: bool) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGALRM, _too_slow)
    blobs, parent = BlobStore(blob_dir), os.getppid()

    def stopping() -> bool:
        return stop.is_set() or os.getppid() != parent  # never outlive a killed parent
    while not stopping():
        try:
            with psycopg.connect(database_url, autocommit=True) as conn:
                loaded = float("-inf")
                while not stopping():
                    if time.monotonic() - loaded > 30:  # notice changed targets
                        matcher, loaded = Matcher.load(conn), time.monotonic()
                    if not step(conn, blobs, matcher):
                        if until_empty:
                            return
                        stop.wait(1)
        except psycopg.OperationalError as e:
            log.error("database unavailable: %s", e)
            stop.wait(2)


def run(database_url: str, blob_dir: str, workers: int, until_empty: bool = False) -> None:
    """Keep `workers` processes parsing until stopped; replace any that crash."""
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    def start() -> mp.Process:
        p = ctx.Process(target=work, args=(database_url, blob_dir, stop, until_empty), daemon=True)
        p.start()
        return p
    procs = [start() for _ in range(workers)]
    while any(p.is_alive() for p in procs) or not (until_empty or stop.is_set()):
        for i, p in enumerate(procs):
            if not p.is_alive() and p.exitcode and not stop.is_set():
                log.error("parse worker died (exit code %s), replacing it", p.exitcode)
                procs[i] = start()
        time.sleep(0.2)


def requeue(conn: psycopg.Connection, everything: bool = False) -> int:
    """Queue pages for parsing again, after the parser has improved."""
    return conn.execute(
        "INSERT INTO parse_queue (url_id, blob_sha, base_url, content_type, status, first_seen, last_seen)"
        " SELECT url_id, blob_sha, base_url, content_type, status, pages.first_seen, last_seen FROM pages"
        " JOIN blobs b ON b.sha256 = blob_sha AND b.thinned_at IS NULL WHERE %s OR parser_version < %s"
        " ON CONFLICT (url_id, blob_sha) DO UPDATE SET attempts = 0, ready_at = '-infinity', error = NULL",
        (everything, VERSION)).rowcount
