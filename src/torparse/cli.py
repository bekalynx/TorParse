"""Command line entry point (grows milestone by milestone)."""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
from typing import Annotated

import psycopg
import typer

from . import __version__, budget, db, discover, frontier, parser_worker, pins
from . import maintain as maintenance
from .blobs import BlobStore
from .crawler import Crawler, Limits
from .settings import load
from .targets import expand
from .torpool import TorPool

app = typer.Typer(no_args_is_help=True, help="TorParse collector")


@app.command()
def version() -> None:
    typer.echo(__version__)


@app.command()
def check() -> None:
    """Verify PostgreSQL and every Tor proxy are reachable."""
    s = load()
    ok = True
    try:
        with psycopg.connect(s.database_url, connect_timeout=5) as conn:
            v = conn.execute("select version()").fetchone()[0].split(",")[0]
        typer.echo(f"[ok]   database: {v}")
    except Exception as e:  # noqa: BLE001
        ok = False
        typer.echo(f"[FAIL] database: {e}")
    pool = TorPool(s.proxies)
    asyncio.run(pool.probe_all())
    for i in pool.instances:
        ok &= i.healthy
        typer.echo(f"[ok]   tor {i.proxy}: reaches onion sites" if i.healthy
                   else f"[FAIL] tor {i.proxy}: cannot reach onion sites")
    raise typer.Exit(0 if ok else 1)


@app.command()
def migrate() -> None:
    """Create or upgrade the database schema."""
    with psycopg.connect(load().database_url) as conn:
        applied = db.migrate(conn)
        if password := os.getenv("SNAPSHOT_PASSWORD"):
            db.provision_reader(conn, password)
    typer.echo(f"applied: {', '.join(applied) or 'nothing, already up to date'}")


@app.command()
def add(urls: list[str]) -> None:
    """Queue onion URLs by hand."""
    async def go() -> int:
        async with await psycopg.AsyncConnection.connect(load().database_url) as conn:
            return await frontier.enqueue(conn, urls, source="manual")
    typer.echo(f"{asyncio.run(go())} new of {len(urls)}")


@app.command()
def crawl(
    concurrency: Annotated[int, typer.Option(envvar="TORPARSE_CONCURRENCY", help="pages fetched at the same time")] = Limits.concurrency,
    max_pages: Annotated[int | None, typer.Option(help="stop after this many fetches")] = None,
    until_empty: Annotated[bool, typer.Option(help="stop when the queue is empty")] = False,
) -> None:
    """Fetch queued pages through Tor until stopped (Ctrl-C finishes cleanly)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = load()

    async def go() -> int:
        c = Crawler(s.database_url, TorPool(s.proxies), BlobStore(f"{s.data_dir}/blobs"),
                    Limits(concurrency=concurrency), s)
        for sig in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(sig, c.stop)
        return await c.run(max_pages=max_pages, until_empty=until_empty)
    typer.echo(f"{asyncio.run(go())} fetches")


@app.command()
def parse(
    workers: Annotated[int, typer.Option(envvar="TORPARSE_PARSE_WORKERS", help="parallel processes")] = min(os.cpu_count() or 1, 16),
    until_empty: Annotated[bool, typer.Option(help="stop when everything is parsed")] = False,
) -> None:
    """Extract text facts, links and contacts from stored pages (no network)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = load()
    parser_worker.run(s.database_url, f"{s.data_dir}/blobs", workers, until_empty)


@app.command()
def reparse(everything: Annotated[bool, typer.Option("--all", help="not only outdated pages")] = False) -> None:
    """Queue stored pages for parsing again after the parser has improved."""
    with psycopg.connect(load().database_url) as conn:
        typer.echo(f"{parser_worker.requeue(conn, everything)} pages queued")


target_app = typer.Typer(no_args_is_help=True, help="What to look for: a country or any words")
app.add_typer(target_app, name="target")


def _change_targets(sql: str, words: list[str]) -> None:
    with psycopg.connect(load().database_url) as conn:
        conn.cursor().executemany(sql, [(w,) for w in expand(words)])
        # Judge every known page again. Queue before sites: the same lock order as elsewhere.
        n = parser_worker.requeue(conn, everything=True)
        conn.execute("UPDATE sites SET relevance = NULL WHERE relevance IS NOT NULL")
    target_list()
    typer.echo(f"{n} stored pages will be judged again by `torparse parse`")


@target_app.command("add")
def target_add(words: list[str]) -> None:
    """Add words. "kazakhstan" is a ready-made set; "word*" matches word endings;
    lang:kk, phone:KZ and domain:.kz match language, phones and domains."""
    _change_targets("INSERT INTO targets (word) VALUES (%s) ON CONFLICT DO NOTHING", words)


@target_app.command("remove")
def target_remove(words: list[str]) -> None:
    _change_targets("DELETE FROM targets WHERE word = %s", words)


@target_app.command("list")
def target_list() -> None:
    with psycopg.connect(load().database_url) as conn:
        words = [r[0] for r in conn.execute("SELECT word FROM targets ORDER BY 1")]
    typer.echo(" ".join(words) or "no targets: every site is crawled the same way")


pin_app = typer.Typer(no_args_is_help=True, help="Big target sites that are crawled first and deepest")
app.add_typer(pin_app, name="pin")


def _pin(site: str, pin: str | None) -> None:
    with psycopg.connect(load().database_url) as conn:
        row = conn.execute("SELECT id, status FROM sites WHERE id::text = %s OR host = %s", (site, site)).fetchone()
        if row is None or (pin == "on" and row[1] == "quarantined"):
            typer.echo(f"{site}: {'no such site' if row is None else 'this site is quarantined'}", err=True)
            raise typer.Exit(1)
        n = pins.set_pin(conn, row[0], pin)
    typer.echo(f"site {row[0]}: {pin or 'left to the rule'}" + (f", {n} stored pages will be parsed again" if n else ""))


@pin_app.command("list")
def pin_list() -> None:
    """Pinned sites, chosen by the daily rule (auto) or by hand (on), and those never to pin (off)."""
    with psycopg.connect(load().database_url) as conn:
        rows = pins.pinned(conn)
    for site_id, pin, strong, pages, urls, title in rows:
        name = "".join(c for c in title or "" if c.isprintable())[:50]
        typer.echo(f"{site_id:>7} {pin:4} {strong} of {pages} pages about the target, {urls} URLs  {name}")
    if not rows:
        typer.echo("nothing is pinned")


@pin_app.command("on")
def pin_on(site: Annotated[str, typer.Argument(help="site id or onion address")]) -> None:
    """Pin a site by hand."""
    _pin(site, "on")


@pin_app.command("off")
def pin_off(site: Annotated[str, typer.Argument(help="site id or onion address")]) -> None:
    """Never pin a site, whatever the rule says."""
    _pin(site, "off")


@pin_app.command("auto")
def pin_auto(site: Annotated[str, typer.Argument(help="site id or onion address")]) -> None:
    """Forget the decision made by hand; the daily rule decides again."""
    _pin(site, None)


@app.command()
def seed(words: Annotated[list[str] | None, typer.Argument(help="default: the targets")] = None) -> None:
    """Queue sites from Ahmia and, without words, from public onion directories (all through Tor)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    asyncio.run(discover.seed(load(), words))


@app.command()
def maintain() -> None:
    """Run next to crawl and parse: disk budget, daily backup and seeding, alerts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    maintenance.run(load(), stop)


@app.command()
def backup() -> None:
    """Back up the database now (restore: pg_restore -d DATABASE FILE)."""
    typer.echo(maintenance.backup(load()))


@app.command()
def health() -> None:
    """List problems; the exit code is 1 if there are any."""
    s = load()
    try:
        with psycopg.connect(s.database_url, connect_timeout=10) as conn:
            found = maintenance.problems(conn, s)
    except psycopg.OperationalError as e:
        found = [f"database unavailable: {e}"]
    typer.echo("\n".join(found) or "healthy")
    raise typer.Exit(1 if found else 0)


@app.command()
def status() -> None:
    """Show queue and storage totals."""
    s = load()
    with psycopg.connect(s.database_url) as conn:
        u = budget.measure(conn, s)
        typer.echo(f"disk: {u.used / budget.GB:.2f} of {s.disk_budget_gb:g} GB ({u.mode()}): pages"
                   f" {u.pages / budget.GB:.2f}, database {u.database / budget.GB:.2f}, backups"
                   f" {u.backups / budget.GB:.2f}; {u.disk_free / budget.GB:.0f} GB free on the disk")
        n, ok = conn.execute("SELECT count(*), count(*) FILTER (WHERE status BETWEEN 200 AND 399) FROM fetches"
                             " WHERE fetched_at > now() - interval '1 hour'").fetchone()
        typer.echo(f"last hour: {n} fetches ({n / 3600:.1f}/s), {ok} successful\n")
        for label, query in {
            "sites": "SELECT count(*) FROM sites",
            "sites up": "SELECT count(*) FROM sites WHERE status = 'up'",
            "sites down": "SELECT count(*) FROM sites WHERE status = 'down'",
            "about target": "SELECT count(*) FROM sites WHERE relevance = 2",
            "mention it": "SELECT count(*) FROM sites WHERE relevance = 1",
            "pinned": "SELECT count(*) FROM sites WHERE tier = 4",
            "clones": "SELECT count(*) FROM sites WHERE clone_of IS NOT NULL",
            "quarantined": "SELECT count(*) FROM sites WHERE status = 'quarantined'",
            "dropped pages": "SELECT count(*) FROM urls WHERE last_error = 'quarantined page'",
            "sites leased": "SELECT count(*) FROM sites WHERE lease_token IS NOT NULL AND ready_at > now()",
            "urls pending": "SELECT count(*) FROM urls WHERE state = 'pending'",
            "urls done": "SELECT count(*) FROM urls WHERE state = 'done'",
            "urls failed": "SELECT count(*) FROM urls WHERE state = 'failed'",
            "fetches": "SELECT count(*) FROM fetches",
            "unique pages": "SELECT count(*) FROM blobs",
            "to parse": f"SELECT count(*) FROM parse_queue WHERE attempts < {parser_worker.MAX_ATTEMPTS}",
            "unparseable": ("SELECT count(*) FROM parse_queue WHERE ready_at <= now()"
                            f" AND attempts >= {parser_worker.MAX_ATTEMPTS}"),
            "page versions": "SELECT count(*) FROM pages",
            "contacts": "SELECT count(DISTINCT entity_id) FROM page_entities",
            "thinned pages": "SELECT count(*) FROM blobs WHERE thinned_at IS NOT NULL",
        }.items():
            typer.echo(f"{label:14}{conn.execute(query).fetchone()[0]}")
