# TorParse

A self-running collector for research on the onion web (Tor hidden services). Given a target, a
country or any words, it finds onion sites, downloads their pages as text, decides how relevant
each site is, follows the links of the relevant ones deeper, and extracts what helps to connect
sites: links between them, e-mail and messenger contacts, phone numbers, cryptocurrency wallets
and PGP keys. Everything is kept with timestamps, so the data shows how sites appear, change and
disappear over weeks.

Built for OSINT and threat-intelligence research: finding markets, forums and scams that concern
one country, and the operators behind several of them.

## Results of a first run

One shared server, 4 Tor clients, about 30 hours: 38,000 onion sites discovered, 20,600 of them
answered, 290,000 distinct pages and 63,000 distinct contacts and wallets collected, about 5 pages
per second, 186 sites about the target country found and crawled in depth. Disk use: about 8 GB.

## How it works

```
 Ahmia search + public onion directories
                 │
                 ▼
   PostgreSQL queue (sites, URLs) ◄──────────── new links, by relevance tier
                 │                                        ▲
                 ▼                                        │
 crawler ── 4 Tor clients ── onion sites            parsers (processes)
                 │                                        ▲
                 ▼                                        │
  safety checks ──► raw pages (zstd, by SHA-256) ──► parse queue
```

- **Polite and robust crawling.** One request at a time per site with an adaptive pause; sites are
  leased, so crashed workers lose nothing. Failures are blamed on Tor, the site or one address, in
  that order, and dead sites are re-checked ever more rarely.
- **Target-driven depth.** Sites about the target get up to 20,000 pages, sites that mention it
  1,000, unrelated sites and clones 30. Relevance uses words, word stems, page language, phone
  country codes and domains; spam farms that list every city are recognised.
- **Re-runnable analysis.** Raw pages are stored once each; parsers can be improved and re-run on
  everything collected without crawling again.
- **Clone detection** with SimHash of page layout and text; mirrors and phishing copies are grouped.
- **Operations.** Disk budget with automatic thinning and pausing, daily backups, health checks,
  CPU and memory limits, everything in Docker. The crawler's network has no route to the internet
  except through Tor.
- **Tested.** About 220 tests, including fault injection (killed workers, database restarts,
  broken proxies) and a fake SOCKS proxy that serves fake onion sites.

Python 3.12+, asyncio, httpx, PostgreSQL 18, lxml, Docker Compose.

## Safety and ethics

- Text only, GET requests only, onion sites only. No logins, forms, purchases or contact with
  anyone; CAPTCHAs are not bypassed.
- Pages that appear to offer child sexual abuse material are never stored (only a hash is kept)
  and the site is blocked. Directories and search engines that do not filter such material are
  not used.
- Bank card numbers and national ID numbers are not extracted: they belong to victims.
- Extracted contacts are leads, not proof; pages also contain details of victims and bystanders.
  The collected data is not part of this repository. Do not publish it without removing personal
  details, and check the law where you run this.

## Run it (Docker)

```bash
./setup.sh --test                 # build, run the tests, start
./tp check                        # database and Tor working? (wait a minute after the start)
./tp target add kazakhstan        # a ready-made set; or any words: ./tp target add uzbekistan phone:UZ
./tp seed                         # starting points (repeated daily)
./tp pin list                     # big target sites, crawled first (chosen daily; or: pin on/off <id>)
./tp status                       # progress;  ./tp health  lists problems
```

| | |
|---|---|
| Logs | `docker compose logs -f crawl` (or `parse`, `maintain`, `tor1`, `db`) |
| Stop / start | `docker compose stop` / `docker compose start` |
| Upgrade | `git pull && ./setup.sh` |
| Database shell | `docker compose exec db psql -U torparse` |
| Settings | `.env` (disk budget, parallel downloads), then `./setup.sh` |

At 80% of the disk budget (default 60 GB) raw copies of old and unrelated pages are deleted; at
90%, or with less than 20 GB free on the disk, crawling pauses. Daily database backups go to
`data/torparse/backups`.

## Develop

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -e ".[dev]"
scripts/dev_up.sh                 # local Tor clients and PostgreSQL in .dev/
.venv/bin/python -m pytest -q     # --live uses real Tor; --heavy runs stress tests
scripts/dev_down.sh
```

`CLAUDE.md` describes the design decisions that are easy to break.

## Analysis snapshots (M8.1–M8.2)

Run `./setup.sh --test` after upgrading. It adds SNAPSHOT_PASSWORD to .env, provisions
a dedicated database reader and builds the on-demand analysis image. The database
must be running for creation. The other commands work offline with the built image.

```bash
./tp snapshot create
./tp snapshot list
./tp snapshot info 1
./tp snapshot verify 1
```

For optional weekly creation, use the host user's crontab with an absolute project path,
for example `0 3 * * 0 /absolute/path/to/TorParse/tp snapshot create`.
No schedule is installed automatically.

Each numbered directory under DATA_DIR/analysis/snapshots contains info.json and
pages.jsonl. The pilot selection follows scripts/archive_report.sql (latest parsed
version per URL, non-clone and non-quarantined sites, available HTTP 200 bodies,
300+ characters, no challenge or needs_js flag). This is a dataset for analysis,
not a full archive backup. Metadata is streamed from one repeatable-read transaction.
The database transaction ends before copying files. Each snapshot has a complete
manifest. Compressed bodies are shared across snapshots under snapshots/objects,
keyed by SHA-256. Keep this folder together with the manifests. Treat it as private
raw data, including if a site is quarantined later. No redaction has run yet.

Creation checks every body, including reused objects. On failure, rerun create.
Verified copies can be reused after an interrupted run. Only complete snapshots
receive a number. Verify checks the manifest digest, counts and referenced bodies.
Analysis storage is separate from DISK_BUDGET_GB. Monitor its growth and inode use.
MIN_FREE_GB applies to creation. There is no automatic deletion of old snapshots.

## Offline cleaning (M8.3)

After setup, start with a pilot and check the printed report before the full run.

```bash
time ./tp clean 1 --limit 1000
time ./tp clean 1
```

The clean service has no network or DB credentials. It reads snapshots read-only.
Each run checks the manifest and SHA-256 of the input bodies it uses. The pilot
takes the first N URL rows in manifest order (grouped by body hash, not a balanced sample).
Results go under DATA_DIR/analysis/cleaned/1-v1-1000 or 1-v1-full. Each completed
directory contains report.json and documents.jsonl.zst. Existing results are never
overwritten. A failed run must be restarted. Allow space outside the crawler budget.

Records retain URL and site IDs, timestamps and original lang. The new language field
uses Lingua 2.1.1 in fast mode on up to 4000 characters, returning unknown below
40 letters or 0.6 confidence. The report counts URLs, including repeated content.
Quality flags mark short text (<300 characters), few letters (<35%) and likely
encoding problems (>1% replacement characters). No rows are dropped. Repeated
short lines within one page are collapsed. Cross-document deduplication comes later.

Masking covers common web URLs, email addresses, @handles and long numbers in
titles and text. It can miss sensitive information such as names and addresses.
Treat outputs as private. Share only the aggregate report for troubleshooting.
