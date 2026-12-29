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

## Offline deduplication (M8.4)

Run after a full M8.3 clean. No GPU, network, database or live archive access is needed.

```bash
time ./tp dedup 1 --limit 10000
./tp dedup report 1 --limit 10000
time ./tp dedup 1
./tp dedup report 1
```

The pilot reads the first N rows of cleaned/1-v1-full, checking the whole file checksum.
The full run starts fresh. Results in DATA_DIR/analysis/dedup/1-v1-{10000,full}
include report.json and groups.jsonl.zst. Only the report command prints language
breakdowns. Completed directories cannot be overwritten. Temporary work files
include 8 bytes per distinct five-word shingle per indexed representative plus
SQLite metadata. Keep several GB free above MIN_FREE_GB. A failed run must restart.

Join the mapping to M8.3 by url_id within the same snapshot. duplicate_group is the
representative URL ID (first matching row in input order). exact_url_id points to
the first identical masked clean_text. Empty rows stay separate and have null similarity.
Use nonempty_groups for the count of candidate texts. Exact matches can hide differences
removed by masking. target_groups counts groups with any target member. Language counts
are per language and a group can occur in several languages.

Near matches use one-permutation MinHash LSH (8 bands of 8 bins, first representative
per bucket), then require Jaccard >= 0.90 against the representative's hashed five-word
sets. Similarity is relative to that representative. Candidate search can miss matches.
Texts below 300 characters, outside 60–50000 words or below 50 distinct shingles use
exact matching only. Template IDs flag identical opening and closing lines of at least
20 characters on five or more distinct texts with at least three lines. This heuristic
does not merge groups. Review results before using representatives for inference.

## Offline Parquet export (M8.5)

Run after the matching dedup run is complete. The pilot uses the full M8.3 file and
requires the M8.4 pilot with the same limit. It checks the entire compressed input.
Neither input is modified. The export service runs without network or DB credentials.

```bash
time ./tp export 1 --limit 10000
./tp export verify 1 --limit 10000
time ./tp export 1
./tp export verify 1
```

Outputs under DATA_DIR/analysis/datasets/1-v1-{10000,full} are published on success.
Existing datasets are never replaced. report.json includes input hashes, Parquet row
counts, file sizes and checksums. Verify checks the output files against this report.
The mapping stays in RAM and text is processed in batches. Keep free space above
MIN_FREE_GB. Outputs remain sensitive even after pattern masking.

- urls.parquet retains the original per-URL metadata, title, language, flags, mask
  counts and M8.4 mapping. Timestamps use UTC.
- texts.parquet stores cleaned text once per exact_url_id. Near matches retain their
  own text. Empty records remain separate, in line with M8.4.
- groups.parquet contains one row per duplicate_group, including member and site counts,
  target_urls and is_empty. IDs apply within one dataset only.

Example DuckDB query inside the dataset directory for representatives of nonempty
groups with at least one target member, including groups with a non-target representative:

```sql
SELECT u.url_id, u.language, g.target_urls, t.clean_text
FROM 'groups.parquet' g
JOIN 'urls.parquet' u USING (duplicate_group)
JOIN 'texts.parquet' t USING (exact_url_id, text_sha256)
WHERE u.is_canonical AND NOT g.is_empty AND g.target_urls > 0;
```

Run tests/test_export.py with Python 3.12 and the analysis dependencies installed.
The test module skips in the collector image without PyArrow and DuckDB.

## Offline aggregate report (M8.6)

After export, run `./tp report 1` for the full dataset or
`./tp report 1 --limit 10000` for an existing 10000-row pilot.
The command verifies all three Parquet files and writes report.html and report.json
under DATA_DIR/analysis/reports/1-v1-full or 1-v1-10000. Rerunning refreshes the two
reports. No database, network connection or GPU is required. Open the HTML locally.
It contains aggregate counts only, with no document excerpts or external assets.

Language counts use one representative per nonempty group. A group matches the
target if any member has relevance 2. This is keyword evidence only. The token
figures assume two or four characters per token. The vector estimate assumes one
1024-dimensional FP16 vector per nonempty group, excluding chunks and indexes.

## M9 · multilingual semantic search

M9 is optional. After M8.5, use the server with NVIDIA Container Toolkit.
The setup step builds a separate GPU image (allow several GB for CUDA and weights).
It downloads the pinned intfloat/multilingual-e5-base revision from Hugging Face.
Only public weights, tokenizer and configuration are needed. The runtime has no network,
database credentials or raw archive mount. It sees datasets read-only and writes to
DATA_DIR/analysis/embeddings. The default collector setup does not build M9.

```bash
./tp embed setup
./tp embed check
time ./tp embed build 1 --limit 1000
./tp embed verify 1 --limit 1000
./tp embed search 1 --limit 1000 --top 5 'прогноз погоды'
```

Check runs inference on every visible GPU. The pilot reads the first 1000 nonempty
representatives of the full Parquet export in file order. It is a throughput test,
not a balanced sample. Compare the printed scores and check retrieval manually.
For the complete dataset run inside tmux on the server:

```bash
time ./tp embed build 1
./tp embed verify 1
./tp embed search 1 'образование и университеты в Казахстане'
```

Each GPU handles a separate shard of up to 256 documents. Default batch size is 16
passages per GPU. Repeat the build command to resume after interruption, optionally
adding --batch 8 if GPU memory is tight. Completed shards are checked before reuse.
Pilot and full runs are separate. Only completed indexes support search.
A model or dataset change requires a new compatible index directory.

Passages cover 448 content tokens with 64 tokens of overlap. The encoder uses E5
query/passage prefixes, attention-mask mean pooling and normalized 768-dimensional
FP16 vectors. Each chunk costs 1576 bytes including IDs and character offsets.
Storage is outside the crawler budget. The M8.6 planning estimate assumed 1024
dimensions and a single vector per group, so use actual M9 chunk counts instead.
Search checks file hashes and scans all vectors on CPU for exact dot-product ranking
of stored vectors. It returns the best passage per group with a short excerpt.
This favors simple verification over low latency. Scores are not probabilities.
Excerpts may still contain sensitive information. Keep results and indexes private.

### Search previews

Default search uses the best vector match per group, taking up to max(50, 4 × top)
candidates. Hybrid mode also scans texts.parquet in batches for word matches, using
only chunks in the selected index. This costs an additional text scan per query.
It merges two pools of up to max(100, 4 × top) groups each. The lexical pool ranks
by distinct matched terms within 300 characters, breaking ties by vector score.
The best lexical passage can differ from the best vector hit in the same group.

Use `./tp embed search 1 --hybrid --min-terms 2 "Алматы Астана"` to require both
city names in the same preview. Only terms of at least three characters count.
Long Russian words use six-letter prefixes and some six-letter words allow
alternative final vowels. Matching is approximate. Omit --min-terms for multilingual
retrieval. Hybrid scoring adds 0.025 per term (up to three). The displayed score
is the original vector dot product. One result per group is shown.

Hybrid mode also collapses similar previews when both contain at least 16 distinct
word triples and share 70% of the larger set. A representative loses 0.015 per
additional variant (up to three), and each already displayed result from its site
costs 0.02. These are experimental ranking heuristics, not relevance guarantees.
They do not change the stored vectors or the displayed similarity score.

Hybrid search also skips previews containing three or more technical markers
(JavaScript, CSS, JSON or escaped Unicode) or three distinct Russian forum controls.
This heuristic can hide useful previews and return fewer than top results. Omit
--hybrid to inspect unfiltered semantic results. The index stays unchanged.

## M10.1 · Kazakhstan classification

The optional offline classifier reads the full M8.5 export directly. No embedding
index, database, network or crawler restart is required at runtime. Setup downloads
the pinned Qwen/Qwen2.5-7B-Instruct weights (~15.2 GB plus Docker build overhead).
Reserve space on Docker's disk as well as DATA_DIR. Use an idle GPU server.

```bash
./tp classify setup
./tp classify check
time ./tp classify run 1 --limit 100
./tp classify report 1 --limit 100 --sites 10 --examples 5
time ./tp classify run 1 --limit 100 --balanced
./tp classify report 1 --limit 100 --balanced --sites 10
```

Check requires primary and none respectively on two synthetic examples on each
FP32 replica, with no review flags. The default pilot preserves the M10 hash order.
The optional --balanced pilot requires --limit. It rotates through sites and through
languages within each site in deterministic hash order. Use it to inspect diversity.
Its proportions do not estimate archive prevalence. Inspect a sample privately before scaling up.
The full run uses a separate directory and includes the pilot groups again.

```bash
time ./tp classify run 1
./tp classify report 1
```

The input is one page per nonempty group with a relevance=2 member. Prefer that
member even if another page is canonical. The classifier sees a title and a bounded
excerpt, up to 2048 text tokens sampled from the opening and a region near a
Kazakhstan keyword when possible. The truncated field marks sampled bodies.
These labels describe sampled content and do not establish facts or wrongdoing.
Results do not measure recall among pages missed by the original keyword rule.

Each GPU with at least 30.5 GiB free gets a complete independent FP32 replica.
The multi-device layer split is reserved for diagnostics. Use batch size one (default)
on 32 GiB V100s. Long prompts use 256-token prefill chunks to reduce peak memory.
Non-finite or constant scores stop the run before committing the affected batch.
Repeat the same command to resume. SQLite commits completed batches.
Under DATA_DIR/analysis/classify/1-v4-{100,balanced-100,full}, state.db holds checkpoints,
labels.parquet holds per-group results and report.json holds counts and provenance.
Invalid model answers get status invalid and null labels, and are counted separately.
The report command checks the Parquet checksum. Join on duplicate_group and url_id
in the same snapshot. Summaries are model-generated and may contain errors or
private information despite masking. Share aggregate counts only.


Version 4 leaves v3 results intact. Reports show source language counts and
--sites N prints the N largest sites by selected group count. Full per-site counts
are in report.json. The topic vocabulary now separates cryptocurrency from technology.

For primary (main subject), related (concrete local tie) and mention (incidental),
the model must quote up to 160 characters containing a recognized geographic marker.
The quote must occur literally in both the presented field and its original value.
Only the field and zero-based character range [start, end) are stored for the quote.
A verified match establishes text presence only. The marker list is incomplete.
Unsupported positives become uncertain with the original prediction in model_relevance.

Invalid answers, unsupported positives and suspected non-Russian summaries or
relevance reasons get one corrective retry. The best valid response by review flag
count wins, with ties going to the retry. A numerical failure still stops the batch.
Language checks use Russian letter share, script hints and M8 language detection
for longer sentences. Short or mixed-language text can fool these checks.
needs_review includes remaining issues, uncertain relevance and truncated inputs.
Review reasons overlap. Status ok means the response parsed successfully.
Treat relevance_reason with the same care as summary.
