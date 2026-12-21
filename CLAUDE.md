# TorParse: notes for developers and coding agents

How the system works and which decisions must not be broken. Private notes (people, servers,
run log) go in `CLAUDE.local.md`, which git ignores.

## Goal
Collect a large, time-stamped record of onion sites related to a target (default Kazakhstan; any
word works), run for weeks unattended, then analyse it: markets, forums, scams, who
operates several sites, what appears and disappears. Collection is separate from analysis: raw
pages are kept, so parsers and models can be improved without crawling again.

## How it works
```
seed (Ahmia, directories) -> urls/sites (queue) -> crawl -> Tor -> guard -> blobs (zstd files) + fetches (log)
                      ^                                                     |
                      +---- follow links <- parse (processes) <- parse_queue
maintain: disk budget, daily backup / seed / partitions, alerts in its log
```
| File in `src/torparse` | Job |
|---|---|
| `frontier.py` | queue: claim a site (lease), finish, retry, revisit |
| `fetch.py`, `torpool.py` | one GET through Tor with limits; detect a broken Tor instance |
| `guard.py` | text only, strip embedded media, abuse filter |
| `crawler.py` | fetch loop, politeness, budget modes |
| `blobs.py` | raw pages, named by SHA-256, stored once |
| `parse.py`, `entities.py` | pure functions: page -> facts, links, contacts |
| `parser_worker.py`, `follow.py` | parse processes; relevance, clones, link following |
| `targets.py` | target words, relevance, Kazakhstan preset |
| `pins.py` | the rule that pins big target sites |
| `budget.py`, `maintain.py` | disk budget and thinning; daily jobs, health |
| `migrations/*.sql` | schema; includes the SQL function `enqueue()` and the `tiers` limits table |

Useful tables: `sites` (status, relevance, tier, clone_of), `urls`, `fetches` (every request, by
month), `pages` (one row per distinct version of a URL, with first/last seen), `page_links`
(external links), `entities` + `page_entities`.

## Decisions that are easy to break
- **One request per site at a time.** A lease is `sites.lease_token` + `ready_at`; there is no
  "in progress" URL state. A dead worker's lease simply expires.
- **Lock order** (deadlocks happened): parse_queue row before site row; several sites in id order;
  `enqueue()` in a transaction that holds no site lock. `claim()` picks without locking and then
  locks one row: the usual `ORDER BY ... SKIP LOCKED` scan deadlocked with enqueue.
- **Database connections are autocommit**; each step commits alone and may safely run twice.
- A failure to connect is blamed on Tor, the site or one address (wrong port) in that order of
  checks; URLs of unreachable sites are kept and re-checked ever more rarely.
- `Result.our_fault` (no files, no memory) must never count against a site.
- Tiers: 4 pinned (100,000 URLs, depth 10), 3 about the target (20,000 URLs, depth 8), 2 mentions it or unknown (1,000, depth 3),
  1 unrelated or clone (30, depth 1). When a site becomes relevant its pages are parsed again so
  that links skipped earlier are followed. Sites with under 15% relevant pages lose tier 3: spam
  farms list every city.
- A site at its URL limit gets **no new URLs at all**, so new threads are missed. Big target sites are
  therefore pinned daily by a rule (`pins.py`: 500+ target pages and 10%+ of all pages; released
  below 5%; at most 10). `sites.pin`: `auto` by the rule, `on`/`off` by a person, which the rule
  never changes (`./tp pin list|on|off|auto`). Pinning parses the stored pages again.
- After changing parser output: raise `VERSION` in `parse.py`, then `./tp reparse`.
- Never edit an applied migration; add a new file.
- Docker: the `inside` network has no internet; only Tor containers do. Keep it that way. An alert
  command therefore cannot reach the internet from the container: run `./tp health` from host cron.

## Limits (do not loosen)
Text only, GET only, onion only, no logins/CAPTCHA bypass. Phone numbers are collected; bank card
numbers and national IDs (IIN) are not, they belong to victims. No favicon hashes (would need
image downloads). Quarantined pages keep only a hash. Abuse filter (`guard.abuse_reason`): a flagged
title, or a flagged page on a site that had not answered normally before, blocks the whole site;
on a site that worked, a flagged page is dropped and the third one blocks the site.

## Known gaps and ideas
- Discovery (`discover.py`): Ahmia searches, 9 public directories (Ahmia's full filtered list of about
  14,700 sites is by far the largest) and links. Do not add unfiltered search engines (Torch, Haystak,
  the deepdarkCTI `search_engines.md` list): they mix in child abuse material.
- The abuse filter knows English and Russian, not Kazakh; its false positives are unknown.
- Language detection is a simple heuristic (kk/ru/uk/en).
- No product/price extraction yet (WooCommerce etc.); can be added from stored pages.
- Forum threads are stored as pages: no authors/posts/dates as fields yet. Good first analysis task.
- ETH and Monero addresses are matched by format only.
- Analysis ideas: operators through shared contacts/PGP keys, embeddings + clustering of shops,
  topic classification with an LLM on the GPUs, timelines of appearing/disappearing sites.
