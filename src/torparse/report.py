"""Offline aggregate-only report for a verified M8.5 dataset."""

import argparse
import json
import os
import tempfile
from html import escape
from pathlib import Path

import duckdb

from . import export


def summarize(folder, info):
    with duckdb.connect(
        config={"threads": 2, "memory_limit": "2GB", "autoinstall_known_extensions": False}
    ) as db:
        for name in export.FILES:
            db.read_parquet(str(folder / f"{name}.parquet")).create_view(name)
        # Discard the large text column before joining. Exact copies share one length.
        db.execute("""CREATE TEMP TABLE lengths AS
            SELECT exact_url_id, length(clean_text) AS chars FROM texts""")
        db.execute("""CREATE TEMP VIEW corpus AS
            SELECT u.*, l.chars, g.target_urls > 0 AS targeted, u.is_canonical AND NOT g.is_empty AS representative
            FROM urls u JOIN lengths l USING(exact_url_id) JOIN groups g USING(duplicate_group)""")
        result = db.execute("""
            SELECT count(*) AS urls, count(DISTINCT site_id) AS sites,
              coalesce(sum(chars),0) AS characters,
              count(*) FILTER (WHERE representative) AS nonempty_groups,
              coalesce(sum(chars) FILTER (WHERE representative),0) AS canonical_characters,
              count(*) FILTER (WHERE relevance=2) AS target_urls_count,
              count(DISTINCT site_id) FILTER (WHERE relevance=2) AS target_sites,
              count(*) FILTER (WHERE representative AND targeted) AS target_nonempty_groups,
              count(*) FILTER (WHERE "match"='exact') AS exact_duplicates,
              count(*) FILTER (WHERE "match"='near') AS near_duplicates,
              count(*) FILTER (WHERE "match"='empty') AS empty_urls,
              count(*) FILTER (WHERE is_canonical AND group_sites>1) AS cross_site_groups,
              count(*) FILTER (WHERE template_id IS NOT NULL) AS template_urls,
              count(DISTINCT template_id) AS templates,
              count(*) FILTER (WHERE len(quality_flags)>0) AS flagged_urls
            FROM corpus""")
        stats = dict(zip([col[0] for col in result.description], result.fetchone(), strict=True))
        if (
            stats["urls"] != info["files"]["urls"]["rows"]
            or stats["nonempty_groups"] != info["nonempty_groups"]
        ):
            raise ValueError("inconsistent dataset counts")
        languages = db.execute("""SELECT coalesce(language,'unknown'), count(*),
              count(*) FILTER (WHERE targeted) FROM corpus WHERE representative
              GROUP BY 1 ORDER BY 2 DESC, 1""").fetchall()
        flags = dict(
            db.execute("""SELECT flag, count(*) FROM
            (SELECT unnest(quality_flags) AS flag FROM urls) GROUP BY flag ORDER BY 2 DESC, 1""").fetchall()
        )
    chars = stats["canonical_characters"]
    return {
        "schema": 1,
        "snapshot": info["snapshot"],
        "limit": info["limit"],
        "inputs": info["files"],
        "stats": stats,
        "flags": flags,
        "languages": [{"code": code, "groups": n, "target_groups": target} for code, n, target in languages],
        "planning": {
            "tokens_at_4_chars": (chars + 3) // 4,
            "tokens_at_2_chars": (chars + 1) // 2,
            "dimensions": 1024,
            "bytes_per_component": 2,
            "one_vector_per_group_bytes": stats["nonempty_groups"] * 1024 * 2,
        },
    }


def number(value):
    return f"{value:,}".replace(",", " ")


def render(report):
    s, plan = report["stats"], report["planning"]
    cards = [
        ("Страниц", s["urls"]),
        ("Сайтов", s["sites"]),
        ("Непустых групп", s["nonempty_groups"]),
        ("Групп с совпадением", s["target_nonempty_groups"]),
    ]
    headline = "".join(f"<div>{label}<strong>{number(n)}</strong></div>" for label, n in cards)
    rows = [
        ("Сильные совпадения по целевым словам", s["target_urls_count"]),
        ("Сайтов с совпадениями", s["target_sites"]),
        ("Точные копии", s["exact_duplicates"]),
        ("Близкие копии", s["near_duplicates"]),
        ("Группы на нескольких сайтах", s["cross_site_groups"]),
        ("Страницы с шаблонами", s["template_urls"]),
        ("Повторяющиеся шаблоны", s["templates"]),
        ("Пустые страницы", s["empty_urls"]),
        ("Страницы с замечаниями", s["flagged_urls"]),
    ]
    labels = {"short": "Короткие", "encoding": "Возможные ошибки кодировки", "few_letters": "Мало букв"}
    rows += [(labels.get(k, k), v) for k, v in report["flags"].items()]
    details = "".join(f"<tr><td>{escape(k)}</td><td>{number(v)}</td></tr>" for k, v in rows)
    bars = []
    for row in report["languages"]:
        n = row["groups"]
        share = 100 * n / max(1, s["nonempty_groups"])
        bars.append(
            f'<tr><td>{escape(row["code"])}</td><td><meter max="100" value="{share}"></meter> '
            f"{share:.2f}%</td><td>{number(n)}</td><td>{number(row['target_groups'])}</td></tr>"
        )
    scope = f"Первые {number(report['limit'])} URL" if report["limit"] else "Все страницы выборки"
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>TorParse · Снимок {int(report["snapshot"])}</title>
<style>
body{{font:16px/1.55 system-ui;background:#f4f7fa;color:#14283a;max-width:940px;margin:auto;padding:3vw}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}
div,table{{background:white;border-radius:12px;padding:14px}}strong{{display:block;font-size:1.6em;color:#086557}}
table{{width:100%;font-variant-numeric:tabular-nums}}td,th{{text-align:right;border-bottom:1px solid #dee7ed;padding:5px}}
td:first-child,th:first-child{{text-align:left}}meter{{width:50%}}p{{max-width:80ch}}
</style><main><h1>TorParse · Снимок {int(report["snapshot"])}</h1><p>{scope} · M8.6</p>
<section>{headline}</section>
<p>Группа отмечена, если хотя бы у одной страницы есть сильное совпадение по целевым словам.
Связь с темой требует проверки содержания.</p>
<h2>Объём для анализа</h2>
<p>После очистки {number(s["characters"])} символов. Если взять по одному тексту на непустую группу,
останется {number(s["canonical_characters"])} символов.</p>
<p>При 4 символах на токен получится около {number(plan["tokens_at_4_chars"])} токенов,
при 2 — {number(plan["tokens_at_2_chars"])}. Точный объём зависит от токенизатора.</p>
<p>Один вектор FP16 размерности 1024 на группу займёт в сумме
{plan["one_vector_per_group_bytes"] / 2**20:.1f} МиБ. Разбиение на фрагменты и индекс в оценку не входят.</p>
<h2>Повторы и качество</h2><table>{details}</table><p>У страницы может быть несколько замечаний.</p>
<h2>Языки непустых групп</h2><p>Язык определён автоматически по представителю группы.</p>
<table><tr><th>Язык</th><th>Доля</th><th>Групп</th><th>С совпадением</th></tr>{"".join(bars)}</table></main></html>"""


def run(datasets, output, snapshot, limit=None):
    folder = export.dataset(datasets, snapshot, limit)
    info = export.verify(folder, snapshot, limit)
    report = summarize(folder, info)
    dest = output / folder.name
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        (stage / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        (stage / "report.html").write_text(render(report), encoding="utf8")
        for name in ("report.json", "report.html"):
            (stage / name).replace(dest / name)
    return report


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="./tp report")
    parser.add_argument("snapshot", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.snapshot < 1 or (args.limit is not None and args.limit < 1):
        parser.error("snapshot and limit must be positive")
    try:
        report = run(Path("/datasets"), Path("/reports"), args.snapshot, args.limit)
    except (OSError, ValueError, KeyError, duckdb.Error) as exc:
        parser.exit(1, f"report failed: {exc}\n")
    print(json.dumps(report["stats"], indent=2))
    print(f"DATA_DIR/analysis/reports/{export.dataset(Path(), args.snapshot, args.limit)}/report.html")


if __name__ == "__main__":
    main()
