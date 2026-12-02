"""Markdown and HTML summaries of one or more evaluations."""

from __future__ import annotations

import html
from collections import Counter

from .evaluate import Evaluation, Review
from .taxonomy import SENTIMENTS


def summary_rows(evaluations: list[Evaluation]) -> list[list[str]]:
    return [
        [
            e.classifier,
            f"{e.sentiment_accuracy:.1%}",
            f"{e.theme_micro_f1:.3f}",
            f"{e.exact_theme_match:.1%}",
            str(len(e.failed)),
        ]
        for e in evaluations
    ]


SUMMARY_HEADER = ["classifier", "sentiment accuracy", "theme micro-F1", "exact theme set", "failed"]


def markdown(evaluations: list[Evaluation]) -> str:
    lines = ["| " + " | ".join(SUMMARY_HEADER) + " |", "|" + " --- |" * len(SUMMARY_HEADER)]
    lines += ["| " + " | ".join(row) + " |" for row in summary_rows(evaluations)]
    return "\n".join(lines)


def _table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _bars(counts: Counter, total: int) -> str:
    rows = []
    for name, count in counts.most_common():
        width = 100 * count / max(1, max(counts.values()))
        rows.append(
            f'<div class="bar"><span>{html.escape(name)}</span><i style="width:{width:.0f}%"></i>'
            f"<b>{count} ({count / max(1, total):.0%})</b></div>"
        )
    return "".join(rows)


def write_html(evaluations: list[Evaluation], reviews: list[Review], path) -> None:
    primary = evaluations[-1]
    themes = Counter(t for label in primary.predictions.values() for t in label.themes)
    negative_themes = Counter(
        t for label in primary.predictions.values() if label.sentiment == "negative" for t in label.themes
    )
    sentiments = Counter(label.sentiment for label in primary.predictions.values())

    per_theme_rows = [
        [name, f"{s.precision:.2f}", f"{s.recall:.2f}", f"{s.f1:.2f}", str(s.support)]
        for name, s in primary.per_theme.items()
    ]
    misses = []
    for review in reviews:
        predicted = primary.predictions.get(review.id)
        if predicted is None or predicted != review.label:
            got = "failed" if predicted is None else f"{predicted.sentiment}: {', '.join(sorted(predicted.themes)) or '-'}"
            misses.append([review.id, review.text, f"{review.label.sentiment}: {', '.join(sorted(review.label.themes)) or '-'}", got])

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Player Feedback Analyzer</title>
<style>
body{{margin:0;background:#061017;color:#d4e6ec;font:15px/1.55 system-ui,Segoe UI,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:36px 28px 60px}} h1{{margin:0 0 4px}} h2{{margin:32px 0 12px;font-size:19px}}
.sub{{color:#7f9ba6}} table{{width:100%;border-collapse:collapse;background:#0a1b24;border:1px solid #1d3a47}}
th,td{{padding:8px 12px;text-align:left;border-bottom:1px solid #1d3a47;vertical-align:top}} th{{color:#7f9ba6}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px}} .card{{background:#0a1b24;border:1px solid #1d3a47;border-radius:10px;padding:14px 16px}}
.bar{{display:grid;grid-template-columns:120px 1fr 70px;gap:8px;align-items:center;margin:5px 0;font-size:13px}}
.bar i{{display:block;height:12px;border-radius:3px;background:#4bd7e8}} .bar b{{font-weight:500;color:#7f9ba6}}
</style></head><body><main>
<h1>Player Feedback Analyzer</h1>
<p class="sub">{primary.reviews} hand-labelled test reviews of a fictional co-op survival game · insights from {html.escape(primary.classifier)}</p>
<h2>Accuracy against the hand labels</h2>
{_table(SUMMARY_HEADER, summary_rows(evaluations))}
<div class="grid" style="margin-top:16px">
<div class="card"><h2 style="margin-top:0">Themes mentioned</h2>{_bars(themes, len(primary.predictions))}</div>
<div class="card"><h2 style="margin-top:0">Themes in negative reviews</h2>{_bars(negative_themes, sentiments["negative"])}</div>
<div class="card"><h2 style="margin-top:0">Sentiment</h2>{_bars(Counter({s: sentiments[s] for s in SENTIMENTS}), len(primary.predictions))}</div>
</div>
<h2>Per-theme scores ({html.escape(primary.classifier)})</h2>
{_table(["theme", "precision", "recall", "F1", "support"], per_theme_rows)}
<h2>Disagreements with the hand labels ({len(misses)})</h2>
{_table(["id", "review", "hand label", "predicted"], misses)}
</main></body></html>"""
    path.write_text(page, encoding="utf-8")


