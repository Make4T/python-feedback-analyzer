"""Command line entry point.

    feedback-analyzer eval                                  keyword baseline only (no API key needed)
    feedback-analyzer eval --claude --record runs/claude.json   live Claude run, answers saved to a cassette
    feedback-analyzer eval --claude --replay runs/claude.json   re-score saved answers without API calls
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .classifiers import ClaudeClassifier, KeywordClassifier
from .evaluate import evaluate, load_reviews
from .report import markdown, write_html

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SPLITS = ("dev", "test")  # keywords were tuned on dev; test was written after they were frozen


def make_client():
    """Imported lazily so the baseline and the tests run without the SDK configured."""
    import anthropic

    return anthropic.Anthropic()  # credentials: ANTHROPIC_API_KEY or an `ant auth login` profile


def cmd_eval(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    splits = {name: load_reviews(data_dir / f"reviews_{name}.jsonl") for name in SPLITS}
    classifiers = [KeywordClassifier()]
    claude = None
    if args.claude:
        cassette = Path(args.replay or args.record) if (args.replay or args.record) else None
        client = None if args.replay else make_client()
        claude = ClaudeClassifier(client, effort=args.effort, cassette=cassette, replay=bool(args.replay))
        classifiers.append(claude)

    evaluations = []
    try:
        for classifier in classifiers:
            for split, reviews in splits.items():
                result = evaluate(classifier, reviews)
                result.classifier = f"{classifier.name} - {split}"
                evaluations.append(result)
    finally:
        if claude:
            claude.save_cassette()  # keep whatever was paid for, even if the run stops early
    reviews = splits["test"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_html(evaluations, reviews, out / "report.html")
    (out / "results.md").write_text(markdown(evaluations) + "\n", encoding="utf-8")
    print(markdown(evaluations))
    for e in evaluations:
        if e.failed:
            print(f"{e.classifier}: failed on {', '.join(e.failed)}", file=sys.stderr)
    print(f"report: {out / 'report.html'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="feedback-analyzer", description="Label player reviews and score the labels.")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval", help="score classifiers against the hand-labelled reviews")
    ev.add_argument("--data-dir", default=str(DATA_DIR))
    ev.add_argument("--claude", action="store_true", help="also evaluate Claude")
    group = ev.add_mutually_exclusive_group()
    group.add_argument("--record", help="cassette file to save Claude's answers to")
    group.add_argument("--replay", help="cassette file to read Claude's answers from (no API calls)")
    ev.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ev.add_argument("--out", default="reports")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
