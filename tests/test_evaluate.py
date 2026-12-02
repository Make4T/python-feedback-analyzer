import json
from pathlib import Path

import pytest

from feedback_analyzer.classifiers import ClassificationError
from feedback_analyzer.cli import DATA_DIR, main
from feedback_analyzer.evaluate import Review, evaluate, load_reviews
from feedback_analyzer.taxonomy import Label


class Scripted:
    name = "scripted"

    def __init__(self, answers):
        self.answers = answers

    def classify(self, review_id, text):
        answer = self.answers[review_id]
        if answer is None:
            raise ClassificationError("no answer")
        return answer


REVIEWS = [
    Review("a", "x", Label("negative", frozenset({"bugs", "performance"}))),
    Review("b", "y", Label("positive", frozenset({"multiplayer"}))),
    Review("c", "z", Label("mixed", frozenset({"content"}))),
]


def test_metrics_on_a_hand_checked_example():
    result = evaluate(
        Scripted({
            "a": Label("negative", frozenset({"bugs"})),                    # misses performance
            "b": Label("positive", frozenset({"multiplayer", "controls"})),  # extra controls
            "c": None,                                                       # failure counts as wrong
        }),
        REVIEWS,
    )
    assert result.failed == ["c"]
    assert result.sentiment_accuracy == pytest.approx(2 / 3)
    assert result.exact_theme_match == 0
    # tp=2 (bugs, multiplayer), fp=1 (controls), fn=2 (performance, content)
    assert result.theme_micro_f1 == pytest.approx(2 * (2 / 3) * (2 / 4) / ((2 / 3) + (2 / 4)))
    assert result.per_theme["bugs"].recall == 1.0
    assert result.per_theme["performance"].recall == 0.0
    assert result.sentiment_confusion["negative"]["negative"] == 1


def test_bundled_datasets_are_valid_and_disjoint():
    dev = load_reviews(DATA_DIR / "reviews_dev.jsonl")
    test = load_reviews(DATA_DIR / "reviews_test.jsonl")
    assert len(dev) == 60 and len(test) == 30
    assert not {r.id for r in dev} & {r.id for r in test}
    assert not {r.text for r in dev} & {r.text for r in test}


def test_loader_reports_line_numbers(tmp_path):
    bad = tmp_path / "reviews_dev.jsonl"
    bad.write_text('{"id": "a", "text": "t", "sentiment": "positive", "themes": []}\n'
                   '{"id": "a", "text": "t2", "sentiment": "positive", "themes": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: duplicate id a"):
        load_reviews(bad)


def test_cli_baseline_and_replay_run_offline(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["eval", "--out", str(out)]) == 0
    assert "keyword baseline - test" in (out / "results.md").read_text(encoding="utf-8")
    assert (out / "report.html").exists()

    # A cassette with every review answered "mixed, no themes" replays without any API call.
    ids = [json.loads(line)["id"] for name in ("dev", "test")
           for line in Path(DATA_DIR / f"reviews_{name}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    cassette = tmp_path / "cassette.json"
    cassette.write_text(json.dumps({i: '{"sentiment": "mixed", "themes": []}' for i in ids}), encoding="utf-8")
    assert main(["eval", "--claude", "--replay", str(cassette), "--out", str(out)]) == 0
    assert "Claude (claude-opus-5-5) - test" in (out / "results.md").read_text(encoding="utf-8")
