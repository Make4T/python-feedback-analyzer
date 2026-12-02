"""Load labelled reviews, run a classifier and score it."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .classifiers import ClassificationError, Classifier
from .taxonomy import SENTIMENTS, THEMES, Label


@dataclass(frozen=True)
class Review:
    id: str
    text: str
    label: Label


def load_reviews(path: Path) -> list[Review]:
    reviews, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            review = Review(row["id"], row["text"], Label(row["sentiment"], frozenset(row["themes"])))
        except (json.JSONDecodeError, KeyError, ValueError) as error:
            raise ValueError(f"{path.name} line {number}: {error}") from error
        if review.id in seen:
            raise ValueError(f"{path.name} line {number}: duplicate id {review.id}")
        seen.add(review.id)
        reviews.append(review)
    return reviews


@dataclass
class ThemeScore:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class Evaluation:
    classifier: str
    reviews: int
    failed: list[str]
    sentiment_accuracy: float
    theme_micro_f1: float
    exact_theme_match: float
    per_theme: dict[str, ThemeScore]
    sentiment_confusion: dict[str, dict[str, int]]
    predictions: dict[str, Label] = field(repr=False)


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(classifier: Classifier, reviews: list[Review]) -> Evaluation:
    """Failed reviews are counted as wrong, never silently dropped."""
    predictions: dict[str, Label] = {}
    failed: list[str] = []
    for review in reviews:
        try:
            predictions[review.id] = classifier.classify(review.id, review.text)
        except ClassificationError:
            failed.append(review.id)

    tp, fp, fn = Counter(), Counter(), Counter()
    sentiment_hits = exact = 0
    confusion = {actual: {predicted: 0 for predicted in SENTIMENTS} for actual in SENTIMENTS}
    for review in reviews:
        predicted = predictions.get(review.id)
        if predicted is None:
            for theme in review.label.themes:
                fn[theme] += 1
            continue
        confusion[review.label.sentiment][predicted.sentiment] += 1
        sentiment_hits += predicted.sentiment == review.label.sentiment
        exact += predicted.themes == review.label.themes
        for theme in THEMES:
            actual_has, predicted_has = theme in review.label.themes, theme in predicted.themes
            tp[theme] += actual_has and predicted_has
            fp[theme] += predicted_has and not actual_has
            fn[theme] += actual_has and not predicted_has

    per_theme = {}
    for theme in THEMES:
        precision = tp[theme] / (tp[theme] + fp[theme]) if tp[theme] + fp[theme] else 0.0
        recall = tp[theme] / (tp[theme] + fn[theme]) if tp[theme] + fn[theme] else 0.0
        per_theme[theme] = ThemeScore(precision, recall, _f1(precision, recall), tp[theme] + fn[theme])

    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    micro_p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    n = len(reviews)
    return Evaluation(
        classifier=classifier.name,
        reviews=n,
        failed=failed,
        sentiment_accuracy=sentiment_hits / n if n else 0.0,
        theme_micro_f1=_f1(micro_p, micro_r),
        exact_theme_match=exact / n if n else 0.0,
        per_theme=per_theme,
        sentiment_confusion=confusion,
        predictions=predictions,
    )
