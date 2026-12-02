# Player Feedback Analyzer

Labels player reviews with Claude, one sentiment and any number of themes per review, and measures the labels
against hand-labelled data. It turns a pile of free-text feedback into numbers a team can act on: which problems
come up most, and which of them make players angry.

![Report](docs/report.png)

## What it shows

- **LLM output you can rely on.** Claude answers through structured outputs: a JSON schema with enums for the
  sentiment and the nine themes, so every reply has a valid shape. The code still validates each reply and treats a
  refusal, a reply cut off at `max_tokens` or a missing text block as a failed review, never as a silent guess.
- **Evaluation before claims.** 90 reviews of a fictional co-op survival game, written and labelled by hand for this
  project, split into a 60-review dev set and a 30-review test set. Failed reviews count as wrong.
- **An honest baseline.** A keyword classifier gives the LLM something to beat, and shows why a held-out set matters.
- **Cheap, repeatable runs.** A live run records Claude's answers to a cassette file; `--replay` re-scores them with no
  API calls. The tests and CI use a fake client, so they need no API key.

## Results

| classifier | sentiment accuracy | theme micro-F1 | exact theme set | failed |
| --- | --- | --- | --- | --- |
| keyword baseline - dev | 65.0% | 0.906 | 76.7% | 0 |
| keyword baseline - test | 50.0% | 0.590 | 33.3% | 0 |
| Claude (claude-opus-5-5) | *not run yet* | | | |

The keyword lists were written while looking at the dev set, and the test set was written after they were frozen.
The drop from 0.906 to 0.590 theme F1 is the overfitting a held-out set exists to expose. Rules tuned on the reviews
you can see do not carry over to new wording, which is the case for an LLM classifier.

The Claude row is empty because it needs an Anthropic API key and has not been run for this repository yet.
Running it is one command (below); the numbers will replace that row.

## How it works

```text
data/reviews_dev.jsonl   60 hand-labelled reviews   (keyword rules tuned here)
data/reviews_test.jsonl  30 hand-labelled reviews   (written after the rules were frozen)
        │
classifier.classify(id, text) -> Label(sentiment, themes)
   ├── KeywordClassifier      regular expressions per theme and sentiment
   └── ClaudeClassifier       claude-opus-5-5, structured output (JSON schema), effort "low",
                              server-side refusal fallback, record / replay cassette
        │
evaluate()   sentiment accuracy · theme micro-F1 · per-theme precision/recall · exact theme set
        │
reports/report.html · reports/results.md
```

## Run it

Python 3.10+:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

feedback-analyzer eval                                   # keyword baseline, no API key needed
python -m pytest -q
```

With an Anthropic API key (`$env:ANTHROPIC_API_KEY = "..."`):

```powershell
feedback-analyzer eval --claude --record runs/claude-opus-5-5.json   # 90 requests, answers saved
feedback-analyzer eval --claude --replay runs/claude-opus-5-5.json   # re-score, no API calls
```

A live run sends 90 short requests to Claude Opus 5.5 at effort `low`, a few hundred input tokens each. If a safety
classifier declines a request, the API retries it on a fallback model (`fallbacks: "default"`); a review that still
fails is reported, not guessed.

## Tests and CI

17 pytest tests cover the schema and label validation, the exact request sent to the API (model, schema, effort,
fallback), refusal / `max_tokens` / missing-text handling (mutation-checked), cassette record and replay, the metric
arithmetic on a hand-checked example, the bundled datasets and an offline CLI run. GitHub Actions runs them on Python
3.10 and 3.12 and runs the keyword baseline.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/feedback_analyzer/taxonomy.py` | Sentiments, themes, label validation, JSON schema |
| `src/feedback_analyzer/classifiers.py` | Keyword baseline and the Claude classifier |
| `src/feedback_analyzer/evaluate.py` | Dataset loading and metrics |
| `src/feedback_analyzer/report.py` | HTML and Markdown reports |
| `data/` | Dev and test reviews with hand labels |

## License

MIT
