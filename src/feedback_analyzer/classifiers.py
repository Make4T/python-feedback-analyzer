"""Two classifiers with the same interface: ``classify(review_id, text) -> Label``.

* ``KeywordClassifier`` - a transparent rule-based baseline that needs no API.
* ``ClaudeClassifier`` - Claude with structured outputs. It can record its answers to a
  cassette file and replay them later, so an evaluation can be re-run without new API calls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from .taxonomy import THEMES, Label, output_schema

MODEL = "claude-opus-5-5"


class Classifier(Protocol):
    name: str

    def classify(self, review_id: str, text: str) -> Label: ...


class ClassificationError(RuntimeError):
    """The model did not return a usable label for one review."""


# --- keyword baseline -------------------------------------------------------------------------

KEYWORDS = {
    "bugs": r"crash|glitch|bug|broken|fell through|disappear|reset|doesn't work|don't work|don't unlock|out of sync|lost my progress",
    "performance": r"fps|frame rate|stutter|loading|runs |memory|freez|ping|lag|optimi|overheat|gpu",
    "difficulty": r"hard|easy|died|death|difficult|balanced|tries|checkpoint|unforgiving|fair",
    "multiplayer": r"co-?op|friend|lobby|lobbies|matchmaking|host|desync|solo|server|crossplay|players|partner|reconnect|voice chat",
    "controls": r"control|camera|stick|rebind|sensitivity|aiming|button|steering|keyboard|mouse|floaty|clunky",
    "content": r"more |only three|hours|afternoon|replay|dlc|new mode|longer|content|biomes",
    "audio_visual": r"sound|music|visual|graphic|texture|lighting|subtitle|looks|beautiful|gorgeous|stunning|whale|drones|creature design|ui text",
    "price_value": r"price|euros|refund|worth|sale|steal|spent",
    "story_atmosphere": r"story|lore|scar|terrif|horror|atmosphere|mood|creepy|tension|ending|diaries",
}
POSITIVE = r"best|great|love|genius|stunning|perfect|worth|impressive|fun|steal|recommended|precise|fair|clever|gorgeous|10|ten out of ten|beautiful"
NEGATIVE = r"crash|broken|bad|boring|cheap|too |never|can't|refund|not |muddy|drops|stutter|leak|clunky|forgettable|unplayable|doesn't|don't|lost|died|scream"


class KeywordClassifier:
    name = "keyword baseline"

    def classify(self, review_id: str, text: str) -> Label:
        lowered = text.lower()
        themes = frozenset(theme for theme, pattern in KEYWORDS.items() if re.search(pattern, lowered))
        positive = len(re.findall(POSITIVE, lowered))
        negative = len(re.findall(NEGATIVE, lowered))
        if positive and negative:
            sentiment = "mixed"
        elif negative:
            sentiment = "negative"
        elif positive:
            sentiment = "positive"
        else:
            sentiment = "mixed"
        return Label(sentiment, themes)


# --- Claude -----------------------------------------------------------------------------------

SYSTEM_PROMPT = """You label player reviews of a co-op underwater survival horror game for a game studio.

For each review return:
- sentiment: "positive", "negative" or "mixed" (clear praise and clear criticism together, or lukewarm).
- themes: every topic the review actually talks about, from this list. Return an empty list if none fits.

Themes:
""" + "\n".join(f"- {name}: {description}" for name, description in THEMES.items()) + """

Label what the player says, not what they might mean. A bug that causes stutter is both bugs and performance."""


def parse_label(payload: str) -> Label:
    """Validate the model's JSON. Structured outputs guarantee the shape; this is defence in depth."""
    try:
        data = json.loads(payload)
        return Label(data["sentiment"], frozenset(data["themes"]))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ClassificationError(f"invalid label from model: {error}") from error


class ClaudeClassifier:
    """Classifies one review per request.

    ``client`` is an ``anthropic.Anthropic`` instance (or a test double with the same
    ``beta.messages.create`` method). With ``replay`` set, answers come from the cassette only.
    """

    name = f"Claude ({MODEL})"

    def __init__(self, client=None, *, effort: str = "low", cassette: Path | None = None, replay: bool = False):
        self.client = client
        self.effort = effort
        self.cassette = cassette
        self.replay = replay
        self.recorded: dict[str, str] = {}
        if cassette and cassette.exists():
            self.recorded = json.loads(cassette.read_text(encoding="utf-8"))
        if replay and not cassette:
            raise ValueError("replay needs a cassette file")
        if not replay and client is None:
            raise ValueError("a live run needs an Anthropic client")

    def classify(self, review_id: str, text: str) -> Label:
        if self.replay:
            if review_id not in self.recorded:
                raise ClassificationError(f"{review_id} is not in the cassette")
            return parse_label(self.recorded[review_id])

        response = self.client.beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Review:\n{text}"}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": output_schema()}},
            # Server-side fallback: if a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise ClassificationError(f"{review_id}: the model declined to classify this review")
        if response.stop_reason == "max_tokens":
            raise ClassificationError(f"{review_id}: the reply was cut off at max_tokens")
        payload = next((block.text for block in response.content if block.type == "text"), None)
        if payload is None:
            raise ClassificationError(f"{review_id}: no text block in the reply")

        label = parse_label(payload)
        self.recorded[review_id] = payload
        return label

    def save_cassette(self) -> None:
        if self.cassette and not self.replay:
            self.cassette.parent.mkdir(parents=True, exist_ok=True)
            self.cassette.write_text(json.dumps(self.recorded, indent=2, sort_keys=True), encoding="utf-8")
