"""The label set: one sentiment and any number of themes per review."""

from __future__ import annotations

from dataclasses import dataclass, field

SENTIMENTS = ("positive", "mixed", "negative")

THEMES = {
    "bugs": "crashes, glitches, broken features, lost progress",
    "performance": "frame rate, stutter, loading times, memory, network latency",
    "difficulty": "challenge, balance, deaths, checkpoints, saves that punish failure",
    "multiplayer": "co-op, matchmaking, lobbies, desync, playing with or without friends",
    "controls": "movement feel, camera, input devices, key bindings, menus to operate tools",
    "content": "amount of content, length, replay value, requests for more maps or modes",
    "audio_visual": "graphics, lighting, art, music, sound design, subtitles, UI readability",
    "price_value": "price, refunds, sales, whether the game is worth the money",
    "story_atmosphere": "story, lore, tension, scares, mood",
}


@dataclass(frozen=True)
class Label:
    sentiment: str
    themes: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.sentiment not in SENTIMENTS:
            raise ValueError(f"unknown sentiment: {self.sentiment!r}")
        unknown = set(self.themes) - set(THEMES)
        if unknown:
            raise ValueError(f"unknown themes: {', '.join(sorted(unknown))}")


def output_schema() -> dict:
    """JSON schema for structured outputs: the API guarantees the reply matches it."""
    return {
        "type": "object",
        "properties": {
            "sentiment": {"type": "string", "enum": list(SENTIMENTS)},
            "themes": {"type": "array", "items": {"type": "string", "enum": list(THEMES)}},
        },
        "required": ["sentiment", "themes"],
        "additionalProperties": False,
    }
