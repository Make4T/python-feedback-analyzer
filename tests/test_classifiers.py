import json
from types import SimpleNamespace

import pytest

from feedback_analyzer.classifiers import (
    MODEL,
    ClassificationError,
    ClaudeClassifier,
    KeywordClassifier,
    parse_label,
)
from feedback_analyzer.taxonomy import SENTIMENTS, THEMES, Label, output_schema


class FakeMessages:
    """Stands in for client.beta.messages and records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


def reply(text=None, stop_reason="end_turn"):
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(stop_reason=stop_reason, content=content)


def fake_client(*replies):
    messages = FakeMessages(replies)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_schema_enums_match_the_taxonomy():
    schema = output_schema()
    assert schema["properties"]["sentiment"]["enum"] == list(SENTIMENTS)
    assert schema["properties"]["themes"]["items"]["enum"] == list(THEMES)
    assert schema["additionalProperties"] is False


def test_label_rejects_unknown_values():
    with pytest.raises(ValueError):
        Label("angry")
    with pytest.raises(ValueError):
        Label("negative", frozenset({"weather"}))


@pytest.mark.parametrize("payload", ["not json", '{"sentiment": "negative"}', '{"sentiment": "sad", "themes": []}',
                                     '{"sentiment": "negative", "themes": ["weather"]}'])
def test_parse_label_turns_bad_payloads_into_classification_errors(payload):
    with pytest.raises(ClassificationError):
        parse_label(payload)


def test_claude_request_uses_structured_output_and_fallback():
    client, messages = fake_client(reply('{"sentiment": "negative", "themes": ["bugs", "performance"]}'))
    label = ClaudeClassifier(client).classify("r1", "Stutters and crashes.")
    assert label == Label("negative", frozenset({"bugs", "performance"}))
    request = messages.requests[0]
    assert request["model"] == MODEL
    assert request["output_config"]["format"] == {"type": "json_schema", "schema": output_schema()}
    assert request["output_config"]["effort"] == "low"
    assert request["fallbacks"] == "default"
    assert "Stutters and crashes." in request["messages"][0]["content"]


VALID = '{"sentiment": "negative", "themes": []}'


@pytest.mark.parametrize(
    "bad, message",
    [(reply(VALID, "refusal"), "declined"), (reply(VALID, "max_tokens"), "max_tokens"), (reply(None), "no text block")],
)
def test_refusals_truncation_and_missing_text_are_errors(bad, message):
    # Even a parseable payload must not be trusted when the stop reason says the turn did not finish normally.
    client, _ = fake_client(bad)
    with pytest.raises(ClassificationError, match=message):
        ClaudeClassifier(client).classify("r1", "text")


def test_record_then_replay_makes_no_api_calls(tmp_path):
    cassette = tmp_path / "run.json"
    client, messages = fake_client(reply('{"sentiment": "positive", "themes": ["multiplayer"]}'))
    live = ClaudeClassifier(client, cassette=cassette)
    live.classify("r1", "Great co-op.")
    live.save_cassette()
    assert json.loads(cassette.read_text(encoding="utf-8")).keys() == {"r1"}

    replayed = ClaudeClassifier(None, cassette=cassette, replay=True)
    assert replayed.classify("r1", "ignored") == Label("positive", frozenset({"multiplayer"}))
    with pytest.raises(ClassificationError, match="not in the cassette"):
        replayed.classify("r2", "missing")
    assert len(messages.requests) == 1


def test_live_mode_needs_a_client_and_replay_needs_a_cassette():
    with pytest.raises(ValueError):
        ClaudeClassifier(None)
    with pytest.raises(ValueError):
        ClaudeClassifier(None, replay=True)


def test_keyword_baseline_examples():
    keyword = KeywordClassifier()
    assert keyword.classify("x", "It crashed twice and the fps is awful.").themes >= {"bugs", "performance"}
    assert keyword.classify("x", "Great co-op with friends!").sentiment == "positive"
