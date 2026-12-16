import json

from src.prompts import build_messages, format_target, parse_prediction
from src.data_prep import clean_text


LABELS = ["Fileservice", "Software"]


def test_prompt_includes_choices_and_ticket():
    messages = build_messages("VPN fails", LABELS)
    assert messages[0]["role"] == "system"
    assert "Fileservice, Software" in messages[1]["content"]
    assert "<ticket>\nVPN fails\n</ticket>" in messages[1]["content"]
    assert "set priority to null" in messages[1]["content"]


def test_target_is_strict_json_with_null_priority():
    target = format_target("Software")
    assert json.loads(target) == {"category": "Software", "priority": None}


def test_parser_accepts_json_fence_and_validates_labels():
    parsed = parse_prediction('```json\n{"category":"Software","priority":null}\n```', LABELS)
    assert parsed.valid
    assert parsed.category == "Software"
    assert parsed.priority is None


def test_parser_marks_malformed_or_unknown_output_invalid():
    assert parse_prediction("not json", LABELS).error == "invalid_json"
    assert (
        parse_prediction('{"category":"Unknown","priority":null}', LABELS).error
        == "unknown_category"
    )
    assert (
        parse_prediction('{"category":"Software","priority":"urgent"}', LABELS).error
        == "unknown_priority"
    )


def test_text_cleaner_redacts_contact_and_approver_fields():
    cleaned = clean_text("Approver = Example Person; reply to person@example.org")
    assert "Example Person" not in cleaned
    assert "person@example.org" not in cleaned
    assert "[REDACTED]" in cleaned
    assert "[EMAIL]" in cleaned

