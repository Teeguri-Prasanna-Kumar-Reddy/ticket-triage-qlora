"""Shared ticket-classification prompt and strict JSON output parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence


SYSTEM_PROMPT = (
    "You classify IT support tickets. Choose exactly one category from the "
    "allowed categories. Do not infer a priority when none is provided. "
    'Return only a JSON object with exactly these keys: "category" and '
    '"priority". Use JSON null for priority when priority labels are not '
    "available."
)


def build_messages(
    ticket: str,
    categories: Sequence[str],
    priority_labels: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Return the common chat messages used for training and inference."""
    category_list = ", ".join(categories)
    if not category_list:
        raise ValueError("At least one category is required.")

    priority_instruction = (
        "Priority labels: " + ", ".join(priority_labels) + "."
        if priority_labels
        else "Priority labels are not available; set priority to null."
    )
    user_prompt = (
        f"Allowed categories: {category_list}\n"
        f"{priority_instruction}\n"
        "Classify this ticket:\n"
        f"<ticket>\n{ticket.strip()}\n</ticket>"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def format_target(category: str, priority: str | None = None) -> str:
    """Serialize a training target as canonical JSON."""
    return json.dumps(
        {"category": category, "priority": priority},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_few_shot_messages(
    ticket: str,
    examples: Sequence[dict[str, str]],
    categories: Sequence[str],
    priority_labels: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Build demonstrations with the exact same input and output contract."""
    messages = [build_messages(ticket, categories, priority_labels)[0]]
    for example in examples:
        messages.extend(build_messages(example["text"], categories, priority_labels)[1:])
        messages.append(
            {
                "role": "assistant",
                "content": format_target(
                    example["category"],
                    example.get("priority") or None,
                ),
            }
        )
    messages.extend(build_messages(ticket, categories, priority_labels)[1:])
    return messages


@dataclass(frozen=True)
class ParsedPrediction:
    category: str | None
    priority: str | None
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.error is None


def parse_prediction(
    output: str,
    allowed_categories: Sequence[str],
    allowed_priorities: Sequence[str] | None = None,
) -> ParsedPrediction:
    """Parse and validate a model response; invalid responses remain errors."""
    text = output.strip()
    if text.startswith("```"):
        text = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", text, flags=re.I).strip()

    try:
        value: Any = json.loads(text)
    except json.JSONDecodeError:
        return ParsedPrediction(None, None, "invalid_json")

    if not isinstance(value, dict) or set(value) != {"category", "priority"}:
        return ParsedPrediction(None, None, "invalid_schema")

    category = value["category"]
    priority = value["priority"]
    if not isinstance(category, str) or category not in allowed_categories:
        return ParsedPrediction(None, None, "unknown_category")
    if priority is not None and (
        not isinstance(priority, str)
        or allowed_priorities is None
        or priority not in allowed_priorities
    ):
        return ParsedPrediction(None, None, "unknown_priority")
    return ParsedPrediction(category, priority)

