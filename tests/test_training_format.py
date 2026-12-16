from src.train_qlora import build_training_text


class FakeTokenizer:
    @staticmethod
    def apply_chat_template(messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is False
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def test_training_text_ends_with_category_and_null_priority():
    text = build_training_text(
        {"text": "Cannot access VPN", "category": "Software", "priority": ""},
        ["Software", "Fileservice"],
        FakeTokenizer(),
    )
    assert text.endswith('assistant: {"category":"Software","priority":null}')
