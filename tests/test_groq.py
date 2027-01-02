import io
import json
from unittest.mock import patch

import pytest

from app.config import Settings
from app.generation import GenerationError
from app.groq import GroqGenerator


def generator():
    provider = GroqGenerator.__new__(GroqGenerator)
    provider.key = "synthetic-test-key"
    provider.settings = Settings(groq_model="example-test-model")
    provider.input_limit = 100
    provider.tokens = len
    return provider


def test_successful_completion_is_returned():
    payload = {"choices": [{"finish_reason": "stop", "message": {"content": "E1"}}]}
    with patch("app.groq.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
        assert generator().generate("question") == "E1"


@pytest.mark.parametrize("choice", [
    {"finish_reason": "length", "message": {"content": "E1"}},
    {"finish_reason": "content_filter", "message": {"content": "E1"}},
    {"finish_reason": "tool_calls", "message": {"content": "E1"}},
    {"message": {"content": "E1"}},
    {"finish_reason": "stop", "message": {"content": "   "}},
    {"finish_reason": "stop", "message": {"content": None}},
    None,
])
def test_reject_incomplete_or_invalid_completion(choice):
    payload = {"choices": [choice]}
    with patch("app.groq.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
        with pytest.raises(GenerationError, match="unavailable or invalid"):
            generator().generate("question")
