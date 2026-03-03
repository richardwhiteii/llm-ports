"""Test that on_llm_call callback fires correctly."""
import pytest
from llm_ports import LLMRouter, TaskComplexity

try:
    from llm_ports import OllamaClient
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False


@pytest.fixture
def ollama_client():
    if not HAS_OLLAMA:
        pytest.skip("ollama not installed")
    client = OllamaClient()
    if not client.check_available():
        pytest.skip("Ollama not running")
    return client


def test_on_llm_call_fires_on_success(ollama_client):
    """Verify callback receives correct args on a real Ollama call."""
    calls = []
    router = LLMRouter(ollama_client=ollama_client, on_llm_call=lambda **kw: calls.append(kw))
    router.ask("Say the word: pong", task_complexity=TaskComplexity.SIMPLE)
    assert len(calls) >= 1
    assert calls[0]["success"] is True
    assert calls[0]["provider"] == "ollama"


def test_no_callback_no_error(ollama_client):
    """Verify router works fine with no callback (default None)."""
    router = LLMRouter(ollama_client=ollama_client)
    result = router.ask("Say the word: pong", task_complexity=TaskComplexity.SIMPLE)
    assert "pong" in result.lower()


def test_callback_exception_swallowed(ollama_client):
    """Verify a failing callback doesn't break the router."""
    def bad_callback(**kw):
        raise RuntimeError("callback exploded")

    router = LLMRouter(ollama_client=ollama_client, on_llm_call=bad_callback)
    result = router.ask("Say the word: pong", task_complexity=TaskComplexity.SIMPLE)
    assert isinstance(result, str)
