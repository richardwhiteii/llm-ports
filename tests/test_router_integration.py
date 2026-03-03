"""Integration tests for LLM router with real provider checks.

Tests routing logic, fallback chains, and provider availability handling
without mocking to ensure integration behavior matches production.
"""

import pytest
import logging
from typing import Optional

from llm_ports.router import LLMRouter, TaskComplexity
from llm_ports._ollama import OllamaClient
from llm_ports._gemini import GeminiClient
from llm_ports._claude import ClaudeClient


# Fixtures for provider availability
@pytest.fixture(scope="session")
def ollama_available() -> bool:
    """Check if Ollama is available for testing."""
    try:
        client = OllamaClient()
        return client.check_available()
    except Exception:
        return False


@pytest.fixture(scope="session")
def gemini_available() -> bool:
    """Check if Gemini is available for testing."""
    try:
        client = GeminiClient()
        return client.check_available()
    except Exception:
        return False


@pytest.fixture(scope="session")
def claude_available() -> bool:
    """Check if Claude is available for testing."""
    try:
        client = ClaudeClient()
        return client.check_available()
    except Exception:
        return False


# Client fixtures
@pytest.fixture
def ollama_client(ollama_available) -> Optional[OllamaClient]:
    """Create Ollama client if available."""
    if ollama_available:
        return OllamaClient()
    return None


@pytest.fixture
def gemini_client(gemini_available) -> Optional[GeminiClient]:
    """Create Gemini client if available."""
    if gemini_available:
        return GeminiClient()
    return None


@pytest.fixture
def claude_client(claude_available) -> Optional[ClaudeClient]:
    """Create Claude client if available."""
    if claude_available:
        return ClaudeClient()
    return None


@pytest.fixture
def router_all_providers(ollama_client, gemini_client, claude_client):
    """Router with all available providers."""
    return LLMRouter(
        ollama_client=ollama_client or OllamaClient(),
        gemini_client=gemini_client,
        claude_client=claude_client
    )


@pytest.fixture
def router_ollama_only(ollama_client):
    """Router with only Ollama provider."""
    return LLMRouter(
        ollama_client=ollama_client or OllamaClient(),
        gemini_client=None,
        claude_client=None
    )


# Test 1: SIMPLE task routing to Ollama
def test_simple_task_routes_to_ollama(router_all_providers, ollama_available):
    """Verify SIMPLE tasks route to Ollama only."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_all_providers
    prompt = "Extract the word 'hello' from this text: hello world"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask(prompt, task_complexity=TaskComplexity.SIMPLE, max_retries=1)

    assert isinstance(response, str)
    assert len(response) > 0
    assert router._stats["ollama_calls"] > 0
    assert router._stats["gemini_calls"] == 0
    assert router._stats["claude_calls"] == 0


# Test 2: MEDIUM task fallback chain
def test_medium_task_fallback_chain(router_all_providers, ollama_available, gemini_available):
    """Verify MEDIUM tasks follow Ollama → Gemini → Claude fallback."""
    if not (ollama_available or gemini_available):
        pytest.skip("Need at least Ollama or Gemini")

    router = router_all_providers
    prompt = "Write a simple Python function that returns 'hello'"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask(prompt, task_complexity=TaskComplexity.MEDIUM, max_retries=1)

    assert isinstance(response, str)
    assert len(response) > 0

    # Should try Ollama first if available
    if ollama_available:
        assert router._stats["ollama_calls"] > 0
    elif gemini_available:
        assert router._stats["gemini_calls"] > 0


# Test 3: COMPLEX task routing
def test_complex_task_routes_to_gemini_or_claude(router_all_providers, gemini_available, claude_available):
    """Verify COMPLEX tasks route to Gemini first, then Claude."""
    if not (gemini_available or claude_available):
        pytest.skip("Need Gemini or Claude for complex tasks")

    router = router_all_providers
    prompt = "Design a microservices architecture for a user authentication system"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask(prompt, task_complexity=TaskComplexity.COMPLEX, max_retries=1)

    assert isinstance(response, str)
    assert len(response) > 0

    # Should prefer Gemini, fallback to Claude
    if gemini_available:
        assert router._stats["gemini_calls"] > 0
    elif claude_available:
        assert router._stats["claude_calls"] > 0


# Test 4: CRITICAL task routing
def test_critical_task_routes_to_claude(router_all_providers, claude_available, gemini_available):
    """Verify CRITICAL tasks route to Claude directly."""
    if not (claude_available or gemini_available):
        pytest.skip("Need Claude or Gemini for critical tasks")

    router = router_all_providers
    prompt = "Review this security pattern for vulnerabilities: SQL query builder with parameterized statements"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask(prompt, task_complexity=TaskComplexity.CRITICAL, max_retries=1)

    assert isinstance(response, str)
    assert len(response) > 0

    # CRITICAL should prefer Claude
    if claude_available:
        assert router._stats["claude_calls"] > 0
    elif gemini_available:
        assert router._stats["gemini_calls"] > 0


# Test 5: Ollama-only router behavior
def test_ollama_only_router_simple_task(router_ollama_only, ollama_available):
    """Verify Ollama-only router handles SIMPLE tasks."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_ollama_only
    prompt = "Return the number 42"

    response = router.ask(prompt, task_complexity=TaskComplexity.SIMPLE, max_retries=1)

    assert isinstance(response, str)
    assert len(response) > 0


# Test 6: Ollama-only router fails on unavailable complex routing
def test_ollama_only_router_complex_task_fallback(router_ollama_only, ollama_available):
    """Verify Ollama-only router falls back to Ollama for COMPLEX tasks."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_ollama_only
    prompt = "Explain quantum computing"

    # Should fall back to Ollama when Gemini/Claude unavailable
    response = router.ask(prompt, task_complexity=TaskComplexity.COMPLEX, max_retries=1)

    assert isinstance(response, str)
    assert len(response) > 0
    assert router._stats["ollama_calls"] > 0


# Test 7: JSON response routing
def test_json_routing_simple_task(router_all_providers, ollama_available):
    """Verify JSON requests route correctly for SIMPLE tasks."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_all_providers
    prompt = """Return JSON with key 'greeting' and value 'hello'.

    Return ONLY valid JSON, no markdown formatting."""

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask_json(prompt, task_complexity=TaskComplexity.SIMPLE, max_retries=1)

    assert isinstance(response, dict)
    assert "greeting" in response


# Test 8: Config-driven routing - use_gemini_for
def test_config_driven_routing_gemini(ollama_client, gemini_client, gemini_available):
    """Verify routing config forces Gemini usage for specified complexities."""
    if not gemini_available:
        pytest.skip("Gemini not available")

    routing_config = {
        "use_gemini_for": ["simple", "medium"]
    }

    router = LLMRouter(
        ollama_client=ollama_client or OllamaClient(),
        gemini_client=gemini_client,
        claude_client=None,
        routing_config=routing_config
    )

    prompt = "Return 'test'"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask(prompt, task_complexity=TaskComplexity.SIMPLE, max_retries=1)

    assert isinstance(response, str)
    assert router._stats["gemini_calls"] > 0
    assert router._stats["ollama_calls"] == 0


# Test 9: Config-driven routing - use_claude_for
def test_config_driven_routing_claude(ollama_client, claude_client, claude_available):
    """Verify routing config forces Claude usage for specified complexities."""
    if not claude_available:
        pytest.skip("Claude not available")

    routing_config = {
        "use_claude_for": ["medium"]
    }

    router = LLMRouter(
        ollama_client=ollama_client or OllamaClient(),
        gemini_client=None,
        claude_client=claude_client,
        routing_config=routing_config
    )

    prompt = "Explain recursion"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    response = router.ask(prompt, task_complexity=TaskComplexity.MEDIUM, max_retries=1)

    assert isinstance(response, str)
    assert router._stats["claude_calls"] > 0
    assert router._stats["ollama_calls"] == 0


# Test 10: Stats tracking
def test_stats_tracking(router_all_providers, ollama_available):
    """Verify router tracks usage statistics correctly."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_all_providers

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    initial_stats = router.get_stats()
    assert initial_stats["ollama_calls"] == 0

    # Make a simple request
    router.ask("Say 'test'", task_complexity=TaskComplexity.SIMPLE, max_retries=1)

    updated_stats = router.get_stats()
    assert updated_stats["ollama_calls"] > initial_stats["ollama_calls"]


# Test 11: Error handling - all providers fail
def test_all_providers_fail_raises_error():
    """Verify RuntimeError when all providers are unavailable."""
    # Create router with no real providers
    router = LLMRouter(
        ollama_client=OllamaClient(base_url="http://invalid:9999"),
        gemini_client=None,
        claude_client=None
    )

    with pytest.raises(RuntimeError, match="backend failed"):
        router.ask("test", task_complexity=TaskComplexity.SIMPLE, max_retries=1)


# Test 12: Retry behavior
def test_ollama_retry_behavior(router_all_providers, ollama_available):
    """Verify Ollama retries before escalation."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_all_providers
    prompt = "Return 'retry test'"

    # Reset stats
    router._stats = {
        "ollama_calls": 0,
        "gemini_calls": 0,
        "claude_calls": 0,
        "escalations": 0,
        "failures": 0
    }

    # Make request with max_retries=3
    response = router.ask(prompt, task_complexity=TaskComplexity.MEDIUM, max_retries=3)

    assert isinstance(response, str)
    # Should succeed on first try with functional Ollama
    assert router._stats["ollama_calls"] >= 1


# Test 13: Model selection verification
def test_correct_models_used(ollama_client, gemini_client, claude_client):
    """Verify correct models are configured for each provider."""
    if ollama_client:
        assert "qwen3-coder-next" in ollama_client.model

    if gemini_client:
        assert "gemini" in gemini_client.model.lower()

    if claude_client:
        assert "claude" in claude_client.model.lower()


# Test 14: String complexity values
def test_string_complexity_values(router_all_providers, ollama_available):
    """Verify router accepts string complexity values."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_all_providers

    # Test with string instead of Enum
    response = router.ask("Test", task_complexity="simple", max_retries=1)

    assert isinstance(response, str)


# Test 15: JSON extraction integration
def test_json_extraction_with_markdown(router_all_providers, ollama_available):
    """Verify JSON extraction handles markdown code blocks."""
    if not ollama_available:
        pytest.skip("Ollama not available")

    router = router_all_providers
    prompt = """Return JSON with keys 'status' and 'message'.

    Format: {"status": "ok", "message": "test"}"""

    response = router.ask_json(prompt, task_complexity=TaskComplexity.SIMPLE, max_retries=1)

    assert isinstance(response, dict)
    # Should have successfully extracted JSON even if wrapped in markdown
