"""LLM Port definitions for hexagonal architecture.

Defines the interface contract that all LLM providers must satisfy.
Providers implement these protocols; the router consumes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Protocol, Union, runtime_checkable


@runtime_checkable
class LLMPort(Protocol):
    """Port: what the system needs from any LLM provider.

    All LLM adapters (Gemini, Claude, Ollama, etc.) must satisfy this
    interface. The router dispatches to providers through this contract,
    making provider swaps a config-only change.
    """

    def check_available(self) -> bool:
        """Check if this provider is reachable and configured."""
        ...

    def ask(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a text response from the LLM."""
        ...

    def ask_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Generate a JSON response, parsed into a Python object."""
        ...

    def stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        """Stream tokens from the LLM as a generator."""
        ...


@runtime_checkable
class StructuredOutputCapable(Protocol):
    """Optional capability: native JSON mode with schema validation.

    Providers that support constrained decoding (e.g., Gemini's
    response_mime_type="application/json") implement this protocol.
    The router checks for this capability via isinstance().
    """

    def ask_json_native(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        timeout: Optional[int] = None,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Generate JSON using the provider's native structured output mode."""
        ...


@dataclass
class ProviderRegistration:
    """A registered LLM provider with its routing metadata."""

    name: str  # e.g., "gemini", "claude", "ollama"
    client: LLMPort
    default_temperature: float = 0.1
