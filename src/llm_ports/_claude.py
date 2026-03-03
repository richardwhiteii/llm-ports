"""Claude API wrapper matching Ollama interface.

Provides Claude SDK integration with the same interface as OllamaClient
for seamless routing and escalation.
"""

import json
import logging
import random
import time
from typing import Optional, Dict, Any, List, Union

from .json_extraction import extract_json_from_response

logger = logging.getLogger(__name__)

try:
    import anthropic as _anthropic
    _ANTHROPIC_SDK_AVAILABLE = True
except ImportError:
    _ANTHROPIC_SDK_AVAILABLE = False


class ClaudeClient:
    """Client for Anthropic Claude API with Ollama-compatible interface."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-5-20250929"
    ):
        """Initialize Claude client.

        Args:
            api_key: Anthropic API key (reads from ANTHROPIC_API_KEY env if not provided)
            model: Default Claude model to use

        Raises:
            NotImplementedError: Requires Claude SDK integration
        """
        if not _ANTHROPIC_SDK_AVAILABLE:
            raise RuntimeError("anthropic package required. Install with: pip install anthropic")

        self.model = model
        self.max_retries = 3
        self.retry_delay = 2  # seconds
        self._client = _anthropic.Anthropic(api_key=api_key)

    def check_available(self) -> bool:
        """Check if Claude API is accessible and configured.

        Returns:
            True if anthropic SDK is available and API key is set
        """
        try:
            # Verify SDK is available and client was initialized
            if not _ANTHROPIC_SDK_AVAILABLE:
                return False
            # Check that the client has a valid API key configured
            return bool(self._client.api_key)
        except Exception:
            return False

    def ask(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None
    ) -> str:
        """Send prompt to Claude and get text response.

        Args:
            prompt: Input prompt
            model: Model to use (overrides default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response

        Raises:
            NotImplementedError: Requires Claude SDK integration
        """
        use_model = model or self.model
        messages = self._format_messages(prompt)

        for attempt in range(self.max_retries):
            try:
                response = self._client.messages.create(
                    model=use_model,
                    max_tokens=max_tokens or 4096,
                    temperature=temperature,
                    messages=messages
                )
                return response.content[0].text

            except _anthropic.APIError as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Claude API error: {e}")

            except Exception as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Claude request failed: {e}")

        raise RuntimeError("Max retries exceeded")

    def ask_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1
    ) -> Union[Dict[str, Any], List[Any]]:
        """Send prompt to Claude and parse JSON response.

        Args:
            prompt: Input prompt requesting JSON output
            model: Model to use (overrides default)
            temperature: Sampling temperature

        Returns:
            Parsed JSON response (dict or list)

        Raises:
            NotImplementedError: Requires Claude SDK integration
        """
        use_model = model or self.model
        response = self.ask(prompt, model=use_model, temperature=temperature)
        return self._extract_json(response)

    def stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1
    ):
        """Stream response from Claude token by token.

        Args:
            prompt: Input prompt
            model: Model to use (overrides default)
            temperature: Sampling temperature

        Yields:
            Token strings as they are generated

        Raises:
            NotImplementedError: Requires anthropic.Anthropic streaming implementation
        """
        use_model = model or self.model

        for attempt in range(self.max_retries):
            try:
                with self._client.messages.stream(
                    model=use_model,
                    max_tokens=4096,
                    temperature=temperature,
                    messages=self._format_messages(prompt)
                ) as stream:
                    for text in stream.text_stream:
                        yield text
                return

            except _anthropic.APIError as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Claude API error: {e}")

            except Exception as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Claude request failed: {e}")

        raise RuntimeError("Max retries exceeded")

    def _format_messages(self, prompt: str) -> list:
        """Format prompt as Claude messages array.

        Args:
            prompt: Plain text prompt

        Returns:
            List of message dicts for Claude API

        Raises:
            NotImplementedError: Message formatting requires Claude SDK conventions
        """
        return [{"role": "user", "content": prompt}]

    def _extract_json(self, text: str) -> Union[Dict[str, Any], List[Any]]:
        """Extract and parse JSON from text response.

        Args:
            text: Response text that may contain JSON

        Returns:
            Parsed JSON dict or list

        Raises:
            RuntimeError: If no valid JSON found
        """
        return extract_json_from_response(text)
