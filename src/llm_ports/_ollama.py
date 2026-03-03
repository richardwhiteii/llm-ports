"""Shared Ollama client for local LLM inference in sprint_runner pipeline."""

import json
import logging
import random
import time
from typing import Any, Optional, Dict, List, Union

from .json_extraction import extract_json_from_response

logger = logging.getLogger(__name__)

try:
    from ollama import Client as _OllamaSDK, ResponseError as _OllamaResponseError
    _OLLAMA_SDK_AVAILABLE = True
except ImportError:
    _OLLAMA_SDK_AVAILABLE = False


class OllamaClient:
    """Client for Ollama local LLM inference."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen3-coder-next:latest"):
        """Initialize Ollama client.

        Args:
            base_url: Ollama API base URL
            model: Default model to use
        """
        if not _OLLAMA_SDK_AVAILABLE:
            raise RuntimeError("ollama package required. Install with: pip install ollama")
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.max_retries = 3
        self.retry_delay = 2  # seconds
        self._client = _OllamaSDK(host=self.base_url)

    def check_available(self) -> bool:
        """Check if Ollama is running and model is available.

        Returns:
            True if Ollama is accessible and model exists
        """
        try:
            list_response = self._client.list()
            models = [m.model.split(":")[0] for m in list_response.models]
            model_base = self.model.split(":")[0]
            return model_base in models
        except Exception:
            return False

    def ask(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None
    ) -> str:
        """Send prompt to Ollama and get text response.

        Args:
            prompt: Input prompt
            model: Model to use (overrides default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response

        Raises:
            NotImplementedError: Module not yet implemented
        """
        use_model = model or self.model

        for attempt in range(self.max_retries):
            try:
                options = {
                    "temperature": temperature,
                    "num_ctx": 8192,
                    "num_predict": max_tokens if max_tokens else 8192,
                }
                response = self._client.generate(
                    model=use_model,
                    prompt=prompt,
                    stream=False,
                    options=options
                )
                return response.response

            except _OllamaResponseError as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Ollama API error: {e}")

            except Exception as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Ollama request failed: {e}")

        raise RuntimeError("Max retries exceeded")

    def ask_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1
    ) -> Union[Dict[str, Any], List[Any]]:
        """Send prompt to Ollama and parse JSON response.

        Args:
            prompt: Input prompt requesting JSON output
            model: Model to use (overrides default)
            temperature: Sampling temperature

        Returns:
            Parsed JSON response (dict or list)

        Raises:
            NotImplementedError: Module not yet implemented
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
        """Stream response from Ollama token by token.

        Args:
            prompt: Input prompt
            model: Model to use (overrides default)
            temperature: Sampling temperature

        Yields:
            Token strings as they are generated

        Raises:
            NotImplementedError: Module not yet implemented
        """
        use_model = model or self.model

        for attempt in range(self.max_retries):
            try:
                response = self._client.generate(
                    model=use_model,
                    prompt=prompt,
                    stream=True,
                    options={
                        "temperature": temperature,
                        "num_ctx": 8192,
                        "num_predict": 8192,
                    }
                )
                for chunk in response:
                    if chunk.response:
                        yield chunk.response
                return

            except _OllamaResponseError as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Ollama API error: {e}")

            except Exception as e:
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Ollama request failed: {e}")

        raise RuntimeError("Max retries exceeded")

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
