"""Google Gemini API wrapper matching Ollama/Claude interface.

Provides Google Gemini SDK integration with the same interface as OllamaClient
and ClaudeClient for seamless routing and cost optimization.
"""

import concurrent.futures
import json
import logging
import random
import time
from typing import Optional, Dict, Any, List, Union

from .json_extraction import extract_json_from_response

logger = logging.getLogger(__name__)

try:
    from google import genai
    _GEMINI_SDK_AVAILABLE = True
except ImportError:
    _GEMINI_SDK_AVAILABLE = False


class GeminiClient:
    """Client for Google Gemini API with Ollama/Claude-compatible interface."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-3-flash-preview",
        request_timeout: int = 300
    ):
        """Initialize Gemini client.

        Args:
            api_key: Google API key (reads from GEMINI_API_KEY env if not provided)
            model: Default Gemini model to use (gemini-3-flash-preview or gemini-3-pro-preview)
            request_timeout: Request timeout in seconds (default: 120)

        Raises:
            RuntimeError: If google.genai package not available or API key missing
        """
        if not _GEMINI_SDK_AVAILABLE:
            raise RuntimeError("google-genai package required. Install with: pip install google-genai")

        import os

        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment")

        self.model = model
        self.max_retries = 3
        self.retry_delay = 2  # seconds
        self.request_timeout = request_timeout

        # Initialize client (timeout enforced via ThreadPoolExecutor in _call_with_timeout)
        self.client = genai.Client(
            api_key=self.api_key
        )
        logger.info(f"GeminiClient initialized with model={model}, max_retries={self.max_retries}, timeout={request_timeout}s")

    def _call_with_timeout(self, fn, *args, timeout=None, **kwargs):
        """Execute fn with a hard timeout using concurrent.futures.

        Safety net wrapper for Gemini API calls. The google.genai SDK has known bugs
        where timeout gets ignored, so this provides a hard timeout guarantee.

        Args:
            fn: Callable to execute
            *args: Positional arguments for fn
            timeout: Timeout in seconds (uses self.request_timeout if not provided)
            **kwargs: Keyword arguments for fn

        Returns:
            Result from fn

        Raises:
            TimeoutError: If fn exceeds timeout
        """
        effective_timeout = timeout or self.request_timeout
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fn, *args, **kwargs)
            try:
                return future.result(timeout=effective_timeout)
            except concurrent.futures.TimeoutError:
                raise TimeoutError(f"Gemini API call timed out after {effective_timeout}s")

    def check_available(self) -> bool:
        """Check if Gemini API is accessible and configured.

        Returns:
            True if google.genai SDK is available and API key is valid
        """
        try:
            if not _GEMINI_SDK_AVAILABLE:
                logger.debug("Gemini SDK not available")
                return False
            # Try listing models to verify API key works
            list(self.client.models.list())
            logger.debug("Gemini API check passed")
            return True
        except Exception as e:
            logger.warning(f"Gemini API check failed: {type(e).__name__}: {e}")
            return False

    # Note: Gemini 3 recommends temperature=1.0 (default) for optimal performance
    def ask(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None
    ) -> str:
        """Send prompt to Gemini and get text response.

        Args:
            prompt: Input prompt
            model: Model to use (overrides default)
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response

        Raises:
            RuntimeError: If API request fails after retries
        """
        use_model = model or self.model
        prompt_length = len(prompt)

        logger.debug(f"Gemini.ask() called with model={use_model}, temperature={temperature}, "
                    f"max_tokens={max_tokens or 4096}, prompt_length={prompt_length}")

        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Gemini API call attempt {attempt+1}/{self.max_retries}")
                config = {
                    "temperature": temperature,
                    "max_output_tokens": max_tokens or 4096,
                }

                response = self._call_with_timeout(
                    self.client.models.generate_content,
                    model=use_model,
                    contents=prompt,
                    config=config
                )
                response_length = len(response.text)
                logger.info(f"Gemini API call succeeded on attempt {attempt+1}/{self.max_retries} "
                           f"(model={use_model}, response_length={response_length})")
                return response.text

            except TimeoutError as e:
                logger.warning(f"Gemini API call attempt {attempt+1}/{self.max_retries} timed out: {e}")
                if attempt < self.max_retries - 1:
                    retry_delay_seconds = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    logger.debug(f"Retrying in {retry_delay_seconds:.1f}s")
                    time.sleep(retry_delay_seconds)
                    continue
                logger.error(f"Gemini API call timed out after {self.max_retries} attempts")
                raise RuntimeError(f"Gemini request timed out after {self.max_retries} attempts")
            except Exception as e:
                logger.warning(f"Gemini API call attempt {attempt+1}/{self.max_retries} failed: {type(e).__name__}: {e}")
                if attempt < self.max_retries - 1:
                    retry_delay_seconds = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    logger.debug(f"Retrying in {retry_delay_seconds:.1f}s")
                    time.sleep(retry_delay_seconds)
                    continue
                logger.error(f"Gemini API call failed after {self.max_retries} attempts: {e}")
                raise RuntimeError(f"Gemini request failed: {e}")

        logger.error("Gemini max retries exceeded")
        raise RuntimeError("Max retries exceeded")

    def ask_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 1.0
    ) -> Union[Dict[str, Any], List[Any]]:
        """Send prompt to Gemini and parse JSON response.

        Args:
            prompt: Input prompt requesting JSON output
            model: Model to use (overrides default)
            temperature: Sampling temperature

        Returns:
            Parsed JSON response (dict or list)

        Raises:
            RuntimeError: If JSON parsing fails
        """
        use_model = model or self.model
        prompt_length = len(prompt)

        logger.debug(f"Gemini.ask_json() called with model={use_model}, temperature={temperature}, prompt_length={prompt_length}")

        # Add JSON formatting instruction
        json_prompt = f"{prompt}\n\nRespond with valid JSON only, no markdown code blocks."

        response = self.ask(json_prompt, model=use_model, temperature=temperature)
        json_result = self._extract_json(response)
        result_type = f"keys={list(json_result.keys())}" if isinstance(json_result, dict) else f"list[{len(json_result)}]"
        logger.info(f"Gemini JSON parsing succeeded ({result_type})")
        return json_result

    def ask_json_native(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 1.0,
        timeout: Optional[int] = None
    ) -> Union[Dict[str, Any], List[Any]]:
        """Send prompt to Gemini with native JSON mode.

        Uses Gemini's built-in JSON mode for more reliable structured output
        instead of relying on prompt engineering.

        Args:
            prompt: Input prompt requesting JSON output
            schema: Optional JSON schema to enforce structure. Example:
                {
                    'type': 'object',
                    'properties': {
                        'name': {'type': 'string'},
                        'age': {'type': 'integer'}
                    },
                    'required': ['name', 'age']
                }
            model: Model to use (overrides default)
            temperature: Sampling temperature
            timeout: Timeout in seconds (overrides self.request_timeout)

        Returns:
            Parsed JSON response as dict

        Raises:
            RuntimeError: If JSON parsing fails after retries

        Example:
            >>> client = GeminiClient()
            >>> schema = {
            ...     'type': 'object',
            ...     'properties': {
            ...         'username': {'type': 'string'},
            ...         'age': {'type': 'integer'}
            ...     }
            ... }
            >>> result = client.ask_json_native(
            ...     "Generate a random user profile",
            ...     schema=schema
            ... )
            >>> print(result['username'])
        """
        use_model = model or self.model
        prompt_length = len(prompt)

        logger.debug(f"Gemini.ask_json_native() called with model={use_model}, temperature={temperature}, "
                    f"prompt_length={prompt_length}, schema={'provided' if schema else 'none'}")

        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Gemini native JSON API call attempt {attempt+1}/{self.max_retries}")
                config_dict = {
                    "temperature": temperature,
                    "response_mime_type": "application/json",
                }

                if schema:
                    config_dict["response_json_schema"] = schema

                response = self._call_with_timeout(
                    self.client.models.generate_content,
                    model=use_model,
                    contents=prompt,
                    config=config_dict,
                    timeout=timeout
                )

                json_result = json.loads(response.text)
                result_type = f"keys={list(json_result.keys())}" if isinstance(json_result, dict) else f"list[{len(json_result)}]"
                logger.info(f"Gemini native JSON API call succeeded on attempt {attempt+1}/{self.max_retries} "
                           f"(model={use_model}, {result_type})")
                return json_result

            except TimeoutError as e:
                logger.warning(f"Gemini native JSON attempt {attempt+1}/{self.max_retries} timed out: {e}")
                # Raise immediately on timeout — let the router escalate to Pro
                # instead of burning 900s retrying the same model
                raise RuntimeError(f"Gemini native JSON request timed out: {e}")
            except Exception as e:
                logger.warning(f"Gemini native JSON attempt {attempt+1}/{self.max_retries} failed: {type(e).__name__}: {e}")
                if attempt < self.max_retries - 1:
                    retry_delay_seconds = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    logger.debug(f"Retrying in {retry_delay_seconds:.1f}s")
                    time.sleep(retry_delay_seconds)
                    continue
                logger.error(f"Gemini native JSON request failed after {self.max_retries} attempts: {e}")
                raise RuntimeError(f"Gemini native JSON request failed: {e}")

        logger.error("Gemini native JSON max retries exceeded")
        raise RuntimeError("Max retries exceeded")

    def stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 1.0
    ):
        """Stream response from Gemini token by token.

        Args:
            prompt: Input prompt
            model: Model to use (overrides default)
            temperature: Sampling temperature

        Yields:
            Text chunks as they are generated

        Raises:
            RuntimeError: If streaming request fails after retries
        """
        use_model = model or self.model
        prompt_length = len(prompt)

        logger.debug(f"Gemini.stream() called with model={use_model}, temperature={temperature}, prompt_length={prompt_length}")

        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Gemini streaming API call attempt {attempt+1}/{self.max_retries}")
                config = {
                    "temperature": temperature,
                }

                chunk_count = 0
                # CORRECT: Use generate_content_stream() method
                for chunk in self.client.models.generate_content_stream(
                    model=use_model,
                    contents=prompt,
                    config=config
                ):
                    if chunk.text:
                        chunk_count += 1
                        yield chunk.text

                logger.info(f"Gemini streaming completed successfully on attempt {attempt+1}/{self.max_retries} "
                           f"(model={use_model}, chunks={chunk_count})")
                return

            except Exception as e:
                logger.warning(f"Gemini streaming attempt {attempt+1}/{self.max_retries} failed: {type(e).__name__}: {e}")
                if attempt < self.max_retries - 1:
                    retry_delay_seconds = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    logger.debug(f"Retrying in {retry_delay_seconds:.1f}s")
                    time.sleep(retry_delay_seconds)
                    continue
                logger.error(f"Gemini streaming failed after {self.max_retries} attempts: {e}")
                raise RuntimeError(f"Gemini streaming failed: {e}")

        logger.error("Gemini streaming max retries exceeded")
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
