"""LLM request router with Ollama-first, Gemini-middle, Claude fallback strategy.

Intelligently routes LLM requests to Ollama for simple tasks, escalates to Gemini
for medium/complex tasks, and uses Claude for critical reasoning or when others fail.
"""

import json
import logging
import random
import time
from typing import Callable, Generator, Optional, Dict, Any, List, Union
from enum import Enum

from .port import LLMPort, ProviderRegistration, StructuredOutputCapable
from ._agent_sdk import AgentSDKClient

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Rough token count estimation (1 token ≈ 4 chars)."""
    return len(text) // 4


class TaskComplexity(Enum):
    """Task complexity levels for routing decisions."""

    SIMPLE = "simple"          # Basic text extraction, formatting
    MEDIUM = "medium"          # Code generation, simple refactoring
    COMPLEX = "complex"        # Architecture design, complex debugging
    CRITICAL = "critical"      # Security analysis, production fixes


class LLMRouter:
    """Routes LLM requests: Ollama first, Gemini middle, Claude fallback."""

    def __init__(
        self,
        ollama_client: "OllamaClient",
        claude_client: "Optional[ClaudeClient]" = None,
        gemini_client: "Optional[GeminiClient]" = None,
        agent_sdk_client: Optional[AgentSDKClient] = None,
        routing_config: Optional[Dict[str, Any]] = None,
        on_llm_call: Optional[Callable[..., None]] = None,
    ):
        """Initialize router with LLM clients.

        Args:
            ollama_client: OllamaClient instance
            claude_client: Optional ClaudeClient instance (for escalation)
            gemini_client: Optional GeminiClient instance (middle tier)
            routing_config: Optional routing configuration with use_gemini_for/use_claude_for lists
            on_llm_call: Optional callback invoked after each LLM call with call metadata

        Raises:
            NotImplementedError: Requires client initialization
        """
        # Keep backward-compat attributes
        self.ollama = ollama_client
        self.claude = claude_client
        self.gemini = gemini_client
        self.agent_sdk = agent_sdk_client
        self._on_llm_call = on_llm_call

        # Build provider registry
        self._providers: Dict[str, ProviderRegistration] = {}
        if ollama_client:
            if not isinstance(ollama_client, LLMPort):
                raise TypeError(f"{type(ollama_client).__name__} does not satisfy LLMPort protocol")
            self._providers["ollama"] = ProviderRegistration("ollama", ollama_client, default_temperature=0.1)
        if gemini_client:
            if not isinstance(gemini_client, LLMPort):
                raise TypeError(f"{type(gemini_client).__name__} does not satisfy LLMPort protocol")
            self._providers["gemini"] = ProviderRegistration("gemini", gemini_client, default_temperature=1.0)
        if claude_client:
            if not isinstance(claude_client, LLMPort):
                raise TypeError(f"{type(claude_client).__name__} does not satisfy LLMPort protocol")
            self._providers["claude"] = ProviderRegistration("claude", claude_client, default_temperature=0.1)
        if agent_sdk_client:
            if not isinstance(agent_sdk_client, LLMPort):
                raise TypeError(f"{type(agent_sdk_client).__name__} does not satisfy LLMPort protocol")
            self._providers["agent_sdk"] = ProviderRegistration("agent_sdk", agent_sdk_client, default_temperature=0.1)

        # Dynamic stats based on registered providers
        self._stats = {f"{name}_calls": 0 for name in self._providers}
        self._stats["total_calls"] = 0
        self._stats["escalations"] = 0
        self._stats["failures"] = 0

        self.routing_config = routing_config or {}

        # Log which backends are available
        available_backends = []
        if ollama_client:
            available_backends.append("Ollama")
        if gemini_client:
            available_backends.append("Gemini")
        if claude_client:
            available_backends.append("Claude")
        if agent_sdk_client:
            available_backends.append("AgentSDK")

        logger.info(f"LLMRouter initialized with backends: {', '.join(available_backends)}")

        from .port import LLMPort as _LLMPort
        assert isinstance(self, _LLMPort), "LLMRouter must satisfy LLMPort protocol"
        logger.debug(f"Backend availability check: Ollama={ollama_client.check_available() if ollama_client else False}, "
                    f"Gemini={gemini_client.check_available() if gemini_client else False}, "
                    f"Claude={claude_client.check_available() if claude_client else False}, "
                    f"AgentSDK={agent_sdk_client.check_available() if agent_sdk_client else False}")

        # Log routing config if present
        if self.routing_config:
            logger.info(f"Routing config: use_gemini_for={self.routing_config.get('use_gemini_for', [])}, "
                       f"use_claude_for={self.routing_config.get('use_claude_for', [])}")

    @property
    def agent_sdk_client(self):
        """Expose Agent SDK client for direct use (e.g., AC verification with tools)."""
        return self.agent_sdk

    @staticmethod
    def _model_compatible_with_provider(model: Optional[str], provider_name: str) -> bool:
        """Return False if the model name clearly belongs to a different provider.

        Detection rules:
        - "gemini-*" models belong to gemini only → skip ollama/claude
        - "claude-*" / "claude_*" models belong to claude only → skip ollama/gemini
        - Ollama models use short names or "name:tag" format → skip gemini/claude

        Returns True (compatible) when the model is None or the affinity is unknown.
        """
        if model is None:
            return True

        # agent_sdk accepts any model name (ignores it, uses subscription model)
        if provider_name == "agent_sdk":
            return True

        model_lower = model.lower()

        if model_lower.startswith("gemini-"):
            return provider_name == "gemini"

        if model_lower.startswith("claude-") or model_lower.startswith("claude_"):
            return provider_name in ("claude", "agent_sdk")

        # Ollama-style model: no cloud-provider prefix, often has ":" tag separator
        # and never has a "-preview" / "-exp" suffix typical of cloud models.
        # Treat it as Ollama-only when it looks like an Ollama model.
        if ":" in model_lower or (
            not model_lower.startswith("gemini-")
            and not model_lower.startswith("claude-")
            and "-preview" not in model_lower
            and "-exp" not in model_lower
        ):
            return provider_name == "ollama"

        # Unknown format — allow all providers to try
        return True

    def _normalize_complexity_list(self, complexity_list: List[str]) -> List[str]:
        """Normalize complexity values to lowercase for case-insensitive comparison.

        Args:
            complexity_list: List of complexity strings (may be mixed case)

        Returns:
            List of lowercase complexity strings
        """
        return [c.lower() for c in complexity_list]

    def _get_backend_order(self, complexity: str) -> List[str]:
        """Get ordered list of backends to try for given complexity.

        Supports three config formats:
        1. "backend_order": ["gemini", "ollama", "claude"] - global order for all complexities
        2. "routing": {"simple": ["ollama"], "medium": ["gemini", "ollama"], ...} - per-complexity order
        3. Legacy "use_gemini_for"/"use_claude_for" - converted to backend order

        Args:
            complexity: Task complexity level (simple, medium, complex, critical) - lowercase

        Returns:
            Ordered list of backend names to try (e.g., ["gemini", "ollama", "claude"])
        """
        # Format 1: Global backend_order (simplest - same order for all complexities)
        if "backend_order" in self.routing_config:
            return [b.lower() for b in self.routing_config["backend_order"]]

        # Format 2: Per-complexity routing map
        if "routing" in self.routing_config:
            routing_map = self.routing_config["routing"]
            if complexity in routing_map:
                return [b.lower() for b in routing_map[complexity]]

        # Format 3: Legacy config with use_gemini_for/use_claude_for
        use_gemini_for = self._normalize_complexity_list(self.routing_config.get("use_gemini_for", []))
        use_claude_for = self._normalize_complexity_list(self.routing_config.get("use_claude_for", []))

        # Build order from legacy config
        order = []
        if complexity in use_claude_for:
            order.append("claude")
        if complexity in use_gemini_for:
            order.append("gemini")

        # If legacy config specified preferences, return them
        if order:
            # Add remaining backends as fallbacks
            for backend in self._providers.keys():
                if backend not in order:
                    order.append(backend)
            return order

        # Default routing logic (no config specified)
        # Build default order based on available providers
        default_order_map = {
            "simple": ["ollama", "gemini", "claude", "agent_sdk"],
            "medium": ["ollama", "gemini", "claude", "agent_sdk"],
            "complex": ["gemini", "claude", "ollama", "agent_sdk"],
            "critical": ["claude", "gemini", "ollama", "agent_sdk"],
        }

        # Filter to only include registered providers
        base_order = default_order_map.get(complexity, default_order_map["medium"])
        filtered_order = [p for p in base_order if p in self._providers]

        # Ensure all providers are in the list (for fallback)
        for provider in self._providers:
            if provider not in filtered_order:
                filtered_order.append(provider)

        return filtered_order

    def _get_ordered_providers(self, complexity: str) -> List[ProviderRegistration]:
        """Get providers ordered by routing config for given complexity.

        Args:
            complexity: Task complexity level (simple, medium, complex, critical) - lowercase

        Returns:
            List of ProviderRegistration objects in order to try
        """
        backend_names = self._get_backend_order(complexity)
        providers = []
        for name in backend_names:
            if name in self._providers:
                providers.append(self._providers[name])
        return providers

    def _get_preferred_backend(self, complexity: str) -> Optional[str]:
        """Determine preferred backend based on config and complexity.

        Args:
            complexity: Task complexity level (simple, medium, complex, critical) - lowercase

        Returns:
            Backend name ("ollama", "gemini", "claude", "agent_sdk") or None if no available backend
        """
        # Get ordered list of backends to try
        backend_order = self._get_backend_order(complexity)

        # Return first available backend from the ordered list
        for backend in backend_order:
            if backend in self._providers:
                return backend

        return None

    def check_available(self) -> bool:
        """Returns True if at least one provider is available."""
        return any(
            reg.client.check_available()
            for reg in self._providers.values()
        )

    def stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        """Delegate to first available provider that supports streaming."""
        for reg in self._providers.values():
            if reg.client.check_available() and hasattr(reg.client, 'stream'):
                yield from reg.client.stream(prompt, model=model, temperature=temperature)
                return
        raise RuntimeError("No LLM provider available for streaming")

    def ask(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        *,
        task_complexity: "str | TaskComplexity" = "medium",
        max_retries: int = 2,
    ) -> str:
        """Send prompt to appropriate LLM with fallback logic.

        Args:
            prompt: Input prompt
            task_complexity: Complexity level (simple, medium, complex, critical)
            temperature: Sampling temperature
            max_retries: Number of retries before escalation

        Returns:
            Generated text response

        Routing strategy:
            SIMPLE → Ollama only
            MEDIUM → Ollama → Gemini → Claude
            COMPLEX → Gemini → Claude
            CRITICAL → Claude directly

        Raises:
            RuntimeError: If all LLM backends fail
        """
        # Extract string value from Enum or use string directly
        # Handle both TaskComplexity enum and string complexity values
        if hasattr(task_complexity, 'value'):
            complexity_val = task_complexity.value
        elif isinstance(task_complexity, str):
            complexity_val = task_complexity
        else:
            # Fallback: convert to string
            complexity_val = str(task_complexity).lower()

        prompt_length = len(prompt)

        logger.debug(f"Router.ask() called with complexity={complexity_val}, temperature={temperature}, prompt_length={prompt_length}")

        # Get ordered providers for this complexity
        providers = self._get_ordered_providers(complexity_val)
        provider_names = [p.name for p in providers]
        logger.info(f"Backend order for {complexity_val.upper()} task: {' → '.join(provider_names)}")

        # Try each provider in order
        last_error = None
        for idx, provider in enumerate(providers):
            # Skip unavailable providers
            if not provider.client.check_available():
                logger.debug(f"Skipping {provider.name.capitalize()} (unavailable)")
                continue

            # Track escalation (moving to next backend after first)
            if idx > 0:
                self._stats["escalations"] += 1
                logger.info(f"Escalating to {provider.name.upper()} after previous backend(s) failed")

            # Track call timing
            start_time = time.time()

            try:
                logger.debug(f"Trying {provider.name.capitalize()} for {complexity_val.upper()} task")
                response = provider.client.ask(prompt, temperature=temperature)

                latency_ms = (time.time() - start_time) * 1000

                self._stats[f"{provider.name}_calls"] = self._stats.get(f"{provider.name}_calls", 0) + 1
                self._stats["total_calls"] = self._stats.get("total_calls", 0) + 1

                if response and response.strip():
                    logger.info(f"{provider.name.capitalize()} succeeded for {complexity_val.upper()} task (response_length={len(response)})")

                    # Track successful LLM call
                    self._track_llm_call_metric(
                        provider=provider.name,
                        model=getattr(provider.client, 'model', None) or 'unknown',
                        prompt=prompt,
                        response_length=len(response),
                        latency_ms=latency_ms,
                        success=True,
                        complexity=complexity_val,
                        temperature=temperature,
                        response_text=response,
                    )

                    return response
                logger.warning(f"{provider.name.capitalize()} returned empty response")

                # Track empty response as failure
                self._track_llm_call_metric(
                    provider=provider.name,
                    model=getattr(provider.client, 'model', None) or 'unknown',
                    prompt=prompt,
                    response_length=0,
                    latency_ms=latency_ms,
                    success=False,
                    error="Empty response",
                    complexity=complexity_val,
                    temperature=temperature,
                    response_text="",
                )

            except Exception as e:
                latency_ms = (time.time() - start_time) * 1000
                last_error = e
                logger.warning(f"{provider.name.capitalize()} failed for {complexity_val.upper()} task: {type(e).__name__}: {e}")
                self._stats["escalations"] = self._stats.get("escalations", 0) + 1

                # Track failed LLM call
                self._track_llm_call_metric(
                    provider=provider.name,
                    model=getattr(provider.client, 'model', None) or 'unknown',
                    prompt=prompt,
                    response_length=0,
                    latency_ms=latency_ms,
                    success=False,
                    error=str(e),
                    complexity=complexity_val,
                    temperature=temperature,
                    response_text="",
                    metadata={"error_type": type(e).__name__},
                )

                continue

        # All providers exhausted - raise final error
        if last_error:
            self._stats["failures"] = self._stats.get("failures", 0) + 1
            logger.error(f"All backends failed for {complexity_val.upper()} task. Last error: {type(last_error).__name__}: {last_error}")
            raise RuntimeError(f"All LLM backend failed for {complexity_val.upper()} task. Last error: {last_error}")
        else:
            # No providers were available
            self._stats["failures"] = self._stats.get("failures", 0) + 1
            logger.error(f"No LLM backends available for {complexity_val.upper()} task")
            raise RuntimeError(f"All LLM backend failed for {complexity_val.upper()} task. No providers available. Requested order: {' → '.join(provider_names)}")

    def _legacy_fallback_logic(self, complexity_val, prompt, temperature, max_retries):
        """Legacy fallback logic - kept for reference but not used.

        This code is replaced by the new backend_order-based routing above.
        """
        # SIMPLE: Don't escalate, fail fast
        if complexity_val == "simple":
            self._stats["failures"] = self._stats.get("failures", 0) + 1
            logger.error("SIMPLE task failed: Ollama unavailable or exhausted retries, no escalation allowed")
            raise RuntimeError("Ollama backend failed for simple task")

        # MEDIUM: Try Gemini next
        if self.gemini and self.gemini.check_available():
            logger.debug(f"Escalating MEDIUM task from Ollama to Gemini")
            try:
                self._stats["escalations"] = self._stats.get("escalations", 0) + 1
                self._stats["gemini_calls"] = self._stats.get("gemini_calls", 0) + 1
                response = self.gemini.ask(prompt, temperature=temperature)
                logger.info(f"Gemini succeeded after Ollama failure for MEDIUM task (response_length={len(response)})")
                return response
            except Exception as e:
                logger.warning(f"Gemini failed for MEDIUM task after Ollama failure: {type(e).__name__}: {e}, falling back to Claude")

        # Final fallback to Claude
        if self.claude and self.claude.check_available():
            logger.debug(f"Final escalation of MEDIUM task to Claude")
            self._stats["escalations"] = self._stats.get("escalations", 0) + 1
            self._stats["claude_calls"] = self._stats.get("claude_calls", 0) + 1
            try:
                response = self.claude.ask(prompt, temperature=temperature)
                logger.info(f"Claude succeeded as final fallback for MEDIUM task (response_length={len(response)})")
                return response
            except Exception as e:
                logger.error(f"Claude failed as final fallback for MEDIUM task: {type(e).__name__}: {e}")
                raise

        self._stats["failures"] = self._stats.get("failures", 0) + 1
        logger.error(f"All LLM backend failed for {complexity_val.upper()} task")
        raise RuntimeError("All LLM backends failed")

    def _format_json_response_info(self, response: Union[Dict[str, Any], List[Any]]) -> str:
        """Format JSON response info for logging.

        Args:
            response: JSON response (dict or list)

        Returns:
            Formatted string describing the response
        """
        if isinstance(response, dict):
            return f"keys={list(response.keys())}"
        elif isinstance(response, list):
            return f"list with {len(response)} items"
        else:
            return f"type={type(response).__name__}"

    def ask_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.1,
        *,
        task_complexity: "str | TaskComplexity" = "medium",
        max_retries: int = 2,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Send prompt to appropriate LLM and parse JSON response.

        Args:
            prompt: Input prompt requesting JSON output
            task_complexity: Complexity level
            temperature: Sampling temperature
            max_retries: Number of retries before escalation
            model: Optional model override (e.g., 'gemini-3-pro-preview')

        Returns:
            Parsed JSON response (dict or list)

        Routing strategy:
            SIMPLE → Ollama only
            MEDIUM → Ollama → Gemini → Claude
            COMPLEX → Gemini → Claude
            CRITICAL → Claude directly

        Raises:
            RuntimeError: If all LLM backends fail
        """
        # Extract string value from Enum or use string directly
        # Handle both TaskComplexity enum and string complexity values
        if hasattr(task_complexity, 'value'):
            complexity_val = task_complexity.value
        elif isinstance(task_complexity, str):
            complexity_val = task_complexity
        else:
            # Fallback: convert to string
            complexity_val = str(task_complexity).lower()

        prompt_length = len(prompt)

        logger.debug(f"Router.ask_json() called with complexity={complexity_val}, temperature={temperature}, prompt_length={prompt_length}")

        # Get ordered providers for this complexity
        providers = self._get_ordered_providers(complexity_val)
        provider_names = [p.name for p in providers]
        logger.debug(f"Provider order for {complexity_val.upper()} JSON task: {' → '.join(provider_names)}")

        # Try each provider in order
        last_error = None
        for idx, provider in enumerate(providers):
            # Skip unavailable providers
            if not provider.client.check_available():
                logger.debug(f"Skipping {provider.name.capitalize()} (unavailable)")
                continue

            # Skip providers that are incompatible with the explicit model override
            if not self._model_compatible_with_provider(model, provider.name):
                logger.debug(f"Skipping {provider.name.capitalize()} (model '{model}' is not compatible with this provider)")
                continue

            # Track escalation (moving to next backend after first)
            if idx > 0:
                self._stats["escalations"] = self._stats.get("escalations", 0) + 1
                logger.info(f"Escalating to {provider.name.upper()} after previous backend(s) failed")

            # Per-provider retry with error enrichment and model escalation
            max_provider_retries = 3
            last_provider_error = None
            current_prompt = prompt  # Start with original prompt

            for retry in range(max_provider_retries):
                try:
                    kwargs = {"temperature": temperature}
                    current_model = model or getattr(provider.client, 'model', 'default')

                    # Model escalation on 3rd attempt (gemini only)
                    if retry >= 2 and provider.name == "gemini" and not model:
                        kwargs["model"] = "gemini-3-pro-preview"
                        current_model = "gemini-3-pro-preview"
                        logger.info(f"Escalating to gemini-3-pro-preview after {retry} failures")
                    elif model:
                        kwargs["model"] = model

                    logger.debug(f"Trying {provider.name.capitalize()} for {complexity_val.upper()} JSON task (attempt {retry+1}/{max_provider_retries}, model={current_model})")
                    response = provider.client.ask_json(current_prompt, **kwargs)
                    self._stats[f"{provider.name}_calls"] = self._stats.get(f"{provider.name}_calls", 0) + 1
                    self._stats["total_calls"] = self._stats.get("total_calls", 0) + 1
                    logger.info(f"{provider.name.capitalize()} succeeded for {complexity_val.upper()} JSON task on attempt {retry+1} ({self._format_json_response_info(response)}, model={current_model})")
                    # Detect API error responses masquerading as success
                    if isinstance(response, dict) and response.get("type") == "error":
                        error_msg = response.get("error", {}).get("message", str(response))
                        raise RuntimeError(f"LLM returned API error: {error_msg}")
                    return response
                except Exception as e:
                    last_provider_error = e
                    logger.warning(f"{provider.name.capitalize()} JSON attempt {retry+1}/{max_provider_retries} failed: {type(e).__name__}: {e}")

                    # Enrich prompt with error context for next retry
                    error_context = f"\n\n[RETRY CONTEXT: Previous attempt failed with: {type(e).__name__}: {str(e)[:200]}. Please try again, ensuring complete valid JSON output.]"
                    current_prompt = prompt + error_context

                    if retry < max_provider_retries - 1:
                        delay = 2 * (2 ** retry) + random.uniform(0, 1)
                        logger.info(f"Retrying in {delay:.1f}s with enriched prompt")
                        time.sleep(delay)
                    continue

            # All retries for this provider exhausted
            last_error = last_provider_error
            continue  # Move to next provider

        # All providers exhausted - raise final error
        self._stats["failures"] = self._stats.get("failures", 0) + 1
        logger.error(f"All LLM backend failed for {complexity_val.upper()} JSON task")
        raise RuntimeError(f"All LLM backend failed for {complexity_val.upper()} JSON task. Last error: {last_error}")

    def ask_json_native(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        timeout: Optional[int] = None,
        *,
        task_complexity: "str | TaskComplexity" = "medium",
        max_retries: int = 2,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Send prompt with native JSON mode and schema enforcement.

        Uses Gemini's ask_json_native() for guaranteed structured output.
        Falls back to ask_json() for backends that don't support native JSON mode.

        Args:
            prompt: Input prompt requesting JSON output
            schema: JSON schema to enforce structure (required for native mode)
            task_complexity: Complexity level
            temperature: Sampling temperature
            max_retries: Number of retries before escalation
            model: Optional model override (e.g., 'gemini-3-pro-preview')
            timeout: Timeout in seconds (overrides provider default)

        Returns:
            Parsed JSON response as dict

        Routing strategy:
            Prefers Gemini (has native JSON mode support)
            Falls back to Claude/Ollama with ask_json()

        Raises:
            RuntimeError: If all LLM backends fail
        """
        # Extract string value from Enum or use string directly
        # Handle both TaskComplexity enum and string complexity values
        if hasattr(task_complexity, 'value'):
            complexity_val = task_complexity.value
        elif isinstance(task_complexity, str):
            complexity_val = task_complexity
        else:
            # Fallback: convert to string
            complexity_val = str(task_complexity).lower()

        prompt_length = len(prompt)

        # Pre-classify large prompts — bypass Flash and go directly to Pro
        _token_estimate = estimate_tokens(prompt)
        _large_prompt_model: Optional[str] = None
        if _token_estimate > 5000:
            _large_prompt_model = "gemini-3-pro-preview"
            logging.info(f"Large prompt ({_token_estimate} tokens) — routing directly to gemini-3-pro-preview")

        logger.debug(f"Router.ask_json_native() called with complexity={complexity_val}, temperature={temperature}, "
                    f"prompt_length={prompt_length}, tokens_estimate={_token_estimate}, schema={'provided' if schema else 'none'}")

        # Get ordered providers for this complexity
        providers = self._get_ordered_providers(complexity_val)
        provider_names = [p.name for p in providers]
        logger.debug(f"Provider order for {complexity_val.upper()} native JSON task: {' → '.join(provider_names)}")

        # Try each provider that supports native JSON mode
        last_error = None
        for idx, provider in enumerate(providers):
            # Skip unavailable providers
            if not provider.client.check_available():
                logger.debug(f"Skipping {provider.name.capitalize()} (unavailable)")
                continue

            # Skip providers that are incompatible with the explicit model override
            if not self._model_compatible_with_provider(model, provider.name):
                logger.debug(f"Skipping {provider.name.capitalize()} (model '{model}' is not compatible with this provider)")
                continue

            # Check if provider supports native JSON mode
            if isinstance(provider.client, StructuredOutputCapable):
                # Track escalation (moving to next backend after first)
                if idx > 0:
                    self._stats["escalations"] = self._stats.get("escalations", 0) + 1
                    logger.info(f"Escalating to {provider.name.upper()} after previous backend(s) failed")

                # Per-provider retry with error enrichment and model escalation
                max_provider_retries = 3
                last_provider_error = None
                current_prompt = prompt  # Start with original prompt

                for retry in range(max_provider_retries):
                    # Track call timing
                    start_time = time.time()

                    try:
                        # Model escalation: explicit model param > large-prompt pre-classification > auto-escalate on 3rd attempt
                        retry_kwargs = {"schema": schema, "temperature": temperature}
                        current_model = getattr(provider.client, 'model', None) or 'unknown'
                        _effective_model = model or (_large_prompt_model if provider.name == "gemini" else None)
                        if _effective_model and provider.name == "gemini":
                            model = _effective_model  # normalise for the checks below
                        if model and provider.name == "gemini":
                            retry_kwargs["model"] = model
                            # Pro gets 3x timeout since it's a larger model
                            if timeout is not None and "pro" in model:
                                retry_kwargs["timeout"] = timeout * 3
                            elif timeout is not None:
                                retry_kwargs["timeout"] = timeout
                        elif timeout is not None:
                            retry_kwargs["timeout"] = timeout
                            current_model = model
                        elif retry >= 2 and provider.name == "gemini":
                            retry_kwargs["model"] = "gemini-3-pro-preview"
                            logger.info(f"Escalating to gemini-3-pro-preview after {retry} failures")
                            current_model = "gemini-3-pro-preview"

                        logger.debug(f"Trying {provider.name.capitalize()} native JSON mode for {complexity_val.upper()} task (attempt {retry+1}/{max_provider_retries}, model={current_model})")
                        response = provider.client.ask_json_native(current_prompt, **retry_kwargs)
                        latency_ms = (time.time() - start_time) * 1000

                        self._stats[f"{provider.name}_calls"] = self._stats.get(f"{provider.name}_calls", 0) + 1
                        self._stats["total_calls"] = self._stats.get("total_calls", 0) + 1

                        logger.info(f"{provider.name.capitalize()} native JSON succeeded for {complexity_val.upper()} task on attempt {retry+1} ({self._format_json_response_info(response)})")

                        # Detect API error responses masquerading as success
                        if isinstance(response, dict) and response.get("type") == "error":
                            error_msg = response.get("error", {}).get("message", str(response))
                            raise RuntimeError(f"LLM returned API error: {error_msg}")

                        # Track successful LLM call
                        response_str = json.dumps(response)
                        self._track_llm_call_metric(
                            provider=provider.name,
                            model=current_model,
                            prompt=current_prompt,
                            response_length=len(response_str),
                            latency_ms=latency_ms,
                            success=True,
                            complexity=complexity_val,
                            temperature=temperature,
                            response_text=response_str,
                        )

                        return response
                    except Exception as e:
                        latency_ms = (time.time() - start_time) * 1000
                        last_provider_error = e
                        logger.warning(f"{provider.name.capitalize()} native JSON attempt {retry+1}/{max_provider_retries} failed: {type(e).__name__}: {e}")

                        # Track failed LLM call
                        self._track_llm_call_metric(
                            provider=provider.name,
                            model=(current_model if 'current_model' in locals() else getattr(provider.client, 'model', None)) or 'unknown',
                            prompt=current_prompt,
                            response_length=0,
                            latency_ms=latency_ms,
                            success=False,
                            error=str(e),
                            complexity=complexity_val,
                            temperature=temperature,
                            response_text="",
                            metadata={"error_type": type(e).__name__},
                        )

                        # On timeout, escalate to Pro immediately instead of retrying Flash
                        is_timeout = "timed out" in str(e).lower() or "timeout" in str(e).lower()
                        if is_timeout and provider.name == "gemini" and current_model != "gemini-3-pro-preview":
                            logger.info(f"Timeout detected on {current_model}, escalating to gemini-3-pro-preview immediately")
                            retry_kwargs = {"schema": schema, "temperature": temperature, "model": "gemini-3-pro-preview"}
                            if timeout is not None:
                                retry_kwargs["timeout"] = timeout * 3  # Pro gets 3x timeout (more complex model)
                            current_model = "gemini-3-pro-preview"
                            current_prompt = prompt  # Reset to original prompt (no error enrichment needed)
                            try:
                                start_time = time.time()
                                response = provider.client.ask_json_native(current_prompt, **retry_kwargs)
                                latency_ms = (time.time() - start_time) * 1000
                                self._stats[f"{provider.name}_calls"] = self._stats.get(f"{provider.name}_calls", 0) + 1
                                self._stats["total_calls"] = self._stats.get("total_calls", 0) + 1
                                self._stats["escalations"] = self._stats.get("escalations", 0) + 1
                                logger.info(f"Pro escalation succeeded for {complexity_val.upper()} task ({self._format_json_response_info(response)})")
                                return response
                            except Exception as pro_e:
                                logger.warning(f"Pro escalation also failed: {pro_e}")
                                last_provider_error = pro_e
                                continue

                        # Enrich prompt with error context for next retry
                        error_context = f"\n\n[RETRY CONTEXT: Previous attempt failed with: {type(e).__name__}: {str(e)[:200]}. Please try again, ensuring complete valid JSON output.]"
                        current_prompt = prompt + error_context

                        if retry < max_provider_retries - 1:
                            delay = 2 * (2 ** retry) + random.uniform(0, 1)
                            logger.info(f"Retrying in {delay:.1f}s with enriched prompt")
                            time.sleep(delay)
                        continue

                # All retries for this provider exhausted
                last_error = last_provider_error
                continue  # Move to next provider
            else:
                logger.debug(f"Skipping {provider.name.capitalize()} (does not support native JSON mode)")

        # Fallback to regular ask_json() for all backends
        logger.debug(f"No providers with native JSON support succeeded, falling back to ask_json() for {complexity_val.upper()} task (schema will be embedded in prompt)")

        # Add schema to prompt if provided
        if schema:
            schema_prompt = f"{prompt}\n\nReturn JSON matching this schema:\n{json.dumps(schema, indent=2)}"
        else:
            schema_prompt = prompt

        return self.ask_json(schema_prompt, temperature=temperature, task_complexity=task_complexity, max_retries=max_retries)

    def _track_llm_call_metric(
        self,
        provider: str,
        model: str,
        prompt: str,
        response_length: int,
        latency_ms: float,
        success: bool,
        error: Optional[str] = None,
        complexity: Optional[str] = None,
        temperature: float = 0.1,
        response_text: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Track LLM call metrics (internal helper).

        Args:
            provider: Provider name (e.g., "gemini", "claude", "ollama")
            model: Model name
            prompt: Full prompt text
            response_length: Response length in characters
            latency_ms: Request latency in milliseconds
            success: Whether the call succeeded
            error: Error message if failed
            complexity: Task complexity level
            temperature: Sampling temperature
            response_text: Actual response text from the LLM
            metadata: Optional context dict (e.g., issue number, step name)
        """
        if self._on_llm_call is None:
            return
        try:
            # Detect API error responses masquerading as success
            if success and response_text:
                try:
                    _parsed = json.loads(response_text)
                    if isinstance(_parsed, dict) and _parsed.get("type") == "error":
                        success = False
                        error = _parsed.get("error", {}).get("message", response_text)
                except (json.JSONDecodeError, AttributeError):
                    pass

            self._on_llm_call(
                provider=provider, model=model, prompt=prompt,
                response_length=response_length, latency_ms=latency_ms,
                success=success, error=error, complexity=complexity,
                temperature=temperature, response_text=response_text,
                metadata=metadata,
            )
        except Exception as e:
            logger.debug(f"on_llm_call callback raised: {e}")

    def get_stats(self) -> Dict[str, int]:
        """Get usage statistics for monitoring.

        Returns:
            Dict with ollama_calls, claude_calls, escalations, failures

        Raises:
            NotImplementedError: Requires stats tracking
        """
        return dict(self._stats)
