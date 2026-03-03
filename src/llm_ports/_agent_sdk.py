"""Claude Agent SDK adapter — uses Claude subscription via CLI, not API key."""

import asyncio
import concurrent.futures
import json
import logging
import shutil
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Union
from .adaptive_timeout import AdaptiveTimeout

logger = logging.getLogger(__name__)

try:
    from claude_agent_sdk._internal.message_parser import MessageParseError as _SDKParseError
except ImportError:
    _SDKParseError = None


async def _safe_stream(async_iter):
    """Wrap SDK async iterator to skip unknown message types (e.g. rate_limit_event)."""
    while True:
        try:
            msg = await async_iter.__anext__()
            yield msg
        except StopAsyncIteration:
            break
        except Exception as e:
            if _SDKParseError and isinstance(e, _SDKParseError):
                logger.debug("Skipping unknown SDK message: %s", e)
                continue
            if "Unknown message type" in str(e):
                logger.debug("Skipping unknown SDK message: %s", e)
                continue
            raise


class AgentSDKClient:
    """Claude Agent SDK adapter.

    Uses Claude subscription via Claude Code CLI — no ANTHROPIC_API_KEY needed.
    Implements LLMPort + StructuredOutputCapable protocols.
    """

    # Architecture note: Uses persistent event loop + run_coroutine_threadsafe() to avoid
    # anyio cancel scope corruption. Intentionally uses stateless query() — NOT ClaudeSDKClient.
    # ClaudeSDKClient deadlocks silently if receive_response() is not awaited immediately
    # after every query() call. Avoid adding ClaudeSDKClient usage without that constraint.
    def __init__(self, model: str = "claude-sonnet-4-6", cwd: Optional[str] = None):
        self.model = model
        self.cwd = cwd
        self._sdk_available = None
        # Persistent event loop for SDK calls — avoids anyio cancel scope corruption
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._last_heartbeat_time: float = 0.0

    def _run_async(self, coro, timeout: int = 300, adaptive: bool = True):
        """Run async coroutine on the persistent event loop.

        When adaptive=True, uses AdaptiveTimeout to extend deadline while
        the stream is active (heartbeats received from async methods).
        """
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        if not adaptive or timeout <= 30:
            # Short timeouts don't benefit from adaptive behavior
            return future.result(timeout=timeout)

        at = AdaptiveTimeout(initial=timeout, ceiling=max(timeout * 5, 600), stale=30).start()
        last_seen = self._last_heartbeat_time
        while True:
            try:
                return future.result(timeout=min(5.0, at.remaining() or 0.1))
            except concurrent.futures.TimeoutError:
                # Check if async method sent heartbeats
                current = self._last_heartbeat_time
                if current > last_seen:
                    at.heartbeat()
                    last_seen = current
                    logger.debug("Adaptive timeout: extending (stream active, %.1fs elapsed)", at.elapsed())
                if at.is_timed_out():
                    future.cancel()
                    raise TimeoutError(
                        f"Adaptive timeout after {at.elapsed():.0f}s "
                        f"(initial={at.initial}s, ceiling={at.ceiling}s, stale={at.stale}s)"
                    )

    def check_available(self) -> bool:
        if self._sdk_available is not None:
            return self._sdk_available
        try:
            import claude_agent_sdk  # noqa: F401
            self._sdk_available = shutil.which("claude") is not None
        except ImportError:
            self._sdk_available = False
        return self._sdk_available

    def _make_options(self, model: Optional[str] = None, output_format: Optional[Dict[str, Any]] = None):
        from claude_agent_sdk import ClaudeAgentOptions

        kwargs: Dict[str, Any] = {
            "model": model or self.model,
            # allowed_tools=[] removed: empirically does NOT block tools, only adds extra turns/cost
            # when Claude attempts a disallowed tool. disallowed_tools + bypassPermissions is correct.
            "permission_mode": "bypassPermissions",
            "disallowed_tools": ["Task", "Bash", "Read", "Write", "Edit", "Glob", "Grep"],
            "max_turns": 1,
            "system_prompt": "You are a JSON API. Return only the requested JSON structure. Do not use tools.",
        }
        if self.cwd:
            kwargs["cwd"] = self.cwd
        if output_format:
            kwargs["output_format"] = output_format
        return ClaudeAgentOptions(**kwargs)

    def ask(self, prompt: str, model: Optional[str] = None, temperature: float = 0.1, max_tokens: Optional[int] = None) -> str:
        if temperature != 0.1:
            logger.debug("AgentSDKClient: temperature parameter ignored (not supported by Agent SDK)")
        if max_tokens is not None:
            logger.debug("AgentSDKClient: max_tokens parameter ignored (not supported by Agent SDK)")

        return self._run_async(self._ask_async(prompt, model=model))

    async def _ask_async(self, prompt: str, model: Optional[str] = None) -> str:
        from claude_agent_sdk import query
        from claude_agent_sdk.types import AssistantMessage, TextBlock, ResultMessage

        options = self._make_options(model=model)
        logger.debug("ask >> prompt=%s, model=%s", prompt[:100], model or self.model)
        text_parts = []
        msg_types_seen = []
        try:
            async for msg in _safe_stream(query(prompt=prompt, options=options)):
                msg_types_seen.append(type(msg).__name__)
                self._last_heartbeat_time = time.monotonic()
                logger.debug("ask << msg type=%s, repr=%s", type(msg).__name__, repr(msg)[:200])
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        if isinstance(block, TextBlock):
                            text_parts.append(block.text)
                elif isinstance(msg, ResultMessage):
                    logger.info("ask << result: subtype=%s, cost=$%s, duration=%sms",
                                getattr(msg, 'subtype', '?'), getattr(msg, 'total_cost_usd', '?'),
                                getattr(msg, 'duration_ms', '?'))
                    break
        except Exception as e:
            logger.warning("ask << stream exception: %s (msgs seen: %s, text_len: %d)", e, msg_types_seen, sum(len(t) for t in text_parts))
            if not text_parts:
                raise

        result = "".join(text_parts)
        if not result:
            logger.warning("ask: empty response. msgs_seen=%s, prompt_len=%d", msg_types_seen, len(prompt))
            raise RuntimeError("AgentSDKClient: empty response from Claude")
        return result

    def ask_json(self, prompt: str, model: Optional[str] = None, temperature: float = 0.1) -> Union[Dict[str, Any], List[Any]]:
        from .json_extraction import extract_json_from_response

        text = self.ask(prompt, model=model, temperature=temperature)
        return extract_json_from_response(text)

    def ask_json_native(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        timeout: Optional[int] = None,
    ) -> Union[Dict[str, Any], List[Any]]:
        if schema is None:
            return self.ask_json(prompt, model=model, temperature=temperature)

        return self._run_async(self._ask_json_native_async(prompt, schema, model=model), timeout=timeout or 120)

    async def _ask_json_native_async(
        self,
        prompt: str,
        schema: Dict[str, Any],
        model: Optional[str] = None,
    ) -> Union[Dict[str, Any], List[Any]]:
        from claude_agent_sdk import query
        from claude_agent_sdk.types import ResultMessage, AssistantMessage, ToolUseBlock

        output_format = {"type": "json_schema", "schema": schema}
        options = self._make_options(model=model, output_format=output_format)
        logger.debug("ask_json_native >> prompt=%s, schema_keys=%s, model=%s",
                      prompt[:100], list(schema.get("properties", {}).keys()), model or self.model)

        structured_data = None
        msg_types_seen = []
        text_parts = []
        try:
            async for msg in _safe_stream(query(prompt=prompt, options=options)):
                msg_types_seen.append(type(msg).__name__)
                self._last_heartbeat_time = time.monotonic()
                logger.debug("ask_json_native << msg type=%s, repr=%s", type(msg).__name__, repr(msg)[:300])
                if isinstance(msg, ResultMessage):
                    logger.info("ask_json_native << result: subtype=%s, has_structured_output=%s, cost=$%s, duration=%sms",
                                msg.subtype, msg.structured_output is not None,
                                getattr(msg, 'total_cost_usd', '?'), getattr(msg, 'duration_ms', '?'))
                    if msg.subtype == "success" and msg.structured_output is not None:
                        return msg.structured_output
                    elif msg.subtype == "error_max_structured_output_retries":
                        logger.warning("AgentSDKClient: structured output failed after max retries")
                    break
                elif isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        block_type = type(block).__name__
                        if hasattr(block, 'name'):
                            block_type = f"{block_type}({block.name})"
                        if isinstance(block, ToolUseBlock) and block.name == "StructuredOutput":
                            structured_data = block.input
                            logger.info("ask_json_native << captured StructuredOutput: %s", repr(structured_data)[:200])
                        elif hasattr(block, 'text'):
                            text_parts.append(block.text)
                    logger.info("ask_json_native << AssistantMessage blocks: %s", [type(b).__name__ + (f'({b.name})' if hasattr(b, 'name') else '') for b in msg.content])
        except Exception as e:
            logger.warning("ask_json_native << stream exception: %s (msgs seen: %s)", e, msg_types_seen)
            if structured_data is not None:
                return structured_data

        if structured_data is not None:
            return structured_data

        logger.warning("ask_json_native: no structured output. msgs_seen=%s, text_len=%d, prompt_len=%d",
                       msg_types_seen, sum(len(t) for t in text_parts), len(prompt))

        if text_parts:
            # Try extracting JSON from the text response
            from .json_extraction import extract_json_from_response
            combined = "".join(text_parts)
            logger.info("ask_json_native: attempting JSON extraction from %d chars of text", len(combined))
            return extract_json_from_response(combined)

        # Fallback: re-run without schema, parse JSON from text
        logger.warning("AgentSDKClient: no text or structured output, falling back to fresh text call")
        return self.ask_json(prompt, model=model)

    def stream(self, prompt: str, model: Optional[str] = None, temperature: float = 0.1) -> Generator[str, None, None]:
        if temperature != 0.1:
            logger.debug("AgentSDKClient: temperature parameter ignored (not supported by Agent SDK)")

        import queue

        q: queue.Queue = queue.Queue()
        sentinel = object()

        async def _producer():
            from claude_agent_sdk import query
            from claude_agent_sdk.types import AssistantMessage, TextBlock, ResultMessage

            options = self._make_options(model=model)
            try:
                async for msg in _safe_stream(query(prompt=prompt, options=options)):
                    if isinstance(msg, AssistantMessage):
                        for block in msg.content:
                            if isinstance(block, TextBlock):
                                q.put(block.text)
                    elif isinstance(msg, ResultMessage):
                        break
            except Exception as e:
                logger.debug("stream << ended with exception: %s", e)
            q.put(sentinel)

        asyncio.run_coroutine_threadsafe(_producer(), self._loop)

        while True:
            item = q.get()
            if item is sentinel:
                break
            yield item
