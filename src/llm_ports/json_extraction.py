"""Shared JSON extraction utilities for LLM client responses.

This module provides robust JSON extraction that handles various response formats:
1. Direct JSON responses
2. JSON wrapped in markdown code fences (```json or ```)
3. Mixed text+JSON responses (finds first valid JSON object or array)
4. Validates extracted JSON has dictionary or list structure

This eliminates code duplication across Ollama, Claude, and Gemini clients.
"""

import json
import re
import logging
from typing import Dict, Any, List, Union

logger = logging.getLogger(__name__)


def extract_json_from_response(text: str) -> Union[Dict[str, Any], List[Any]]:
    """Extract and parse JSON from text response.

    Robust extraction that handles:
    1. Direct JSON responses
    2. JSON in markdown code fences (with regex, not hardcoded indices)
    3. Mixed text+JSON responses (finds first valid JSON object or array)
    4. Validates extracted JSON has dict or list structure

    Args:
        text: Response text that may contain JSON

    Returns:
        Parsed JSON dict or list

    Raises:
        RuntimeError: If no valid JSON found
    """
    logger.debug(f"Attempting to extract JSON from response (length={len(text)})")

    # Step 1: Try direct JSON parse
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            # Validate it's non-empty with string keys
            if result and len(result) > 0 and all(isinstance(k, str) for k in result.keys()):
                logger.debug("Successfully parsed direct JSON (dict)")
                return result
            else:
                logger.debug("Direct parse succeeded but dict is empty or has non-string keys")
        elif isinstance(result, list):
            # Lists/arrays are valid JSON responses
            if result and len(result) > 0:
                logger.debug(f"Successfully parsed direct JSON (list with {len(result)} items)")
                return result
            else:
                logger.debug("Direct parse succeeded but list is empty")
        else:
            logger.debug(f"Direct parse succeeded but got {type(result).__name__}, not dict or list")
    except json.JSONDecodeError as e:
        logger.debug(f"Direct JSON parse failed: {e}")

    # Step 2: Strip markdown code fences using regex (not hardcoded indices)
    # Pattern matches: ```json\n{...}\n``` or ```\n{...}\n```
    fence_pattern = r'^```(?:json)?\s*\n(.*?)\n```\s*$'
    match = re.search(fence_pattern, text.strip(), re.DOTALL)
    if match:
        logger.debug("Found markdown code fence pattern")
        try:
            result = json.loads(match.group(1))
            if isinstance(result, dict):
                # Validate it's non-empty with string keys
                if result and len(result) > 0 and all(isinstance(k, str) for k in result.keys()):
                    logger.debug("Successfully parsed JSON from markdown fence (dict)")
                    return result
                else:
                    logger.debug("Fence content is dict but empty or has non-string keys")
            elif isinstance(result, list):
                # Lists/arrays are valid JSON responses
                if result and len(result) > 0:
                    logger.debug(f"Successfully parsed JSON from markdown fence (list with {len(result)} items)")
                    return result
                else:
                    logger.debug("Fence content is list but empty")
            else:
                logger.debug(f"Fence content parsed but got {type(result).__name__}, not dict or list")
        except json.JSONDecodeError as e:
            logger.debug(f"Failed to parse content within markdown fence: {e}")

    # Step 3: Use json.JSONDecoder to find first valid JSON object/array in text
    # This handles mixed text+JSON where LLM explains before JSON
    decoder = json.JSONDecoder()
    idx = 0
    text_len = len(text)

    logger.debug("Scanning text for first valid JSON object or array")
    while idx < text_len:
        # Skip whitespace and non-JSON-start characters
        while idx < text_len and text[idx] not in ('{', '['):
            idx += 1

        if idx >= text_len:
            break

        # Try to decode JSON starting at this position
        try:
            result, end_idx = decoder.raw_decode(text, idx)
            if isinstance(result, dict):
                logger.debug(f"Found valid JSON dict at position {idx}")
                # Validate it looks like expected structure (non-empty with string keys)
                if result and len(result) > 0 and all(isinstance(k, str) for k in result.keys()):
                    logger.debug(f"JSON validation passed: dict with {len(result)} string keys")
                    return result
                else:
                    logger.debug("JSON dict found but validation failed (empty or non-string keys)")
            elif isinstance(result, list):
                logger.debug(f"Found valid JSON list at position {idx}")
                # Validate it's non-empty
                if result and len(result) > 0:
                    logger.debug(f"JSON validation passed: list with {len(result)} items")
                    return result
                else:
                    logger.debug("JSON list found but validation failed (empty)")
            else:
                logger.debug(f"Found valid JSON at position {idx} but it's {type(result).__name__}, not dict or list")
            # Continue searching for next JSON object
            idx = end_idx
        except json.JSONDecodeError:
            # Not valid JSON at this position, move to next character
            idx += 1

    # Step 4: No valid JSON found - provide clear error
    preview = text[:500] if len(text) > 500 else text
    logger.error(f"Could not extract valid JSON from response. Preview: {preview}")
    raise RuntimeError(
        f"Could not extract valid JSON from response (length={len(text)}). "
        f"Expected dict or list structure. Preview: {preview}"
    )
