"""Test cases for robust JSON extraction in LLM clients.

Tests the improved _extract_json() method against edge cases identified in Task 8 audit.
"""

import json
import sys
from pathlib import Path

import pytest
from llm_ports._ollama import OllamaClient
from llm_ports._gemini import GeminiClient
from llm_ports._claude import ClaudeClient


# Test fixtures - various problematic LLM responses
DIRECT_JSON = '{"file1.py": "content1", "file2.py": "content2"}'

MARKDOWN_FENCE = '''```json
{
  "file1.py": "content1",
  "file2.py": "content2"
}
```'''

MARKDOWN_FENCE_NO_LANG = '''```
{
  "file1.py": "content1",
  "file2.py": "content2"
}
```'''

MARKDOWN_FENCE_EXTRA_WHITESPACE = '''
```json

{
  "file1.py": "content1",
  "file2.py": "content2"
}

```
'''

MIXED_TEXT_JSON = '''Sure! Here's the implementation:

{
  "file1.py": "content1",
  "file2.py": "content2"
}

Let me know if you need any changes!'''

LLM_EXPLANATION_BEFORE = '''I'll help you implement this feature. The changes need to be made to two files.

```json
{
  "file1.py": "content1",
  "file2.py": "content2"
}
```

This implementation adds the required functionality.'''

FALSE_POSITIVE_TEXT = '''The function should return a dict but first we need to process {the input data} and handle {the error cases} properly.'''

NESTED_BRACES = '''{
  "file1.py": "def foo():\\n    data = {\\"nested\\": \\"value\\"}\\n    return data",
  "file2.py": "content2"
}'''

INVALID_JSON_ARRAY = '["item1", "item2"]'

EMPTY_DICT = '{}'

EXAMPLE_IN_TEXT = '''The function should return a dict like {"key": "value"} but first we need to process the data.'''


def test_direct_json():
    """Test extraction from direct JSON response."""
    client = OllamaClient()
    result = client._extract_json(DIRECT_JSON)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_markdown_fence():
    """Test extraction from markdown code fence with json lang."""
    client = OllamaClient()
    result = client._extract_json(MARKDOWN_FENCE)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_markdown_fence_no_lang():
    """Test extraction from markdown code fence without language specifier."""
    client = OllamaClient()
    result = client._extract_json(MARKDOWN_FENCE_NO_LANG)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_markdown_fence_whitespace():
    """Test extraction from markdown with extra whitespace."""
    client = OllamaClient()
    result = client._extract_json(MARKDOWN_FENCE_EXTRA_WHITESPACE)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_mixed_text_json():
    """Test extraction when LLM adds explanatory text around JSON."""
    client = OllamaClient()
    result = client._extract_json(MIXED_TEXT_JSON)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_llm_explanation_before():
    """Test extraction when LLM explains before providing JSON."""
    client = OllamaClient()
    result = client._extract_json(LLM_EXPLANATION_BEFORE)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_false_positive_rejection():
    """Test that text with braces but no valid JSON is rejected."""
    client = OllamaClient()
    with pytest.raises(RuntimeError, match="Could not extract valid JSON"):
        client._extract_json(FALSE_POSITIVE_TEXT)


def test_valid_json_in_text():
    """Test that valid JSON embedded in explanatory text is correctly extracted."""
    client = OllamaClient()
    result = client._extract_json(EXAMPLE_IN_TEXT)
    # This is valid JSON and should be extracted
    assert result == {"key": "value"}


def test_nested_braces():
    """Test extraction with nested braces in string values."""
    client = OllamaClient()
    result = client._extract_json(NESTED_BRACES)
    assert "file1.py" in result
    assert "nested" in result["file1.py"]


def test_valid_json_array():
    """Test that JSON arrays are now accepted (fixed in JSON extraction update)."""
    client = OllamaClient()
    result = client._extract_json(INVALID_JSON_ARRAY)
    assert isinstance(result, list)
    assert result == ["item1", "item2"]


def test_empty_dict_rejection():
    """Test that empty dicts are rejected by validation."""
    client = OllamaClient()
    with pytest.raises(RuntimeError, match="Could not extract valid JSON"):
        client._extract_json(EMPTY_DICT)


def test_gemini_client_consistency():
    """Test that GeminiClient has same behavior."""
    client = GeminiClient(api_key="dummy")
    result = client._extract_json(DIRECT_JSON)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


def test_claude_client_consistency():
    """Test that ClaudeClient has same behavior."""
    client = ClaudeClient(api_key="dummy")
    result = client._extract_json(DIRECT_JSON)
    assert result == {"file1.py": "content1", "file2.py": "content2"}


# Additional tests for list/array support

ARRAY_IN_MARKDOWN = '''```json
[
  {"test": "test1", "error": "error1"},
  {"test": "test2", "error": "error2"}
]
```'''

ARRAY_WITH_TEXT = '''Here are the test failures:

[
  {"test_name": "test_math_error", "error": "AssertionError"},
  {"test_name": "test_string_error", "error": "TypeError"}
]

Please fix these issues.'''


def test_json_array_in_markdown():
    """Test that JSON arrays in markdown fences are extracted correctly."""
    client = OllamaClient()
    result = client._extract_json(ARRAY_IN_MARKDOWN)
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["test"] == "test1"


def test_json_array_with_explanatory_text():
    """Test that JSON arrays mixed with text are extracted correctly."""
    client = OllamaClient()
    result = client._extract_json(ARRAY_WITH_TEXT)
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["test_name"] == "test_math_error"


def test_empty_array_rejection():
    """Test that empty arrays are rejected by validation."""
    client = OllamaClient()
    with pytest.raises(RuntimeError, match="Could not extract valid JSON"):
        client._extract_json('[]')
