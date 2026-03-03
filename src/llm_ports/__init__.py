"""llm-ports: Provider-agnostic LLM port/adapter library with intelligent routing."""

from .port import LLMPort, StructuredOutputCapable, ProviderRegistration
from .router import LLMRouter, TaskComplexity
from .json_extraction import extract_json_from_response
from .adaptive_timeout import AdaptiveTimeout

__all__ = [
    "LLMPort",
    "StructuredOutputCapable",
    "ProviderRegistration",
    "LLMRouter",
    "TaskComplexity",
    "extract_json_from_response",
    "AdaptiveTimeout",
]

try:
    from ._ollama import OllamaClient
    __all__.append("OllamaClient")
except ImportError:
    pass

try:
    from ._claude import ClaudeClient
    __all__.append("ClaudeClient")
except ImportError:
    pass

try:
    from ._gemini import GeminiClient
    __all__.append("GeminiClient")
except ImportError:
    pass

try:
    from ._agent_sdk import AgentSDKClient
    __all__.append("AgentSDKClient")
except ImportError:
    pass
