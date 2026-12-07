"""LangChain/LangGraph production runtime for BirdCode."""

from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.compat import LangGraphAgentAdapter
from birdcode.langgraph_runtime.graph import build_birdcode_graph
from birdcode.langgraph_runtime.models import (
    ModelConfigurationError,
    create_langchain_chat_model,
)
from birdcode.langgraph_runtime.state import BirdCodeState, ToolExecutionEvent
from birdcode.langgraph_runtime.streaming import (
    conversation_to_langchain_messages,
    stream_birdcode_graph,
)
from birdcode.langgraph_runtime.tools import (
    BirdCodeSecureToolNode,
    ToolApprovalRequest,
    langchain_tools_from_registry,
)

__all__ = [
    "LangChainRuntimeAgent",
    "LangGraphAgentAdapter",
    "BirdCodeSecureToolNode",
    "BirdCodeState",
    "ModelConfigurationError",
    "ToolApprovalRequest",
    "ToolExecutionEvent",
    "build_birdcode_graph",
    "conversation_to_langchain_messages",
    "create_langchain_chat_model",
    "langchain_tools_from_registry",
    "stream_birdcode_graph",
]
