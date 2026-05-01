"""
llamaindex/agent.py — weather + calculator agent rebuilt with LlamaIndex.

What LlamaIndex provides vs the raw SDK:
  - FunctionTool.from_defaults: wraps a Python function and auto-generates the
    tool schema from its type hints and docstring
  - Anthropic LLM wrapper: handles API calls and message formatting
  - FunctionCallingAgent: runs the tool-use loop (LlamaIndex calls it
    "function calling" rather than "tool use", same concept)
  - ChatMemoryBuffer: sliding window over the conversation

What it hides:
  - stop_reason checking and the tool-result round-trip
  - Message list management
  - Tool schema serialisation

Run: python 05_frameworks/llamaindex/agent.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv
load_dotenv()

from llama_index.core.agent import FunctionCallingAgent
from llama_index.core.tools import FunctionTool
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.anthropic import Anthropic

from shared.client import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Tool implementations — same logic as 01_basics/03_tools.py
# ---------------------------------------------------------------------------
def get_weather(city: str) -> str:
    """Get the current weather for a city. Returns temperature in Celsius."""
    fake_data = {"london": 12, "new york": 22, "tokyo": 18}
    temp = fake_data.get(city.lower(), 20)
    return f"{city}: {temp}°C, partly cloudy"


def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression. Supports +, -, *, /, **, ()."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: only basic arithmetic allowed"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


# FunctionTool.from_defaults reads the docstring for the tool description and
# inspects the type hints to build the input schema.
TOOLS = [
    FunctionTool.from_defaults(fn=get_weather),
    FunctionTool.from_defaults(fn=calculator),
]


# ---------------------------------------------------------------------------
# LLM + memory
# ChatMemoryBuffer keeps the last token_limit worth of messages in context.
# ---------------------------------------------------------------------------
llm = Anthropic(model=DEFAULT_MODEL)
memory = ChatMemoryBuffer.from_defaults(token_limit=8192)


# ---------------------------------------------------------------------------
# Agent
# FunctionCallingAgent uses the LLM's native function-calling interface,
# which for Claude is the same tool_use mechanism we drove manually before.
# ---------------------------------------------------------------------------
agent = FunctionCallingAgent.from_tools(
    tools=TOOLS,
    llm=llm,
    memory=memory,
    system_prompt="You are a helpful assistant with access to weather and calculator tools.",
    verbose=True,
)


def chat(message: str) -> str:
    response = agent.chat(message)
    return str(response)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    turns = [
        "What's the weather like in London and Tokyo?",
        "What is (123 * 456) + 789?",
        "Given the temperatures you just looked up, what's their average?",
    ]
    for msg in turns:
        print(f"\nUser: {msg}")
        answer = chat(msg)
        print(f"Assistant: {answer}")
