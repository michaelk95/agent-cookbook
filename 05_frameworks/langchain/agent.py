"""
langchain/agent.py — weather + calculator agent rebuilt with LangChain.

What LangChain provides vs the raw SDK (01_basics/03_tools.py):
  - @tool decorator: infers the JSON schema from your function's type hints and
    docstring — no hand-written input_schema required
  - ChatAnthropic: handles message formatting and the Anthropic API call
  - create_tool_calling_agent + AgentExecutor: the stop_reason == "tool_use"
    loop you wrote by hand is now abstracted away
  - ConversationBufferWindowMemory: sliding-window message history, injected
    automatically into each call via MessagesPlaceholder

What it hides:
  - The raw message list and its append/extend dance
  - stop_reason branching
  - Manually building tool_result blocks

Run: python 05_frameworks/langchain/agent.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.memory import ConversationBufferWindowMemory

from shared.client import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Tools — identical logic to 01_basics/03_tools.py, but declared with @tool.
# LangChain reads the type hints and docstring to generate the JSON schema.
# ---------------------------------------------------------------------------
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Returns temperature in Celsius."""
    fake_data = {"london": 12, "new york": 22, "tokyo": 18}
    temp = fake_data.get(city.lower(), 20)
    return f"{city}: {temp}°C, partly cloudy"


@tool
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


TOOLS = [get_weather, calculator]


# ---------------------------------------------------------------------------
# Model — bind tools so the LLM knows what's available
# ---------------------------------------------------------------------------
llm = ChatAnthropic(model=DEFAULT_MODEL)


# ---------------------------------------------------------------------------
# Prompt — MessagesPlaceholder slots are filled automatically:
#   "chat_history" ← memory
#   "agent_scratchpad" ← intermediate tool calls/results during a turn
# ---------------------------------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to weather and calculator tools."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])


# ---------------------------------------------------------------------------
# Memory — keeps the last 10 exchanges in context
# ---------------------------------------------------------------------------
memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=10,
)


# ---------------------------------------------------------------------------
# Agent + executor
# create_tool_calling_agent wires prompt | llm | output parser into a Runnable.
# AgentExecutor runs the tool-use loop until stop_reason == "end_turn".
# ---------------------------------------------------------------------------
agent = create_tool_calling_agent(llm, TOOLS, prompt)
executor = AgentExecutor(agent=agent, tools=TOOLS, memory=memory, verbose=True)


def chat(message: str) -> str:
    result = executor.invoke({"input": message})
    return result["output"]


# ---------------------------------------------------------------------------
# Demo — multi-turn conversation to show memory working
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
