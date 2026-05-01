"""
langgraph/agent.py — weather + calculator agent as an explicit state graph.

LangGraph is different from the other frameworks here: instead of hiding the
agentic loop, it makes the loop *visible* as a directed graph you define.
Each node in the graph is a function; edges are transitions between nodes.

Graph structure:

    START
      │
      ▼
   [agent]  ←──────────────────┐
      │                        │
      ├─ has tool calls? ──► [tools]
      │
      └─ no tool calls? ──► END

This is exactly the loop from 01_basics/03_tools.py, but expressed as a
state machine rather than a while-True with if/elif branches.

What LangGraph provides vs the raw SDK:
  - State: a typed dict that flows through every node — nodes read from it
    and write back to it; no mutable outer variable needed
  - Annotated[list, add_messages]: a reducer that appends messages rather
    than replacing the whole list on each node update
  - ToolNode: a pre-built node that runs tool calls found in the last message
  - tools_condition: a pre-built conditional edge that routes to "tools" if
    there are tool calls, otherwise to END
  - .compile(): turns the graph definition into a runnable

What it makes explicit vs LangChain/LlamaIndex:
  - You can see and modify every step of the loop
  - You can add branching, human-in-the-loop checkpoints, or parallel nodes
    without fighting the framework

Run: python 05_frameworks/langgraph/agent.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv
load_dotenv()

from typing import Annotated
from typing_extensions import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from shared.client import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# State — the single dict that flows through every graph node.
# add_messages is a reducer: each node appends to the list rather than
# replacing it, so history accumulates automatically.
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Tools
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
# Model — bind tools so the LLM knows what it can call
# ---------------------------------------------------------------------------
llm = ChatAnthropic(model=DEFAULT_MODEL).bind_tools(TOOLS)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def agent_node(state: State) -> dict:
    """Call the LLM with the current message history."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# ToolNode inspects the last AIMessage for tool_calls and executes each one.
tool_node = ToolNode(TOOLS)


# ---------------------------------------------------------------------------
# Graph definition
# ---------------------------------------------------------------------------
graph_builder = StateGraph(State)

graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "agent")

# tools_condition: routes to "tools" if last message has tool calls, else END
graph_builder.add_conditional_edges("agent", tools_condition)

# After tools run, always go back to the agent for the next step
graph_builder.add_edge("tools", "agent")

graph = graph_builder.compile()


# ---------------------------------------------------------------------------
# Chat helper — wraps a single-turn invocation, preserving history across
# calls by accumulating messages in a list outside the graph.
# ---------------------------------------------------------------------------
conversation: list[BaseMessage] = []


def chat(message: str) -> str:
    global conversation
    conversation.append(HumanMessage(content=message))

    result = graph.invoke({"messages": conversation})

    # result["messages"] is the full updated history; sync it back
    conversation = result["messages"]

    # The last message is the final assistant reply
    return conversation[-1].content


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
