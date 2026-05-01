"""
langgraph/hitl.py — human-in-the-loop with interrupt_before and checkpointing.

Two compile-time additions unlock the HITL pattern:

  1. checkpointer=MemorySaver()
     Every node transition is snapshotted.  The full graph state — messages,
     pending tool calls, everything — is frozen so it can be resumed later,
     even after the Python call returns.

  2. interrupt_before=["dangerous_tools"]
     LangGraph pauses execution BEFORE the dangerous_tools node runs.
     Read calls pass straight through; write/delete pause for approval.

Graph structure:

    START
      │
   [agent]  ←──────────────────────────────────┐
      │                                         │
      ├─ safe calls only?  ──► [safe_tools] ────┤
      │                                         │
      ├─ any dangerous calls?                   │
      │        │                                │
      │   ── PAUSE ──                           │
      │   (show pending calls,                  │
      │    wait for human input)                │
      │        │                                │
      │   approve → [dangerous_tools] ──────────┘
      │   reject  → inject ToolMessage("denied") → resume → [agent]
      │
      └─ no tool calls? ──► END

Routing logic (route_tools):
  - No tool calls          → END
  - All calls are safe     → "safe_tools"   (no interrupt)
  - Any call is dangerous  → "dangerous_tools" (interrupt_before fires)

If the model batches a read and a write in the same step, the router sends
the whole batch to dangerous_tools so the write gets reviewed.  Both tool
calls execute there — ToolNode handles any mix of tool names.

The thread_id in config ties checkpoints together.  Each unique thread_id is
an independent conversation.  You can pause thread A, work on thread B, and
resume thread A — the checkpointer keeps them separate.

Run: python 05_frameworks/langgraph/hitl.py
     python 05_frameworks/langgraph/hitl.py --interactive
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from typing import Annotated, Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from shared.client import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Simulated filesystem — in-memory so the example is self-contained.
# ---------------------------------------------------------------------------
FILESYSTEM: dict[str, str] = {
    "notes.txt": "Meeting at 3pm.\nBring the quarterly report.",
    "todo.txt":  "1. Review PR\n2. Update docs\n3. Deploy",
}

SAFE_TOOL_NAMES      = {"read_file"}
DANGEROUS_TOOL_NAMES = {"write_file", "delete_file"}


@tool
def read_file(path: str) -> str:
    """Read the contents of a file."""
    if path not in FILESYSTEM:
        return f"Error: '{path}' not found. Available: {list(FILESYSTEM.keys())}"
    return FILESYSTEM[path]


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating it if it does not exist."""
    FILESYSTEM[path] = content
    return f"Written {len(content)} bytes to '{path}'."


@tool
def delete_file(path: str) -> str:
    """Permanently delete a file."""
    if path not in FILESYSTEM:
        return f"Error: '{path}' not found."
    del FILESYSTEM[path]
    return f"Deleted '{path}'."


ALL_TOOLS = [read_file, write_file, delete_file]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
llm = ChatAnthropic(model=DEFAULT_MODEL).bind_tools(ALL_TOOLS)


def agent_node(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# Two separate ToolNodes — same tool implementations, different interrupt policy.
# ToolNode accepts any subset of tools; it only runs the ones actually called.
safe_tool_node      = ToolNode([read_file])
dangerous_tool_node = ToolNode([write_file, delete_file])


# ---------------------------------------------------------------------------
# Router — replaces tools_condition with selective routing.
#
# Inspects the tool_calls on the last AI message and routes to the appropriate
# node.  If the model batches a safe + dangerous call together, we send the
# whole batch to dangerous_tools so the dangerous call gets reviewed.
# ToolNode will execute whichever tools are actually present in the call list.
# ---------------------------------------------------------------------------
def route_tools(state: State) -> Literal["safe_tools", "dangerous_tools", "__end__"]:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", [])

    if not calls:
        return END

    names = {tc["name"] for tc in calls}
    if names & DANGEROUS_TOOL_NAMES:
        return "dangerous_tools"
    return "safe_tools"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
builder = StateGraph(State)
builder.add_node("agent",           agent_node)
builder.add_node("safe_tools",      safe_tool_node)
builder.add_node("dangerous_tools", dangerous_tool_node)

builder.add_edge(START,            "agent")
builder.add_conditional_edges("agent", route_tools)
builder.add_edge("safe_tools",     "agent")
builder.add_edge("dangerous_tools","agent")

checkpointer = MemorySaver()
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["dangerous_tools"],   # safe_tools runs freely
)


# ---------------------------------------------------------------------------
# HITL helpers
# ---------------------------------------------------------------------------
def _pending_tool_calls(config: dict) -> list:
    snapshot = graph.get_state(config)
    last = snapshot.values["messages"][-1]
    return getattr(last, "tool_calls", [])


def _reject_pending(config: dict) -> None:
    """Inject a denial ToolMessage for every pending call so the model can react."""
    denials = [
        ToolMessage(content="Action denied by user.", tool_call_id=tc["id"])
        for tc in _pending_tool_calls(config)
    ]
    graph.update_state(config, {"messages": denials})


def _ask_approval(tool_calls: list) -> bool:
    print("\n  Pending tool calls:")
    for tc in tool_calls:
        args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
        print(f"    • {tc['name']}({args})")
    answer = input("\n  Approve? [y/n]: ").strip().lower()
    return answer in ("y", "yes")


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------
def chat(thread_id: str = "demo") -> None:
    config = {"configurable": {"thread_id": thread_id}}
    print("Filesystem agent ready.  Type 'quit' to exit.\n")
    print(f"Files available: {list(FILESYSTEM.keys())}\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        graph.invoke({"messages": [HumanMessage(content=user_input)]}, config)

        while graph.get_state(config).next:
            pending = _pending_tool_calls(config)
            if not pending:
                break

            if _ask_approval(pending):
                print("  → Approved. Executing...")
                graph.invoke(None, config)
            else:
                print("  → Denied. Informing the agent...")
                _reject_pending(config)
                graph.invoke(None, config)

        last = graph.get_state(config).values["messages"][-1]
        print(f"\nAssistant: {last.content}\n")


# ---------------------------------------------------------------------------
# Demo — scripted scenario showing all three paths:
#   read (no interrupt), write (approve), delete (deny)
# ---------------------------------------------------------------------------
def demo() -> None:
    config = {"configurable": {"thread_id": "demo-scripted"}}
    steps = [
        ("Show me what's in notes.txt",                  None),   # read — no interrupt
        ("Append 'Action items reviewed.' to notes.txt", True),   # write — approve
        ("Delete todo.txt",                              False),  # delete — deny
    ]

    print("=" * 60)
    print("SCRIPTED DEMO")
    print("  read  → executes immediately (no interrupt)")
    print("  write → pauses for approval  (approved)")
    print("  delete→ pauses for approval  (denied)")
    print("=" * 60)

    for user_msg, auto_approve in steps:
        print(f"\nUser: {user_msg}")
        graph.invoke({"messages": [HumanMessage(content=user_msg)]}, config)

        while graph.get_state(config).next:
            pending = _pending_tool_calls(config)
            if not pending:
                break

            print("  Pending tool calls:")
            for tc in pending:
                args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                print(f"    • {tc['name']}({args})")

            if auto_approve:
                print("  → [auto] Approved")
                graph.invoke(None, config)
            else:
                print("  → [auto] Denied")
                _reject_pending(config)
                graph.invoke(None, config)

        last = graph.get_state(config).values["messages"][-1]
        print(f"Assistant: {last.content}")

    print("\n" + "=" * 60)
    print(f"Final filesystem: {list(FILESYSTEM.keys())}")


if __name__ == "__main__":
    if "--interactive" in sys.argv:
        chat()
    else:
        demo()
