"""
orchestrator.py — hub-and-spoke multi-agent system.

Pattern:
  User task → Orchestrator (LLM) → dispatches subtasks via tool_use
                                  ↓               ↓               ↓
                             researcher        coder          critic
                                  ↓               ↓               ↓
                              shared memory ←────────────────────┘
                                  ↓
                         Orchestrator synthesizes final answer

The orchestrator is itself an LLM running the agentic loop.
Each "tool" it can call is actually a specialized sub-agent.
Sub-agents write their results to shared memory.
The orchestrator reads all results and produces a final synthesis.

Concepts introduced:
  - Agents as tools (composing agents via tool_use)
  - Orchestrator pattern: plan → dispatch → collect → synthesize
  - Worker agents with different capabilities (one has code execution)
  - Shared memory as the coordination layer

Run: python 04_multi_agent/orchestrator.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import subprocess
import tempfile
from shared.client import client, DEFAULT_MODEL
import shared.memory as memory


# ---------------------------------------------------------------------------
# Worker agent helpers
# ---------------------------------------------------------------------------
def llm(system: str, messages: list[dict], tools: list | None = None, max_tokens: int = 2048):
    kwargs = dict(model=DEFAULT_MODEL, max_tokens=max_tokens, system=system, messages=messages)
    if tools:
        kwargs["tools"] = tools
    return client.messages.create(**kwargs)


def simple_llm(system: str, user: str, max_tokens: int = 2048) -> str:
    r = client.messages.create(
        model=DEFAULT_MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    return r.content[0].text


def run_python(code: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp = f.name
    try:
        r = subprocess.run([sys.executable, tmp], capture_output=True, text=True, timeout=15)
        out = r.stdout + (f"\n[stderr]\n{r.stderr}" if r.stderr else "")
        return out.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: timed out"
    finally:
        os.unlink(tmp)


# ---------------------------------------------------------------------------
# Worker agents
# Each returns a string result and saves it to shared memory.
# ---------------------------------------------------------------------------
def researcher(topic: str) -> str:
    """Analyses a topic and produces structured research notes."""
    print(f"    [researcher] Researching: {topic}")
    result = simple_llm(
        system=(
            "You are a research analyst. Given a topic, produce concise, factual notes. "
            "Structure your output with: Key Facts, Trade-offs, and Recommendation Signals. "
            "Be specific and brief."
        ),
        user=topic,
    )
    memory.remember(f"research:{topic}", result)
    print(f"    [researcher] Done. ({len(result)} chars)")
    return result


def coder(task: str) -> str:
    """Writes and executes Python code for a given task, returns output."""
    print(f"    [coder] Task: {task}")

    RUN_PYTHON_TOOL = {
        "name": "run_python",
        "description": "Execute Python code and return stdout.",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    }

    messages = [{"role": "user", "content": task}]
    final_output = ""

    while True:
        response = llm(
            system="You are an expert Python developer. Use the run_python tool to write and execute code.",
            messages=messages,
            tools=[RUN_PYTHON_TOOL],
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            final_output = next((b.text for b in response.content if hasattr(b, "text")), "")
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    code = block.input["code"]
                    print(f"    [coder] Running code...")
                    output = run_python(code)
                    print(f"    [coder] Output: {output[:120]}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    })
            messages.append({"role": "user", "content": tool_results})

    memory.remember(f"code_result:{task[:40]}", final_output)
    print(f"    [coder] Done.")
    return final_output


def critic(content: str) -> str:
    """Reviews content and identifies weaknesses or gaps."""
    print(f"    [critic] Reviewing...")
    result = simple_llm(
        system=(
            "You are a critical reviewer. Given content, identify: "
            "(1) what's strong, (2) what's missing or weak, (3) one concrete suggestion. "
            "Be direct and concise."
        ),
        user=content,
    )
    memory.remember("critique", result)
    print(f"    [critic] Done.")
    return result


# ---------------------------------------------------------------------------
# Orchestrator tools — each tool wraps a worker agent
# ---------------------------------------------------------------------------
ORCHESTRATOR_TOOLS = [
    {
        "name": "call_researcher",
        "description": "Dispatch a research task to the researcher agent. Use for gathering facts, analysis, or background information on a topic.",
        "input_schema": {
            "type": "object",
            "properties": {"topic": {"type": "string", "description": "What to research"}},
            "required": ["topic"],
        },
    },
    {
        "name": "call_coder",
        "description": "Dispatch a coding task to the coder agent. It will write and execute Python code and return the output. Use for calculations, data generation, or verification.",
        "input_schema": {
            "type": "object",
            "properties": {"task": {"type": "string", "description": "The coding task to complete"}},
            "required": ["task"],
        },
    },
    {
        "name": "call_critic",
        "description": "Dispatch content to the critic agent for review. Use when you want a quality check before finalising your answer.",
        "input_schema": {
            "type": "object",
            "properties": {"content": {"type": "string", "description": "Content to review"}},
            "required": ["content"],
        },
    },
]


def dispatch(tool_name: str, inputs: dict) -> str:
    if tool_name == "call_researcher":
        return researcher(**inputs)
    if tool_name == "call_coder":
        return coder(**inputs)
    if tool_name == "call_critic":
        return critic(**inputs)
    return f"Unknown worker: {tool_name}"


# ---------------------------------------------------------------------------
# Orchestrator loop
# ---------------------------------------------------------------------------
def orchestrate(task: str) -> str:
    print(f"\n[Orchestrator] Task: {task}\n")

    messages = [{"role": "user", "content": task}]

    while True:
        response = llm(
            system=(
                "You are an orchestrator managing a team of specialist agents. "
                "Break complex tasks into subtasks and dispatch them using your tools. "
                "Use call_researcher for facts/analysis, call_coder for computation/code, "
                "call_critic for quality review. "
                "After collecting results from your agents, synthesize a final comprehensive answer."
            ),
            messages=messages,
            tools=ORCHESTRATOR_TOOLS,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            return next((b.text for b in response.content if hasattr(b, "text")), "")

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"\n  [Orchestrator] → dispatching {block.name}({json.dumps(block.input)[:80]})")
                    result = dispatch(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    task = (
        "I want to understand Python list comprehensions vs generator expressions. "
        "Research the conceptual differences, then write code that benchmarks their memory "
        "usage on 1 million items, and give me a final recommendation on when to use each."
    )

    print("=" * 60)
    final = orchestrate(task)
    print("\n" + "=" * 60)
    print("FINAL ANSWER:\n")
    print(final)
    print("\n" + "=" * 60)
    print(f"\nShared memory keys: {list(memory.store.keys())}")
