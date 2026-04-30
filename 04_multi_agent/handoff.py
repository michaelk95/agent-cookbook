"""
handoff.py — sequential agent pipeline using shared memory.

Pattern:
  User task → Planner → Coder → Reviewer → final output

Each agent reads the previous agent's output from shared memory,
does its work, then writes its output for the next agent.
This loose coupling means you can swap, skip, or add stages without
touching the other agents.

Concepts introduced:
  - Agent-to-agent handoff via shared memory
  - Specialized agents with different system prompts
  - Linear pipeline composition

Run: python 04_multi_agent/handoff.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import subprocess
import tempfile
from shared.client import client, DEFAULT_MODEL
import shared.memory as memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def llm(system: str, user: str, max_tokens: int = 2048) -> str:
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


def run_python(code: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name
    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True, timeout=10,
        )
        out = result.stdout
        if result.stderr:
            out += f"\n[stderr]\n{result.stderr}"
        return out.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: timed out"
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Stage 1 — Planner
# Reads:  task (from caller)
# Writes: memory["plan"]
# ---------------------------------------------------------------------------
def planner(task: str) -> str:
    print("\n[Planner] Designing approach...")
    plan = llm(
        system=(
            "You are a software architect. Given a coding task, produce a concise plan:\n"
            "1. Function signature(s) and purpose\n"
            "2. Key implementation steps (bullet points)\n"
            "3. What the tests should verify\n"
            "Be specific and brief — the coder will implement from this plan."
        ),
        user=task,
    )
    memory.remember("plan", plan)
    memory.remember("task", task)
    print(f"  Plan saved to memory.\n{plan}\n")
    return plan


# ---------------------------------------------------------------------------
# Stage 2 — Coder
# Reads:  memory["plan"], memory["task"]
# Writes: memory["code"], memory["output"]
# ---------------------------------------------------------------------------
def coder() -> str:
    plan = memory.recall("plan")
    task = memory.recall("task")

    print("\n[Coder] Writing implementation...")
    code = llm(
        system=(
            "You are an expert Python developer. Implement exactly what the plan describes. "
            "Output ONLY raw Python code — no markdown fences, no explanation. "
            "Include a if __name__ == '__main__' block that runs the tests and prints results."
        ),
        user=f"Task: {task}\n\nPlan:\n{plan}",
    )

    # Strip markdown fences if the model added them anyway
    if code.startswith("```"):
        code = "\n".join(code.split("\n")[1:])
        code = code.rsplit("```", 1)[0].strip()

    print(f"  Running code...")
    output = run_python(code)

    memory.remember("code", code)
    memory.remember("output", output)
    print(f"  Output: {output}\n")
    return code


# ---------------------------------------------------------------------------
# Stage 3 — Reviewer
# Reads:  memory["plan"], memory["code"], memory["output"]
# Writes: memory["review"]
# ---------------------------------------------------------------------------
def reviewer() -> str:
    plan   = memory.recall("plan")
    code   = memory.recall("code")
    output = memory.recall("output")

    print("\n[Reviewer] Reviewing implementation...")
    review = llm(
        system=(
            "You are a senior engineer doing a code review. Be concise. Cover:\n"
            "- Does it fulfil the plan?\n"
            "- Correctness issues or edge cases missed\n"
            "- One concrete improvement suggestion\n"
            "- Overall verdict: Approve / Request Changes"
        ),
        user=f"Plan:\n{plan}\n\nCode:\n{code}\n\nTest output:\n{output}",
    )
    memory.remember("review", review)
    print(f"  Review:\n{review}\n")
    return review


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------
def run_pipeline(task: str):
    print("=" * 60)
    print(f"Task: {task}")
    print("=" * 60)

    planner(task)
    coder()
    reviewer()

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE — memory state:")
    for key in ("task", "plan", "code", "output", "review"):
        val = memory.recall(key, "")
        preview = val[:80].replace("\n", " ") + ("..." if len(val) > 80 else "")
        print(f"  [{key}] {preview}")


if __name__ == "__main__":
    run_pipeline(
        "Write a Python function `is_palindrome(s)` that checks if a string is a "
        "palindrome (ignoring case and non-alphanumeric characters). Include at least "
        "5 test cases covering edge cases."
    )
