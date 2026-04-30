"""
code_exec.py — let the agent write and run Python code.

Concepts introduced:
  - Code execution as a tool (the agent writes code, we run it, return stdout)
  - Capturing stdout/stderr safely
  - Why this is powerful: the agent can reason by computing

Safety note:
  This uses subprocess with a timeout — code runs in a child process so it
  can't touch the parent's memory. For production, use a real sandbox
  (Docker, Firecracker, etc.). Never run untrusted code without isolation.

Run: python 02_tools/code_exec.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import subprocess
import tempfile
from shared.client import client, DEFAULT_MODEL

# ---------------------------------------------------------------------------
# Tool definition
# ---------------------------------------------------------------------------
CODE_EXEC_TOOL = {
    "name": "run_python",
    "description": (
        "Write and execute Python code. Use this to compute things, analyse data, "
        "or verify logic. Returns stdout + stderr. Keep scripts short and self-contained."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Valid Python source code to execute."},
        },
        "required": ["code"],
    },
}


# ---------------------------------------------------------------------------
# Tool implementation
# ---------------------------------------------------------------------------
def run_python(code: str, timeout: int = 10) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout
        if result.stderr:
            output += f"\n[stderr]\n{result.stderr}"
        return output.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: code timed out after {timeout}s"
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Agentic loop (same pattern as 01_basics/03_tools.py)
# ---------------------------------------------------------------------------
def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    print(f"User: {user_message}\n")

    while True:
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=2048,
            tools=[CODE_EXEC_TOOL],
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  [agent wrote code]\n{'='*40}")
                    print(block.input["code"])
                    print("=" * 40)
                    result = run_python(block.input["code"])
                    print(f"  [output] {result}\n")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    tasks = [
        "Generate the first 20 Fibonacci numbers and print their sum.",
        "Write code to find all prime numbers under 100 using the Sieve of Eratosthenes.",
        "Simulate rolling two dice 10,000 times and report the most common sum.",
    ]
    for task in tasks:
        print("=" * 60)
        answer = run_agent(task)
        print(f"\nAgent: {answer}\n")
