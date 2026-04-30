"""
file_tools.py — read and write local files as agent tools.

Concepts introduced:
  - File I/O tools (read, write, list directory)
  - Composing multiple tools in one agent

Run: python 02_tools/file_tools.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
from pathlib import Path
from shared.client import client, DEFAULT_MODEL

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
FILE_TOOLS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file from the workspace directory.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string"}},
            "required": ["filename"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file in the workspace directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["filename", "content"],
        },
    },
    {
        "name": "list_files",
        "description": "List all files in the workspace directory.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------
def read_file(filename: str) -> str:
    path = WORKSPACE / Path(filename).name  # prevent path traversal
    if not path.exists():
        return f"Error: {filename} not found"
    return path.read_text()


def write_file(filename: str, content: str) -> str:
    path = WORKSPACE / Path(filename).name
    path.write_text(content)
    return f"Written {len(content)} chars to {filename}"


def list_files() -> str:
    files = [f.name for f in WORKSPACE.iterdir() if f.is_file()]
    return json.dumps(files) if files else "No files in workspace"


def run_tool(name: str, inputs: dict) -> str:
    if name == "read_file":
        return read_file(**inputs)
    if name == "write_file":
        return write_file(**inputs)
    if name == "list_files":
        return list_files()
    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Agentic loop
# ---------------------------------------------------------------------------
def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    print(f"User: {user_message}\n")

    while True:
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=2048,
            tools=FILE_TOOLS,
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
                    print(f"  [tool] {block.name}({json.dumps(block.input)})")
                    result = run_tool(block.name, block.input)
                    print(f"  [result] {result}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    run_agent(
        "Create a file called notes.txt with 3 interesting facts about LLM agents. "
        "Then read it back and summarize what you wrote."
    )
