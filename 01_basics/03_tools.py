"""
03_tools.py — tool use (function calling) with the agentic loop.

Concepts introduced:
  - Defining tools (JSON schema)
  - The agentic loop: model requests a tool → we run it → send result back
  - stop_reason == "tool_use" vs "end_turn"

Tools in this example:
  - get_weather (fake)    — shows the basic pattern
  - calculator            — real arithmetic via Python eval (safe subset)

Run: python 01_basics/03_tools.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
from shared.client import client, DEFAULT_MODEL

# ---------------------------------------------------------------------------
# Tool definitions — these tell the model what it can call
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a city. Returns temperature in Celsius.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'London'"},
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate a simple arithmetic expression. Supports +, -, *, /, **, ().",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '(3 + 4) * 2'"},
            },
            "required": ["expression"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------
def get_weather(city: str) -> str:
    # Fake data — replace with a real API call when ready
    fake_data = {"london": 12, "new york": 22, "tokyo": 18}
    temp = fake_data.get(city.lower(), 20)
    return f"{city}: {temp}°C, partly cloudy"


def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: only basic arithmetic allowed"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def run_tool(name: str, inputs: dict) -> str:
    if name == "get_weather":
        return get_weather(**inputs)
    if name == "calculator":
        return calculator(**inputs)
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
            max_tokens=1024,
            tools=TOOLS,
            messages=messages,
        )

        # Add the assistant's response (may contain text + tool calls)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Model is done — extract the final text
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text

        if response.stop_reason == "tool_use":
            # Model wants to call one or more tools
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  [tool call] {block.name}({json.dumps(block.input)})")
                    result = run_tool(block.name, block.input)
                    print(f"  [tool result] {result}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    queries = [
        "What's the weather like in London and Tokyo?",
        "What is (123 * 456) + 789?",
        "If it's 12°C in London and 18°C in Tokyo, what's the average temperature?",
    ]
    for q in queries:
        print("-" * 60)
        answer = run_agent(q)
        print(f"\nFinal answer: {answer}\n")
