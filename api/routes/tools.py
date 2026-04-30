"""
/tools endpoints — run the tool-use agent via HTTP.
"""
import sys
import json
from fastapi import APIRouter
from pydantic import BaseModel

from shared.client import client, DEFAULT_MODEL

router = APIRouter()

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate a simple arithmetic expression.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
]


def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: only basic arithmetic allowed"
    try:
        return str(eval(expression, {"__builtins__": {}}))  # noqa: S307
    except Exception as e:
        return f"Error: {e}"


class AgentRequest(BaseModel):
    message: str


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[dict] = []


@router.post("/agent", response_model=AgentResponse)
def tool_agent(req: AgentRequest):
    messages = [{"role": "user", "content": req.message}]
    tool_calls_log = []

    while True:
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1024,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            answer = next(
                (b.text for b in response.content if hasattr(b, "text")), ""
            )
            return AgentResponse(answer=answer, tool_calls=tool_calls_log)

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = calculator(**block.input)
                    tool_calls_log.append({"tool": block.name, "input": block.input, "result": result})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})
