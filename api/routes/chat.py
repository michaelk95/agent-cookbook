"""
/chat endpoints — stateless single-turn and stateful multi-turn chat.
"""
from fastapi import APIRouter
from pydantic import BaseModel

from shared.client import client, DEFAULT_MODEL

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    system: str = "You are a helpful assistant."


class ChatResponse(BaseModel):
    reply: str
    history: list[dict]


@router.post("/", response_model=ChatResponse)
def chat(req: ChatRequest):
    messages = req.history + [{"role": "user", "content": req.message}]

    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=1024,
        system=req.system,
        messages=messages,
    )

    reply = response.content[0].text
    messages.append({"role": "assistant", "content": reply})

    return ChatResponse(reply=reply, history=messages)
