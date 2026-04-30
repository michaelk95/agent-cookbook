"""
02_chat.py — multi-turn conversation loop.

Concepts introduced:
  - Maintaining message history across turns
  - The role alternation pattern (user → assistant → user → ...)
  - System prompts

Run: python 01_basics/02_chat.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from shared.client import client, DEFAULT_MODEL

SYSTEM = "You are a concise assistant helping someone learn about LLM agents. Keep answers short."


def chat():
    history: list[dict] = []
    print("Chat started. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1024,
            system=SYSTEM,
            messages=history,
        )

        reply = response.content[0].text
        history.append({"role": "assistant", "content": reply})
        print(f"\nAssistant: {reply}\n")


if __name__ == "__main__":
    chat()
