"""
buffer.py — conversation memory with a sliding window buffer.

Concepts introduced:
  - Why memory matters: without it every turn is stateless
  - Token budget pressure: keeping only the last N messages
  - Injecting a running summary as a system prompt

Run: python 03_memory/buffer.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from shared.client import client, DEFAULT_MODEL

MAX_HISTORY = 10  # keep last N messages before summarising


class BufferMemory:
    def __init__(self, max_messages: int = MAX_HISTORY):
        self.max = max_messages
        self.history: list[dict] = []
        self.summary: str = ""

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max:
            self._summarise_and_trim()

    def _summarise_and_trim(self):
        to_summarise = self.history[: self.max // 2]
        keep = self.history[self.max // 2 :]

        prompt = (
            "Summarise the following conversation in 2-3 sentences, "
            "preserving important facts and decisions:\n\n"
            + "\n".join(f"{m['role'].upper()}: {m['content']}" for m in to_summarise)
        )
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        self.summary = response.content[0].text
        self.history = keep

    def messages(self) -> list[dict]:
        return self.history

    def system_prompt(self) -> str:
        if self.summary:
            return f"Earlier conversation summary:\n{self.summary}"
        return ""


def chat():
    mem = BufferMemory()
    print("Buffered memory chat. Type 'quit' to exit, 'debug' to see memory state.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.lower() == "debug":
            print(f"\n[summary] {mem.summary or '(none)'}")
            print(f"[history length] {len(mem.history)}\n")
            continue

        mem.add("user", user_input)

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1024,
            system=mem.system_prompt() or "You are a helpful assistant.",
            messages=mem.messages(),
        )

        reply = response.content[0].text
        mem.add("assistant", reply)
        print(f"\nAssistant: {reply}\n")


if __name__ == "__main__":
    chat()
