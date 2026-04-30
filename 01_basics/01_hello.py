"""
01_hello.py — the simplest possible agent interaction.

Concepts introduced:
  - Creating an Anthropic client
  - Sending a single message and reading the response
  - The messages API structure (role / content)

Run: python 01_basics/01_hello.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from shared.client import client, DEFAULT_MODEL


def ask(question: str) -> str:
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": question}],
    )
    return response.content[0].text


if __name__ == "__main__":
    answer = ask("What is an LLM agent in one paragraph?")
    print(answer)
