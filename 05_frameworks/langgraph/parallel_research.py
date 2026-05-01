"""
langgraph/parallel_research.py — dynamic parallel fan-out with the Send API.

The first example (agent.py) showed the basic agent loop as a graph.
This example shows the feature that makes LangGraph uniquely powerful:
*dynamic parallel execution* via the Send API.

Graph structure:

    START
      │
   [plan]  — LLM decomposes the question into N research subtasks
      │
      └──► Send("research", task_1)  ┐
      └──► Send("research", task_2)  ├── all dispatched simultaneously
      └──► Send("research", task_N)  ┘
                     │
              [research] × N         ← N instances run in parallel
                     │
              [synthesize]           ← waits for all N, then produces final answer
                     │
                    END

Compare with 04_multi_agent/orchestrator.py:
  - Orchestrator: calls workers one at a time via tool_use in a loop
  - This graph: dispatches all workers in parallel, collects all results,
    then synthesizes — no sequential bottleneck

The critical mechanism:
  - fan_out() returns a list of Send objects instead of a single next-node name.
  - Each Send carries its own payload (the task) to the research node.
  - research_results uses operator.add as a reducer, so each parallel branch
    appends its result into a shared list in the main state.
  - synthesize runs only after *all* parallel branches have completed.

Run: python 05_frameworks/langgraph/parallel_research.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import operator
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from shared.client import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# State
#
# research_results uses operator.add as a reducer.
# When N parallel research nodes each return {"research_results": ["..."]},
# LangGraph merges them by concatenation rather than overwriting.
# Without operator.add, only the last branch's result would survive.
# ---------------------------------------------------------------------------
class State(TypedDict):
    question: str
    tasks: list[str]
    research_results: Annotated[list[str], operator.add]
    final_answer: str


# ---------------------------------------------------------------------------
# Structured output schema for the planner
# ---------------------------------------------------------------------------
class ResearchPlan(BaseModel):
    tasks: list[str]


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------
llm = ChatAnthropic(model=DEFAULT_MODEL)
planner_llm = llm.with_structured_output(ResearchPlan)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def plan(state: State) -> dict:
    """
    Decompose the question into independent research subtasks.
    Using with_structured_output ensures we get a clean list — no parsing.
    """
    print(f"\n[plan] Decomposing: {state['question']}")
    result: ResearchPlan = planner_llm.invoke([
        SystemMessage(content=(
            "You are a research planner. Break the user's question into 3-5 "
            "independent research subtasks. Each task should be self-contained "
            "and answerable without the others."
        )),
        HumanMessage(content=state["question"]),
    ])
    print(f"[plan] {len(result.tasks)} subtasks: {result.tasks}")
    return {"tasks": result.tasks}


def research(state: dict) -> dict:
    """
    Answer a single research subtask. Runs in parallel with other research nodes.
    state["task"] is the specific subtask; state["question"] is the original question.
    """
    task = state["task"]
    question = state["question"]
    print(f"  [research] → {task}")
    response = llm.invoke([
        SystemMessage(content=(
            "You are a concise research assistant. Answer the given subtask "
            "in 2-4 sentences. Be factual and specific."
        )),
        HumanMessage(content=f"Original question: {question}\n\nSubtask: {task}"),
    ])
    result = f"**{task}**\n{response.content}"
    print(f"  [research] ✓ {task[:50]}...")
    return {"research_results": [result]}


def synthesize(state: State) -> dict:
    """
    Combine all parallel research results into a final answer.
    By the time this node runs, research_results contains every branch's output.
    """
    print(f"\n[synthesize] Combining {len(state['research_results'])} research results")
    compiled = "\n\n".join(state["research_results"])
    response = llm.invoke([
        SystemMessage(content=(
            "You are a synthesis expert. Given a set of research results, "
            "produce a clear, well-structured final answer to the original question. "
            "Integrate the findings — don't just list them."
        )),
        HumanMessage(content=(
            f"Original question: {state['question']}\n\n"
            f"Research results:\n\n{compiled}"
        )),
    ])
    return {"final_answer": response.content}


# ---------------------------------------------------------------------------
# Fan-out edge
#
# This is what makes LangGraph different from the other frameworks.
# Instead of returning a node name (str), this function returns a list of
# Send objects — one per task. LangGraph dispatches them all in parallel.
# ---------------------------------------------------------------------------
def fan_out(state: State) -> list[Send]:
    return [
        Send("research", {"task": task, "question": state["question"]})
        for task in state["tasks"]
    ]


# ---------------------------------------------------------------------------
# Graph definition
# ---------------------------------------------------------------------------
builder = StateGraph(State)

builder.add_node("plan", plan)
builder.add_node("research", research)
builder.add_node("synthesize", synthesize)

builder.add_edge(START, "plan")

# fan_out returns Send objects → LangGraph creates parallel branches
builder.add_conditional_edges("plan", fan_out, ["research"])

builder.add_edge("research", "synthesize")
builder.add_edge("synthesize", END)

graph = builder.compile()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(question: str) -> str:
    result = graph.invoke({"question": question})
    return result["final_answer"]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    questions = [
        "What are the trade-offs between Python, Go, and Rust for building a high-performance web API?",
    ]
    for q in questions:
        print("=" * 60)
        print(f"Question: {q}")
        print("=" * 60)
        answer = run(q)
        print(f"\nFinal answer:\n{answer}")
        print()
