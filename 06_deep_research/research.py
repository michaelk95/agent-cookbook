"""
research.py — deep research agent.

Pattern:
  Topic → Planner → N sub-questions
                          ↓  (loop until confident)
                    search tool → results
                    fetch tool  → full content
                    LLM extracts key facts → appended to knowledge base
                    LLM decides: done? or generate follow-up questions?
                          ↓
                    Synthesizer → structured report

What makes this "deep" vs a single LLM call:
  - Explicit plan: the agent knows what it's trying to find out before searching
  - Iterative: findings generate follow-up questions (breadth-first expansion)
  - Knowledge base: gathered facts are accumulated and passed to synthesis
  - Confidence check: the agent decides when it has enough to answer well

Concepts introduced:
  - Plan-then-execute: separate planning pass before any research
  - Research state: tracking known facts, gaps, and follow-up questions
  - Iterative deepening: new questions emerge from existing findings
  - Synthesis with sourcing: final answer is grounded in gathered evidence

Note: web_search and fetch_page are mocked here. Replace the bodies of
      those functions with real HTTP calls or a search API to go live.

Run: python 06_deep_research/research.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
from dataclasses import dataclass, field
from shared.client import client, DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MAX_DEPTH = 2          # follow-up question rounds after the initial plan
MAX_QUESTIONS = 4      # questions per round (keeps costs predictable)
MAX_RESULTS_PER_QUERY = 3


# ---------------------------------------------------------------------------
# Research state
# ---------------------------------------------------------------------------
@dataclass
class ResearchState:
    topic: str
    findings: list[dict] = field(default_factory=list)   # {question, source, facts}
    all_questions: list[str] = field(default_factory=list)

    def add_finding(self, question: str, source: str, facts: str):
        self.findings.append({"question": question, "source": source, "facts": facts})

    def context_summary(self) -> str:
        if not self.findings:
            return "No findings yet."
        lines = []
        for f in self.findings:
            lines.append(f"Q: {f['question']}\nSource: {f['source']}\nFacts: {f['facts']}\n")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mock tools — replace these bodies with real implementations
# ---------------------------------------------------------------------------
def web_search(query: str) -> list[dict]:
    """Returns mock search results. Swap in a real search API here."""
    print(f"      [search] {query!r}")
    # In production: call SerpAPI, Brave Search, Exa, etc.
    return [
        {
            "title": f"Overview: {query}",
            "url": f"https://example.com/article-on-{query.replace(' ', '-')[:30]}",
            "snippet": (
                f"This article covers the key aspects of {query}. "
                "It discusses trade-offs, common patterns, and real-world performance characteristics. "
                "Several benchmarks and case studies are referenced."
            ),
        },
        {
            "title": f"Deep dive: {query} — practical guide",
            "url": f"https://docs.example.com/{query.replace(' ', '-')[:25]}-guide",
            "snippet": (
                f"A practitioner guide to {query} with concrete examples. "
                "Covers setup, configuration, performance tuning, and known limitations. "
                "Includes a comparison with common alternatives."
            ),
        },
        {
            "title": f"{query}: community discussion",
            "url": f"https://forum.example.com/t/{query.replace(' ', '-')[:20]}",
            "snippet": (
                f"Community consensus on {query}: experienced practitioners report mixed results "
                "depending on scale. Key factors include workload type, consistency requirements, "
                "and operational complexity tolerance."
            ),
        },
    ][:MAX_RESULTS_PER_QUERY]


def fetch_page(url: str) -> str:
    """Returns mock page content. Swap in an HTTP client + HTML parser here."""
    print(f"      [fetch] {url}")
    # In production: httpx.get(url), then readability/trafilatura to extract text
    topic_hint = url.split("/")[-1].replace("-", " ").replace("%20", " ")
    return (
        f"[Simulated page content for: {url}]\n\n"
        f"This resource provides detailed information about {topic_hint}. "
        "Key findings from this source:\n"
        "1. Performance characteristics vary significantly by workload type.\n"
        "2. Operational complexity is a common underestimated factor.\n"
        "3. Community benchmarks suggest 10–40% throughput differences under high write loads.\n"
        "4. Consistency guarantees differ and have correctness implications at scale.\n"
        "5. Migration costs and ecosystem maturity are practical considerations.\n"
        "The consensus recommendation is to test against your actual workload before committing."
    )


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for information on a query. Returns a list of results with title, url, and snippet.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": "Fetch the full text of a web page by URL. Use this to get more detail from a promising search result.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL to fetch"}
            },
            "required": ["url"],
        },
    },
]


def run_tool(name: str, inputs: dict) -> str:
    if name == "web_search":
        results = web_search(inputs["query"])
        return json.dumps(results, indent=2)
    if name == "fetch_page":
        return fetch_page(inputs["url"])
    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def llm_call(system: str, user: str, max_tokens: int = 1024) -> str:
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


def research_agent(question: str, state: ResearchState) -> str:
    """
    Runs the agentic loop for a single research question.
    Uses search + fetch tools, then returns extracted facts.
    """
    messages = [
        {
            "role": "user",
            "content": (
                f"Research this question thoroughly: {question}\n\n"
                f"Existing knowledge on the topic:\n{state.context_summary()}\n\n"
                "Use web_search to find relevant sources, then fetch_page on the most "
                "promising result to get full detail. Return a concise bullet-point summary "
                "of the key facts you found. Cite which URL each fact came from."
            ),
        }
    ]
    source_url = "unknown"

    while True:
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1024,
            system=(
                "You are a research analyst. Your job is to answer a specific research question "
                "by searching the web and reading sources. Be thorough but concise. "
                "Always fetch at least one page for full detail before summarising."
            ),
            messages=messages,
            tools=TOOLS,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            return next((b.text for b in response.content if hasattr(b, "text")), ""), source_url

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = run_tool(block.name, block.input)
                    # track the first URL fetched as the source
                    if block.name == "fetch_page":
                        source_url = block.input["url"]
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})


# ---------------------------------------------------------------------------
# Phase 1: Planner
# ---------------------------------------------------------------------------
def plan(topic: str) -> list[str]:
    """Ask the LLM to decompose the topic into focused research questions."""
    print(f"\n[Planner] Decomposing: {topic!r}")
    raw = llm_call(
        system=(
            "You are a research planner. Given a topic, produce a list of focused sub-questions "
            f"that together would give a complete picture. Return exactly {MAX_QUESTIONS} questions "
            "as a JSON array of strings. No explanation, just the array."
        ),
        user=f"Topic: {topic}",
    )
    try:
        questions = json.loads(raw)
        if not isinstance(questions, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        # fallback: extract lines that look like questions
        questions = [l.strip("- •123456789.") .strip() for l in raw.splitlines() if "?" in l]
    questions = questions[:MAX_QUESTIONS]
    print(f"[Planner] Generated {len(questions)} questions:")
    for i, q in enumerate(questions, 1):
        print(f"  {i}. {q}")
    return questions


# ---------------------------------------------------------------------------
# Phase 2: Research loop
# ---------------------------------------------------------------------------
def research_round(questions: list[str], state: ResearchState):
    """Run one round of research: answer each question, accumulate findings."""
    for question in questions:
        if question in state.all_questions:
            continue  # deduplicate
        state.all_questions.append(question)
        print(f"\n  [Research] Q: {question}")
        facts, source = research_agent(question, state)
        state.add_finding(question, source, facts)
        print(f"  [Research] Found {len(facts)} chars of facts")


def generate_followups(state: ResearchState) -> list[str]:
    """After a round, ask the LLM what gaps remain and what to dig into next."""
    raw = llm_call(
        system=(
            "You are a research analyst reviewing your current findings for gaps. "
            f"Identify up to {MAX_QUESTIONS} follow-up questions that would meaningfully "
            "deepen the research. Focus on gaps, contradictions, or missing specifics. "
            "Return a JSON array of question strings. If you have enough, return []."
        ),
        user=(
            f"Topic: {state.topic}\n\n"
            f"Current findings:\n{state.context_summary()}"
        ),
    )
    try:
        questions = json.loads(raw)
        if not isinstance(questions, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        questions = []
    return [q for q in questions[:MAX_QUESTIONS] if q not in state.all_questions]


# ---------------------------------------------------------------------------
# Phase 3: Synthesis
# ---------------------------------------------------------------------------
def synthesize(state: ResearchState) -> str:
    """Produce a final structured report from all gathered findings."""
    print(f"\n[Synthesizer] Writing report from {len(state.findings)} findings...")
    return llm_call(
        system=(
            "You are a research writer. Synthesize the provided research findings into a "
            "clear, structured report. Use headings: ## Overview, ## Key Findings, "
            "## Trade-offs, ## Recommendation. Cite sources inline as (source: <url>). "
            "Be direct and specific — no padding."
        ),
        user=(
            f"Topic: {state.topic}\n\n"
            f"Research findings:\n{state.context_summary()}"
        ),
        max_tokens=2048,
    )


# ---------------------------------------------------------------------------
# Deep research orchestrator
# ---------------------------------------------------------------------------
def deep_research(topic: str) -> str:
    state = ResearchState(topic=topic)

    # Phase 1: plan
    initial_questions = plan(topic)

    # Phase 2: iterative research
    print(f"\n[Research] Round 1 — {len(initial_questions)} questions")
    research_round(initial_questions, state)

    for depth in range(1, MAX_DEPTH + 1):
        followups = generate_followups(state)
        if not followups:
            print(f"\n[Research] No follow-up questions — research complete after {depth} round(s)")
            break
        print(f"\n[Research] Round {depth + 1} — {len(followups)} follow-up questions:")
        for q in followups:
            print(f"  → {q}")
        research_round(followups, state)

    # Phase 3: synthesize
    report = synthesize(state)

    print(f"\n[Done] {len(state.findings)} total findings, {len(state.all_questions)} questions answered")
    return report


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    topic = "What are the trade-offs between PostgreSQL and MongoDB for a high-write SaaS application?"

    print("=" * 60)
    print(f"TOPIC: {topic}")
    print("=" * 60)

    report = deep_research(topic)

    print("\n" + "=" * 60)
    print("RESEARCH REPORT:")
    print("=" * 60)
    print(report)
