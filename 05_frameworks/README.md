# 05 — Frameworks

Each subdirectory rebuilds the same weather + calculator agent from
`01_basics/03_tools.py` using a different framework, so you can see exactly
what the framework is doing for you (and what it hides).

## Files

| Framework | File | Key concept |
|-----------|------|-------------|
| LangChain | `langchain/agent.py` | `@tool` decorator, `AgentExecutor`, `ConversationBufferWindowMemory` |
| LlamaIndex | `llamaindex/agent.py` | `FunctionTool`, `FunctionCallingAgent`, `ChatMemoryBuffer` |
| CrewAI | `crewai/crew.py` | `Agent`, `Task`, `Crew` — multi-agent sequential workflow |
| LangGraph | `langgraph/agent.py` | Explicit state graph — the agentic loop as visible nodes + edges |
| LangGraph | `langgraph/parallel_research.py` | Dynamic parallel fan-out via `Send` — N research nodes run simultaneously |
| LangGraph | `langgraph/hitl.py` | Human-in-the-loop: `interrupt_before`, `MemorySaver` checkpointing, approve/deny tool calls |

## What each framework trades off

**LangChain** — broad ecosystem, lots of integrations. Hides the tool-use loop
completely. Good default choice for production agents.

**LlamaIndex** — originally built for RAG; its agent layer is solid but the
real strength is the document/index tooling around it.

**CrewAI** — purpose-built for multi-agent collaboration. Adds role/goal/backstory
to each agent which shapes its system prompt. Less suitable for single-agent use.

**LangGraph** — makes the loop *explicit* as a directed graph. More code than
the others, but you can see and modify every step. Best for complex flows with
branching, human-in-the-loop, or parallel agents. The `Send` API enables
dynamic fan-out: instead of returning a node name, return a list of `Send`
objects and LangGraph dispatches them all in parallel, merging results back
via state reducers.

## Setup

Uncomment the relevant lines in `requirements.txt` before installing:

```bash
# For LangChain and LangGraph (they share langchain-anthropic)
pip install langchain langchain-anthropic langgraph

# For LlamaIndex
pip install llama-index llama-index-llms-anthropic

# For CrewAI
pip install crewai
```

## Run

```bash
python 05_frameworks/langchain/agent.py
python 05_frameworks/llamaindex/agent.py
python 05_frameworks/crewai/crew.py
python 05_frameworks/langgraph/agent.py
```
