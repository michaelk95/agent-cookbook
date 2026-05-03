# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add ANTHROPIC_API_KEY
```

Framework packages (LangChain, LlamaIndex, CrewAI, LangGraph) are commented out in `requirements.txt` — uncomment the relevant lines before running `05_frameworks/` examples.

## Running Examples

Each script is standalone:

```bash
python 01_basics/01_hello.py
python 04_multi_agent/orchestrator.py
```

Run the FastAPI server:

```bash
uvicorn api.main:app --reload
# Docs at http://localhost:8000/docs
```

No test suite — the scripts themselves are the demonstrations.

## Git conventions

Do not include AI/Claude attribution in commit messages or PR descriptions. Write commits as the human author.

## Architecture

This is a progressive learning repo. Each section introduces patterns that later sections build on.

**Learning path (in order):** `01_basics/` → `02_tools/` → `03_memory/` → `04_multi_agent/` → `05_frameworks/` → `api/`

### Core patterns

**Agentic loop** (`01_basics/03_tools.py`): The foundational pattern used everywhere — call the model, check `stop_reason == "tool_use"`, execute tools, append results, repeat. Every subsequent example is a variation on this loop.

**Shared utilities** (`shared/`):
- `shared/client.py` — exports a single `client` (Anthropic SDK) and `DEFAULT_MODEL = "claude-sonnet-4-6"`. All examples import from here.
- `shared/memory.py` — in-process key-value store and per-agent message history. Used by `04_multi_agent/` for coordination between agents.

### Section-by-section

| Section | Key concept | Notable files |
|---|---|---|
| `01_basics/` | Raw API, multi-turn, tool use | `03_tools.py` — reference agentic loop |
| `02_tools/` | Code execution, file I/O as tools | `file_tools.py` — path traversal prevention via `workspace/` |
| `03_memory/` | Sliding buffer, vector RAG | `buffer.py` — auto-summarizes on overflow; `vector_store.py` — ChromaDB RAG |
| `04_multi_agent/` | Orchestration patterns | `orchestrator.py` — hub-and-spoke; `handoff.py` — sequential pipeline |
| `05_frameworks/` | Framework abstractions | All reimplement the same weather+calculator agent for direct comparison |
| `api/` | HTTP endpoints | Stateless: client owns history; server runs tool loop per request |

### Multi-agent coordination (`04_multi_agent/`)

- **`handoff.py`**: Sequential pipeline — planner → coder → reviewer. Each stage reads/writes via `shared.memory`.
- **`orchestrator.py`**: Hub-and-spoke — orchestrator LLM dispatches to `researcher`, `coder`, `critic` workers implemented as tools.

### Framework comparison (`05_frameworks/`)

All five files implement identical functionality (weather + calculator agent). Read them side-by-side to see what each framework abstracts:
- `langchain/agent.py` — `@tool` decorator + `AgentExecutor` hides the loop
- `llamaindex/agent.py` — `FunctionTool.from_defaults()` + `FunctionCallingAgent`
- `crewai/crew.py` — role-based agents with `Task` chaining
- `langgraph/agent.py` — explicit state graph with `StateGraph`
- `langgraph/parallel_research.py` — parallel fan-out via `Send` API
- `langgraph/hitl.py` — human-in-the-loop with `interrupt_before` and `MemorySaver` checkpoints
