# agent-cookbook

A hands-on learning repo for building LLM agents in Python. Each section introduces new concepts — start at `01_basics` and work forward.

## Structure

```
01_basics/       # Raw API calls, multi-turn chat, first tool use
02_tools/        # Code execution, file I/O — reusable tool implementations
03_memory/       # Conversation buffers, local vector store (RAG)
04_multi_agent/  # Agent handoffs, orchestrator + worker patterns
05_frameworks/   # LangChain, LlamaIndex, CrewAI, LangGraph — same problems, different tools
api/             # FastAPI — expose agents as HTTP endpoints
shared/          # Anthropic client, shared memory interface
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
```

## Learning path

Work through these in order — each file builds on the last.

| File | Concepts |
|------|----------|
| `01_basics/01_hello.py` | Single API call, response structure |
| `01_basics/02_chat.py` | Multi-turn conversation, message history |
| `01_basics/03_tools.py` | Tool definitions, the agentic loop |
| `02_tools/code_exec.py` | Agent writes and runs Python code |
| `02_tools/file_tools.py` | File I/O as agent tools |
| `03_memory/buffer.py` | Sliding window memory + auto-summarization |
| `03_memory/vector_store.py` | Local RAG with ChromaDB |
| `04_multi_agent/` | Multi-agent patterns *(coming soon)* |
| `05_frameworks/langchain/agent.py` | LangChain: `@tool`, `AgentExecutor`, memory |
| `05_frameworks/llamaindex/agent.py` | LlamaIndex: `FunctionTool`, `FunctionCallingAgent` |
| `05_frameworks/crewai/crew.py` | CrewAI: multi-agent crew with roles and tasks |
| `05_frameworks/langgraph/agent.py` | LangGraph: agentic loop as an explicit state graph |

### Run any example

```bash
python 01_basics/01_hello.py
python 01_basics/03_tools.py
python 02_tools/code_exec.py
```

### Run the API

```bash
uvicorn api.main:app --reload
# Docs at http://localhost:8000/docs
```

## Stack

- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
- [FastAPI](https://fastapi.tiangolo.com/)
- [ChromaDB](https://www.trychroma.com/) — local vector store
- [LangChain](https://python.langchain.com/) + [langchain-anthropic](https://python.langchain.com/docs/integrations/chat/anthropic/)
- [LlamaIndex](https://docs.llamaindex.ai/)
- [CrewAI](https://docs.crewai.com/)
- [LangGraph](https://langchain-ai.github.io/langgraph/)
