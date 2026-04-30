"""
vector_store.py — local RAG with ChromaDB.

Concepts introduced:
  - Embedding text into vectors for semantic search
  - Retrieval-Augmented Generation (RAG): fetch relevant docs, inject into prompt
  - ChromaDB as a zero-setup local vector store

Run: python 03_memory/vector_store.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import chromadb
from chromadb.utils import embedding_functions
from shared.client import client, DEFAULT_MODEL

# ---------------------------------------------------------------------------
# Setup: persistent local ChromaDB + default embedding function
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")

chroma = chromadb.PersistentClient(path=DB_PATH)

# Uses sentence-transformers locally — downloads ~90MB on first run
embedder = embedding_functions.DefaultEmbeddingFunction()

collection = chroma.get_or_create_collection(
    name="agent_docs",
    embedding_function=embedder,
)


# ---------------------------------------------------------------------------
# Document management
# ---------------------------------------------------------------------------
def add_documents(docs: list[str], ids: list[str] | None = None) -> None:
    if ids is None:
        ids = [f"doc_{i}" for i in range(len(docs))]
    collection.upsert(documents=docs, ids=ids)
    print(f"Added {len(docs)} documents to vector store.")


def retrieve(query: str, n: int = 3) -> list[str]:
    results = collection.query(query_texts=[query], n_results=min(n, collection.count()))
    return results["documents"][0] if results["documents"] else []


# ---------------------------------------------------------------------------
# RAG: retrieve + generate
# ---------------------------------------------------------------------------
def rag_query(question: str) -> str:
    relevant = retrieve(question)
    if not relevant:
        context = "No relevant documents found."
    else:
        context = "\n\n".join(f"[Doc {i+1}] {doc}" for i, doc in enumerate(relevant))

    system = (
        "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
        "If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context}"
    )
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": question}],
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
SAMPLE_DOCS = [
    "LLM agents use large language models as a reasoning engine to plan and execute tasks.",
    "Tool use allows agents to call external functions like web search or code execution.",
    "RAG (Retrieval-Augmented Generation) grounds agent responses in retrieved documents.",
    "Multi-agent systems have specialized agents collaborate to solve complex problems.",
    "ChromaDB is an open-source vector database that runs locally with no setup required.",
    "Shared memory lets multiple agents read and write to the same state store.",
    "The agentic loop: the model responds, calls tools, receives results, repeats until done.",
]

if __name__ == "__main__":
    # Seed the vector store if empty
    if collection.count() == 0:
        add_documents(SAMPLE_DOCS, ids=[f"doc_{i}" for i in range(len(SAMPLE_DOCS))])

    print(f"Vector store has {collection.count()} documents.\n")

    questions = [
        "How does RAG work?",
        "What is the agentic loop?",
        "How do multiple agents share state?",
    ]

    for q in questions:
        print(f"Q: {q}")
        answer = rag_query(q)
        print(f"A: {answer}\n{'-'*50}\n")
