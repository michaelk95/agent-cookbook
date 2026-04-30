"""
FastAPI app — exposes agents as HTTP endpoints.

Start server: uvicorn api.main:app --reload
Docs:         http://localhost:8000/docs
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import chat, tools

app = FastAPI(title="LLM Agent Examples", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/chat", tags=["chat"])
app.include_router(tools.router, prefix="/tools", tags=["tools"])


@app.get("/")
def root():
    return {"message": "LLM Agent API running", "docs": "/docs"}
