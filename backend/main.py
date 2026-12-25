from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.rag_service import build_rag_service

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".pdf"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User question")
    topK: int = Field(default=4, ge=1, le=10)


class SourceItem(BaseModel):
    id: str
    source: str
    chunkIndex: int
    score: float
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


app = FastAPI(
    title="Local LLM RAG API",
    version="1.0.0",
    description="FastAPI backend for local document Q&A with Ollama + FAISS.",
)

rag_service = build_rag_service()

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "indexedDocuments": rag_service.document_count,
        "indexedChunks": rag_service.chunk_count,
        "ollamaReachable": rag_service.check_ollama_health(),
    }


@app.get("/documents")
def documents() -> dict[str, Any]:
    return {
        "indexedDocuments": rag_service.document_count,
        "indexedChunks": rag_service.chunk_count,
        "sources": rag_service.sources,
    }


@app.delete("/documents/{name}")
def delete_document(name: str) -> dict[str, Any]:
    if not rag_service.delete_document(name):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"ok": True}


@app.delete("/documents")
def delete_all_documents() -> dict[str, Any]:
    rag_service.reset_store()
    return {"ok": True}


@app.post("/ingest")
def ingest(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files were provided.")

    payloads: list[tuple[str, bytes]] = []
    for file in files:
        name = Path(file.filename or "uploaded-file").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {name}")
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"{name} is too large.")
        if not content:
            continue
        payloads.append((name, content))

    if not payloads:
        raise HTTPException(status_code=400, detail="All uploaded files were empty.")

    try:
        result = rag_service.ingest_documents(payloads)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to ingest documents: {error}") from error

    if not result["ingestedChunks"]:
        raise HTTPException(status_code=422, detail="No text could be read from the file(s).")

    return {
        "ok": True,
        **result,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        response = rag_service.chat(request.message, top_k=request.topK)
        return ChatResponse(**response)
    except requests.RequestException as error:
        raise HTTPException(
            status_code=503,
            detail="Ollama did not answer. Check that it is running and the model is pulled.",
        ) from error
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to generate response: {error}") from error
