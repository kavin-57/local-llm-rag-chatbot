from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

import faiss
import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedChunk:
    id: int
    source: str
    chunk_index: int
    text: str
    score: float


class RAGService:
    def __init__(
        self,
        *,
        data_dir: str = str(Path(__file__).resolve().parent / "data"),
        embedding_model: str = "all-MiniLM-L6-v2",
        ollama_url: str = "http://127.0.0.1:11434",
        llm_model: str = "llama3.2:1b",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_model_name = embedding_model
        self.ollama_url = ollama_url.rstrip("/")
        self.llm_model = llm_model

        self._metadata_path = self.data_dir / "metadata.json"
        self._index_path = self.data_dir / "faiss.index"

        self._model: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict[str, Any]] = []
        self._lock = Lock()

        self._load_existing_store()

    @property
    def document_count(self) -> int:
        return len({item["source"] for item in self._metadata})

    @property
    def chunk_count(self) -> int:
        return len(self._metadata)

    @property
    def sources(self) -> list[str]:
        return sorted({item["source"] for item in self._metadata})

    def _remove_sources(self, names: set[str]) -> None:
        """Drop all chunks of the named files. The caller holds the lock."""
        keep = [i for i, item in enumerate(self._metadata) if item["source"] not in names]
        if len(keep) == len(self._metadata):
            return
        if keep:
            vectors = np.vstack([self._index.reconstruct(i) for i in keep])
            self._index = faiss.IndexFlatIP(vectors.shape[1])
            self._index.add(vectors)
        else:
            self._index = None
            self._index_path.unlink(missing_ok=True)
        self._metadata = [{**self._metadata[i], "id": n} for n, i in enumerate(keep)]

    def delete_document(self, name: str) -> bool:
        with self._lock:
            if name not in self.sources:
                return False
            self._remove_sources({name})
            self._save_store()
            return True

    def _load_embedding_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def _load_existing_store(self) -> None:
        if self._metadata_path.exists():
            with self._metadata_path.open("r", encoding="utf-8") as f:
                self._metadata = json.load(f)

        if self._index_path.exists():
            self._index = faiss.read_index(str(self._index_path))

    def _save_store(self) -> None:
        if self._index is not None:
            faiss.write_index(self._index, str(self._index_path))

        with self._metadata_path.open("w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)

    def reset_store(self) -> None:
        with self._lock:
            self._index = None
            self._metadata = []
            if self._index_path.exists():
                self._index_path.unlink()
            if self._metadata_path.exists():
                self._metadata_path.unlink()

    def check_ollama_health(self) -> bool:
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            response.raise_for_status()
            return True
        except Exception:
            return False

    def ingest_documents(self, documents: list[tuple[str, bytes]]) -> dict[str, Any]:
        with self._lock:
            all_chunks: list[tuple[str, int, str]] = []
            for filename, content in documents:
                text = self._extract_text(filename, content)
                if not text.strip():
                    continue

                chunks = self._chunk_text(text)
                for chunk_idx, chunk in enumerate(chunks):
                    all_chunks.append((filename, chunk_idx, chunk))

            if not all_chunks:
                return {
                    "ingestedDocuments": 0,
                    "ingestedChunks": 0,
                    "sources": [],
                }

            model = self._load_embedding_model()
            chunk_texts = [chunk for _, _, chunk in all_chunks]
            embeddings = model.encode(
                chunk_texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32")

            # A file uploaded again replaces its earlier version.
            self._remove_sources({source for source, _, _ in all_chunks})

            if self._index is None:
                self._index = faiss.IndexFlatIP(embeddings.shape[1])

            self._index.add(embeddings)

            now = datetime.now(timezone.utc).isoformat()
            start_id = len(self._metadata)
            for i, (source, chunk_idx, text) in enumerate(all_chunks):
                self._metadata.append(
                    {
                        "id": start_id + i,
                        "source": source,
                        "chunkIndex": chunk_idx,
                        "text": text,
                        "createdAt": now,
                    }
                )

            self._save_store()

            return {
                "ingestedDocuments": len({source for source, _, _ in all_chunks}),
                "ingestedChunks": len(all_chunks),
                "sources": sorted({source for source, _, _ in all_chunks}),
            }

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        if not self._index or not self._metadata:
            return []

        model = self._load_embedding_model()
        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        k = min(max(top_k, 1), len(self._metadata))
        scores, indices = self._index.search(query_embedding, k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            meta = self._metadata[idx]
            results.append(
                RetrievedChunk(
                    id=meta["id"],
                    source=meta["source"],
                    chunk_index=meta["chunkIndex"],
                    text=meta["text"],
                    score=float(score),
                )
            )

        return results

    def chat(self, query: str, top_k: int = 4) -> dict[str, Any]:
        if not query.strip():
            return {"answer": "Please provide a question.", "sources": []}

        retrieved = self.retrieve(query, top_k=top_k)
        if not retrieved:
            return {
                "answer": "I don't have any indexed document context yet. Please upload documents first.",
                "sources": [],
            }

        answer = self._generate_with_ollama(query, retrieved)
        sources = [
            {
                "id": f"S{i + 1}",
                "source": item.source,
                "chunkIndex": item.chunk_index,
                "score": round(item.score, 4),
                "snippet": item.text[:280].strip(),
            }
            for i, item in enumerate(retrieved)
        ]

        return {
            "answer": answer,
            "sources": sources,
        }

    def _generate_with_ollama(self, query: str, chunks: list[RetrievedChunk]) -> str:
        context_blocks = []
        for i, chunk in enumerate(chunks, start=1):
            context_blocks.append(
                f"[S{i}] source={chunk.source} chunk={chunk.chunk_index}\n{chunk.text}"
            )

        prompt = (
            "You are a grounded document assistant. Use ONLY the provided context to answer.\n"
            "If the context does not contain enough information, clearly say so.\n"
            "Cite relevant sources inline using the source IDs like [S1], [S2].\n\n"
            f"Question:\n{query}\n\n"
            "Context:\n"
            + "\n\n".join(context_blocks)
            + "\n\nAnswer:"
        )

        response = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.llm_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=180,
        )
        response.raise_for_status()
        payload = response.json()

        answer = str(payload.get("response", "")).strip()
        if not answer:
            return "I could not generate an answer from the retrieved context."
        return answer

    def _extract_text(self, filename: str, content: bytes) -> str:
        extension = Path(filename).suffix.lower()

        if extension in {".txt", ".md", ".markdown", ".csv", ".json"}:
            return content.decode("utf-8", errors="ignore")

        if extension == ".pdf":
            reader = PdfReader(BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)

        raise ValueError(f"Unsupported file type: {filename}")

    def _chunk_text(self, text: str, chunk_size: int = 180, overlap: int = 30) -> list[str]:
        words = text.split()
        if not words:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = max(end - overlap, start + 1)

        return chunks


def build_rag_service() -> RAGService:
    return RAGService(
        data_dir=os.getenv("RAG_DATA_DIR", str(Path(__file__).resolve().parent / "data")),
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        ollama_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        llm_model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
    )
