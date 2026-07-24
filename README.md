# Local LLM Document Q&A Chatbot (RAG)

This project implements **Task 2** end-to-end:

- Local open-source LLM hosted with **Ollama** (`llama3.2:1b`)
- Document ingestion pipeline (chunking + embeddings + FAISS indexing)
- Semantic retrieval and grounded answer generation with citations
- Embeddings via **sentence-transformers** (`all-MiniLM-L6-v2`)
- **FastAPI** backend APIs for ingestion/chat
- Responsive **Next.js** chatbot UI that displays answer sources

## Architecture

1. User uploads docs in Next.js UI
2. Next.js calls FastAPI `/ingest`
3. FastAPI extracts text, chunks it, embeds chunks, stores vectors in FAISS
4. User asks question via Next.js UI
5. FastAPI retrieves top-k semantic chunks from FAISS
6. FastAPI prompts local Ollama model with only retrieved context
7. Answer + source snippets are returned and displayed in UI

## Backend Setup (FastAPI + Ollama)

```bash
# 1) start Ollama and pull model
ollama pull llama3.2:1b
ollama serve

# 2) install backend deps
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# 3) run FastAPI
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

## Frontend Setup (Next.js)

```bash
npm install
npm run dev
```

The app uses:

```bash
NEXT_PUBLIC_RAG_API_URL=http://127.0.0.1:8000
```

## API Endpoints

- `GET /health`
- `GET /documents`
- `POST /ingest` (multipart files)
- `POST /chat` (`{ message, topK }`)

## Notes

- FAISS index and metadata are persisted under `backend/data/`.
- Supported ingestion formats: `.txt`, `.md`, `.markdown`, `.csv`, `.json`, `.pdf`.
- Answers are grounded and instructed to cite retrieved sources as `[S1]`, `[S2]`, etc.
