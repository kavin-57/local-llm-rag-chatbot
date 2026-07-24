# Local RAG Backend (FastAPI + Ollama + FAISS)

This backend provides document ingestion and grounded Q&A using:

- **LLM**: `llama3.2:1b` served by **Ollama**
- **Embeddings**: `all-MiniLM-L6-v2` from **sentence-transformers**
- **Vector DB**: **FAISS** (stored locally on disk)

## 1) Start Ollama

Install Ollama, then pull and serve the model:

```bash
ollama pull llama3.2:1b
ollama serve
```

> By default, this API expects Ollama at `http://127.0.0.1:11434`.

## 2) Install Python dependencies

From project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

## 3) Run FastAPI

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

## 4) Configure frontend

Set this in your `.env` for Next.js:

```bash
NEXT_PUBLIC_RAG_API_URL=http://127.0.0.1:8000
```

## API Endpoints

- `GET /health` → API and index status
- `GET /documents` → indexed doc/chunk counts
- `POST /ingest` → multipart upload (`files`) to index documents
- `POST /chat` → grounded answer with citations

## Notes

- Indexed artifacts are stored in `backend/data/`.
- Supported text extraction: `.txt`, `.md`, `.markdown`, `.csv`, `.json`, `.pdf`.
- The assistant is instructed to answer **only from retrieved chunks** and cite sources like `[S1]`.
