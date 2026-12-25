# Local LLM Document Q&A Chatbot (RAG)

Upload documents and ask questions about them. Answers come with the passages they were based on. The language model, embeddings and search all run on your own computer.

- **LLM:** `llama3.2:1b` on [Ollama](https://ollama.com)
- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Search:** FAISS
- **Backend:** FastAPI
- **Web page:** Next.js, React and Tailwind CSS

## How it works

```
upload -> extract text -> 180-word chunks -> embeddings -> FAISS
question -> 4 closest chunks -> prompt to Ollama -> answer with [S1], [S2] citations
```

## Run it

Needs Python 3.11 to 3.13, Node.js 20.9 or newer, and Ollama.

```powershell
ollama pull llama3.2:1b

python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
uvicorn backend.main:app
```

In a second terminal:

```powershell
npm install
npm run dev
```

Open http://localhost:3000. The first upload downloads the embedding model, so it takes longer.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Index size and whether Ollama is reachable |
| GET | `/documents` | Indexed documents |
| POST | `/ingest` | Upload files (`.txt .md .markdown .csv .json .pdf`) |
| POST | `/chat` | `{"message": "...", "topK": 4}` |
| DELETE | `/documents/{name}` | Remove one document |
| DELETE | `/documents` | Remove all |

## Configuration

| Variable | Default |
|---|---|
| `OLLAMA_MODEL` | `llama3.2:1b` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` |
| `RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `RAG_DATA_DIR` | `backend/data` |
| `MAX_UPLOAD_MB` | `20` |
| `CORS_ORIGINS` | the local web page |
| `NEXT_PUBLIC_RAG_API_URL` | `http://127.0.0.1:8000` (set in `.env.local`) |

## Notes

- There is no sign-in, so keep the servers on your own computer.
- A 1B model is fast but can be wrong. Check the listed sources.
- Scanned PDFs without a text layer cannot be read.
