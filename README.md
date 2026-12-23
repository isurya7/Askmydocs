# AskMyDocs

A REST API that answers questions about your PDF and TXT documents, with sources.

## Problem
Finding one fact in long documents is slow, and a general chatbot doesn't know
your files and may invent answers. AskMyDocs retrieves relevant passages first
and asks the model to answer only from them.

## Architecture
```
Upload -> validate -> extract -> chunk -> embed -> ChromaDB
Question -> embed -> search -> threshold -> Gemini -> answer + sources
```

## Technology stack
Python 3.12, FastAPI, Pydantic, ChromaDB, Sentence Transformers
(all-MiniLM-L6-v2), Gemini API, pypdf, LangChain Text Splitters, pytest, Docker

## RAG workflow
1. Text is split into overlapping chunks and each chunk is embedded.
2. The question is embedded with the same model.
3. The top-k closest chunks are retrieved; weak matches are dropped.
4. Gemini answers from those chunks and names the ones it used.
5. If nothing supports an answer, the API says so.

## Folder structure
```
app/
  main.py          app setup
  schemas.py       request and response models
  api/             routes and dependencies
  core/            configuration and errors
  services/        processing, embeddings, vector store, LLM, RAG
tests/             pytest suite
docs/              technical explanation
```

## Installation
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload --reload-dir app
```
Interactive docs: http://127.0.0.1:8000/docs

## Configuration (.env)
| Variable | Default |
|---|---|
| GEMINI_API_KEY | none (needed to ask questions) |
| GEMINI_MODEL | gemini-3.5-flash-lite |
| EMBEDDING_MODEL | sentence-transformers/all-MiniLM-L6-v2 |
| CHROMA_PERSIST_DIR | ./data/chroma |
| CHROMA_COLLECTION | askmydocs |
| CHUNK_SIZE / CHUNK_OVERLAP | 800 / 150 characters |
| MAX_FILE_SIZE_MB | 10 |
| TOP_K | 4 |
| SIMILARITY_THRESHOLD | 0.30 |
| LOG_LEVEL | INFO |

## API
| Method and path | Success | Errors |
|---|---|---|
| GET /health | 200 | |
| POST /documents/upload (form field `file`) | 201 | 409, 413, 415, 422 |
| GET /documents | 200 | |
| DELETE /documents/{document_id} | 200 | 404 |
| POST /chat/ask | 200 | 422, 503 |

### Examples
```bash
curl -F "file=@falcon.txt" http://127.0.0.1:8000/documents/upload

curl -X POST http://127.0.0.1:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who is the team lead of Project Falcon?"}'
```
Example response:
```json
{
  "answer": "The team lead is Priya Sen.",
  "answer_found": true,
  "sources": [{"document_id": "<sha256>", "filename": "falcon.txt",
               "excerpt": "Project Falcon launches on...", "score": 0.62}]
}
```
Errors share one shape:
```json
{"error": {"code": "document_not_found",
           "message": "No document with that ID.", "details": null}}
```

## Testing
```bash
pytest -v
```
38 tests. They use fake models, so no API key is needed.

## Docker
```bash
docker build -t askmydocs .
docker run -p 8000:8000 --env-file .env -v askmydocs-data:/app/data askmydocs
```

## Limitations
- No authentication or per-user documents.
- Scanned PDFs are not supported (no OCR).
- Ingestion happens during the request.
- File size is checked after the server receives the upload.
- Duplicate locking works within one process only.
- Listing documents reads all chunk metadata.
- No conversation memory.
- The similarity threshold is not systematically tuned.
- Retrieved text is sent to Google; avoid sensitive files.
- Changing the embedding model requires re-indexing.

## Future improvements
Authentication, background ingestion, OCR, re-ranking, hybrid keyword and
vector search, and an evaluation set for retrieval quality.
