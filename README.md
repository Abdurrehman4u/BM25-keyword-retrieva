# BM25 FastAPI RAG

An independent RAG application for the supplied ISO 27001 PDF. It extracts text with pypdf, makes overlapping page-aware chunks, ranks them with BM25 lexical retrieval, then uses Groq to write an answer from the retrieved excerpts.

## API

Generation calls Groq's Chat Completions API using the model in `.env` (`GROQ_MODEL`). Retrieval is local BM25; no embedding service or vector database is used.

## Setup and run

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.ingest
uvicorn app.main:app --reload --port 8000
```

Before running, put your permitted copy of the PDF at `data/iso27001.pdf`; the PDF is excluded from Git, so each clone must provide its own copy. Open `http://127.0.0.1:8000/docs`. The first run creates `data/index.json`. `.env` is copied from the existing QuickRAG project and is excluded from Git.

`GET /health` shows the loaded chunk count. `POST /query` accepts `{"query":"What is required for information security risk assessment?","top_k":4}` and returns a grounded answer with page excerpts.

## Test

```powershell
python -m unittest discover -s tests -v
```

The tests check BM25 ranking, extraction and retrieval from the provided PDF, and Groq request construction without making a network call.
