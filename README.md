# Context Bridge

A secure, grounded RAG backend for internal policy documents. Users ask natural-language questions against a corpus of company policies, and the system returns answers retrieved only from documents their clearance level permits them to see.

## Setup Instructions

### Prerequisites

- Python 3.11+
- An API key for either Groq (free tier, default) or Anthropic

### Install

```bash
git clone git@github.com:ariel-lesmana/context-bridge.git
cd context-bridge
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Configure

Copy `.env.example` to `.env` and fill in your API key:

```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
LLM_MODEL=llama-3.3-70b-versatile

# or for Anthropic:
# LLM_PROVIDER=anthropic
# ANTHROPIC_API_KEY=sk-ant-...
# LLM_MODEL=claude-haiku-4-5

POLICIES_DIR=./data/policies
CHROMA_DIR=./data/chroma
SIMILARITY_THRESHOLD=0.4
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

## Configuring the Vector DB Locally

This project uses **ChromaDB in embedded persistent mode**. There is no separate server, no Docker container, and no database to provision.

- On first startup, ChromaDB creates a directory at `CHROMA_DIR` (default `./data/chroma`) and stores all vectors and metadata there.
- Subsequent boots reuse the existing store.
- To reset the vector store, delete the directory and restart the server — the indexer will re-ingest all documents from `POLICIES_DIR` on the next boot.

No separate ingestion command is needed. The indexer runs automatically on startup and is idempotent — unchanged files are skipped on subsequent boots.

## Running the API

```bash
uvicorn app.main:app --reload
```

The server will:

1. Boot at http://localhost:8000
2. Scan `data/policies/` and ingest any new or modified files into ChromaDB
3. Expose `/ask`, `/transcribe`, `/ask_audio`, and `/health`

Verify it's running:

```bash
curl http://localhost:8000/health
# {"status":"ok","indexed_files":8}
```

## Sample Test Documents

Sample policy documents are included in `data/policies/`. The filename convention `<n>__<security_level>.md` encodes the clearance required to retrieve each document:

| File | Clearance |
|---|---|
| `code_of_conduct__public.md` | public |
| `intern_leave__public.md` | public |
| `remote_work__employee.md` | employee |
| `expense_reimbursement__employee.md` | employee |
| `performance_review__manager.md` | manager |
| `hiring_headcount__manager.md` | manager |
| `exec_compensation__executive.md` | executive |
| `ma_strategy__executive.md` | executive |

Security levels: `public`, `employee`, `manager`, `executive`.

## Sample Requests

### Text endpoint — `POST /ask`

Grounded query (public user asking a public question):

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How many leave days do interns get?", "user_clearance": "public"}'
```

Response:

```json
{
  "answer": "Interns receive 5 days of paid leave per 6-month contract [intern_leave__public.md].",
  "grounded": true,
  "sources": ["intern_leave__public.md"],
  "top_score": 0.71
}
```

Clearance-blocked query (public user asking about executive content — should be blocked):

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the executive compensation structure?", "user_clearance": "public"}'
```

Response:

```json
{
  "answer": "Data not found in authorized policy documents.",
  "grounded": false,
  "sources": [],
  "top_score": 0.12
}
```

Same query with executive clearance:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the executive compensation structure?", "user_clearance": "executive"}'
```

### Speech endpoints — `POST /transcribe` and `POST /ask_audio`

Transcribe a canned audio sample:

```bash
curl -X POST http://localhost:8000/transcribe \
  -H "Content-Type: application/json" \
  -d '{"audio_id": "sample_001"}'
```

Response:

```json
{
  "audio_id": "sample_001",
  "transcript": "What is the intern leave policy?",
  "duration_ms": 150
}
```

Simulate a transcription failure:

```bash
curl -X POST http://localhost:8000/transcribe \
  -H "Content-Type: application/json" \
  -d '{"audio_id": "bad_audio"}'
# 422 Unprocessable Entity
```

Simulate a transcription timeout:

```bash
curl -X POST http://localhost:8000/transcribe \
  -H "Content-Type: application/json" \
  -d '{"audio_id": "timeout_case"}'
# 504 Gateway Timeout
```

End-to-end speech to grounded answer:

```bash
curl -X POST http://localhost:8000/ask_audio \
  -H "Content-Type: application/json" \
  -d '{"audio_id": "sample_001", "user_clearance": "public"}'
```

This chains the STT mock into the same retrieval and generation pipeline as `/ask`.

## Security-Level Enforcement

A user cannot retrieve content they are not authorized for. Enforcement happens in **one place**: the ChromaDB `where` filter in `PolicySearcher.search()`.

```python
self.vector_store.query(
    query_text=query,
    n_results=n,
    where={"security_level": user_clearance},  # DB-level filter
)
```

Three properties make this secure:

1. **Filtering happens at the database layer, not in Python.** A clearance mismatch means the chunk is never returned — not filtered out afterwards. There is no code path where an out-of-clearance chunk is loaded into memory.
2. **Security level is set at ingest time** from the filename suffix (`__<level>.md`). In production this would come from document metadata or a separate ACL table; filenames are a deliberate simplification for this assignment.
3. **The LLM never sees out-of-clearance content.** Because retrieval happens before generation, the context passed to the LLM contains only in-clearance chunks.

The test `tests/test_search_filter.py::test_public_clearance_cannot_see_executive_content` asserts this directly: it searches for executive content with public clearance and verifies that the returned chunks contain no exec-only strings.

## Fallback Behavior

The system defines explicit degradation modes rather than returning generic 500s:

- **No chunks match the clearance filter** → `grounded: false`, "Data not found" message. The LLM is not called.
- **Top similarity score below `SIMILARITY_THRESHOLD`** → `grounded: false`, "Data not found" message. This prevents the LLM from hallucinating answers when retrieval failed to find relevant content.
- **Retrieved context exceeds the token budget** → `ContextBuilder` ranks chunks by similarity score and greedily packs them up to 1,000 tokens. The lowest-scoring chunks are dropped; the request is not failed.
- **LLM transient failure** (timeout, rate limit, connection error) → tenacity retries with exponential backoff, up to 4 attempts, 1s → 10s. The original exception is re-raised on exhaustion so root causes appear in logs.
- **LLM hard failure after retries** → 503 Service Unavailable.
- **STT timeout** → 504 Gateway Timeout. The text `/ask` endpoint remains available as a fallback.
- **STT transcription failure** → 422 Unprocessable Entity with the error message.
