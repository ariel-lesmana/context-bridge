# AI Usage Disclosure

I used Claude (via the web chat interface) as a pair programmer and
architect throughout this assignment. Here's how, what worked, and
what I had to correct.

## Prompt Strategy

I structured the build in phases and wrote one self-contained prompt per
phase, rather than one giant "build me a RAG system" prompt. Each prompt
specified:

- **Scope:** exactly which files to create, what classes and methods
  they should expose, and what NOT to do
- **Interfaces over implementations:** e.g., I had Claude define a
  `vector_store` Protocol in the indexer before the ChromaDB wrapper
  existed, so the ingestion pipeline could be tested with a fake
- **Verification criteria:** after each prompt I ran a manual smoke
  test before moving to the next prompt. If a phase didn't pass, I
  fixed it before building on top of it.

For the FastAPI middleware and retry wrapper specifically, I gave
Claude the exact library (`tenacity`), the exact exception classes to
catch, and the exact retry policy (4 attempts, exponential base 2,
1–10s). This prevented the common AI failure mode of "generic
try/except Exception that swallows everything."

## Correction Log

Three real corrections I had to make to AI-generated output.

### 1. Hallucinated model identifier

Claude scaffolded `.env.example` with `LLM_MODEL=claude-sonnet-4-6` and
hardcoded `claude-opus-4-6` as the default in `config.py`. Neither of
these model strings exists in the Anthropic API — the valid current
aliases are `claude-opus-4-5`, `claude-sonnet-4-5`, and
`claude-haiku-4-5`.

Worse, the resulting 400 error was masked by my tenacity retry wrapper,
which caught the `BadRequestError`, retried 4 times (wasting ~30
seconds), then raised a generic `RetryError`. FastAPI's handler
converted this into a flat 503 "LLM service unavailable," hiding the
real cause.

**Fix:** pinned to a real model string, and set `reraise=True` on the
tenacity decorator so the original exception propagates to logs on
final failure. This is exactly the kind of bug that makes
AI-generated code look fine in review but fall over in production —
the happy path works, and the error path hides its own cause.

**Lesson:** never trust AI-generated model identifiers, version
numbers, or API paths without verifying against current docs. And
retry wrappers should always surface the root cause on exhaustion.

### 2. Tight coupling to a single LLM vendor

The initial `LLMClient` imported `anthropic` directly, caught
`anthropic.APIError` subclasses in the retry path, and constructed the
client in `__init__`. This felt fine in isolation, but when my
Anthropic account hit a credit issue mid-build, swapping to Groq
required editing the client class itself — not flipping a config
flag.

**Fix:** refactored to an `LLMProvider` Protocol with concrete
`AnthropicProvider` and `GroqProvider` implementations, selected via
`settings.LLM_PROVIDER`. The rest of the app — the FastAPI endpoint,
the tests, the retry wrapper — is now vendor-agnostic.

This is also the foundation for the SLA fallback story in
`SLA_DESIGN.md`: when the primary provider rate-limits or times out,
the same interface makes it cheap to degrade to a secondary provider.

**Lesson:** when AI writes infrastructure code, it tends to reach for
whatever SDK was mentioned in the prompt and couple to it directly.
For anything crossing a trust boundary or vendor boundary, I should
specify the interface first and the implementation second.

### 3. Silent config override from a stale shell export

While debugging the model string issue, I exported `LLM_MODEL` in my
shell as a quick test. pydantic-settings prioritizes OS environment
variables over `.env` files, so even after I fixed `.env`, the app
kept reading the stale shell value. I only caught it by running
`python -c "from app.config import settings; print(settings.LLM_MODEL)"`
and noticing it didn't match `.env`.

**Fix:** `unset LLM_MODEL`, plus a note to myself that when config
behavior doesn't match the file on disk, the first debugging step is
always `env | grep` — not re-reading the code.

This one isn't really an AI correction — it's an AI-adjacent
correction. The bug was mine, but I only found it because I was
methodically verifying Claude's scaffolded code and noticed the
mismatch.

## Self-Code Review: The Embedding Function

Claude generated the `ChromaVectorStore.upsert` path using ChromaDB's
built-in sentence-transformers embedding function. Review:

**What's good:**
- Idempotent IDs: chunks use deterministic IDs
  (`{file_stem}::{chunk_index}`), so re-ingesting the same file
  overwrites rather than duplicating.
- Batching: ChromaDB's `collection.upsert` accepts lists, and the
  indexer passes all chunks for a file in a single call rather than
  one-at-a-time.

**What isn't production-ready:**
- **Not thread-safe in the current form.** The ChromaDB PersistentClient
  is instantiated once at app startup and shared across request
  handlers. ChromaDB's client is thread-safe for reads but concurrent
  writes during an in-flight ingestion could race with queries from
  `/ask`. In production I would either (a) separate the ingestion
  worker from the API process entirely, or (b) put ingestion behind an
  asyncio.Lock.
- **Embeddings are computed on the FastAPI event loop.**
  sentence-transformers is CPU-bound and synchronous. On the first
  query after boot, the model load alone can take 2–5 seconds, which
  blocks the event loop. In production this should run in a
  thread-pool executor (`asyncio.to_thread`) or on a dedicated worker.
- **No batch size cap.** A huge file that produces 10,000 chunks
  would upsert them in one call. ChromaDB handles this, but memory
  usage spikes. I would cap at ~200 chunks per batch.
- **No observability.** No metrics on upsert latency, embedding
  throughput, or failed writes. Fine for a take-home, not for prod.

If I were productionizing this I would pull ingestion out of the API
process entirely — a separate worker watches the policies directory,
embeds, and writes. The API only reads.

## What AI did well vs. what I wrote myself

- **Claude wrote:** scaffold, chunker, file watcher, indexer, vector
  store wrapper, search class, LLM provider protocol, retry wrapper,
  FastAPI endpoints, test suite.
- **I wrote:** this document, the README, the SLA design doc, sample
  policy documents, `.env` configuration, and the manual verification
  scripts in `scripts/`. I also directed the architecture at every
  step — the phase breakdown, interface-first design, and
  provider-agnostic LLM layer were my calls, not Claude's suggestions.

The split I'm happiest with: the security-critical code
(`PolicySearcher`, the `where` filter) was AI-generated, but I wrote
the test that proves it works (`test_public_clearance_cannot_see_executive_content`)
with explicit assertions on returned chunk metadata. That inversion —
AI writes the feature, human writes the proof — is how I want to work
with AI-generated code going forward.
