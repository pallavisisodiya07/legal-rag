# Legal Document Intelligence System

A Retrieval-Augmented Generation (RAG) application that answers plain-English
questions about a legal document — a lease, contract, or notice — using **only**
the text of that document, and **citing** the passages it relied on. If the
answer is not in the document, it says so instead of guessing (*cite-or-abstain*).

This is the working MVP / foundation for the capstone described in the project
plan. It runs and is tested out of the box with **no API keys and no model
downloads**, and is structured so you can swap in real LLMs, neural embeddings,
a vector database, and a job queue as you build toward the full system.

> **Not legal advice.** This is an informational tool. Every answer carries a
> disclaimer recommending a licensed attorney for real decisions.

---

## What's inside

```
legal-rag/
  app/
    main.py            FastAPI app + endpoints (/upload, /query, /health)
    config.py          Env-driven settings
    chunking.py        Legal-aware document chunking
    embeddings.py      Pluggable embedders (TF-IDF default)
    embedders_optional.py  Sentence-Transformers / OpenAI embedders
    vector_store.py    In-memory per-document index
    rag.py             Retrieval + cite-or-abstain policy
    llm.py             Answer generation (offline + Anthropic + OpenAI)
    schemas.py         Pydantic request/response models
  static/index.html    Minimal web UI
  tests/               pytest suite (chunking, RAG, API)
  sample_docs/         A sample lease for testing/demo
  Dockerfile, docker-compose.yml, requirements.txt, .env.example
```

## How it works

1. **Ingestion** — the uploaded document is split into clause/paragraph-aware
   chunks, which are embedded and stored.
2. **Retrieval** — the question is embedded and compared against the chunks;
   the most similar passages are returned.
3. **Generation** — the retrieved passages are passed to the generator, which
   answers using only that context and cites the passages by number. If the top
   similarity is below a threshold (or the generator finds no answer), the system
   abstains.

---

## Quickstart (local, offline)

```bash
cd legal-rag
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload
# open http://localhost:8000  and upload sample_docs/sample_lease.txt
```

Try questions like *"How much is the security deposit?"* or *"How much notice
must the landlord give before entering?"* — then try *"What is the capital of
France?"* to see it abstain.

## Run the tests

```bash
python -m pytest -q
```

The suite covers chunking, retrieval, the cite-or-abstain policy, and the HTTP
API (upload → query, abstention, unknown-document handling).

---

## Switching on a real LLM and neural embeddings

The offline mode uses an **extractive** answer (it returns the most relevant
sentence with a citation) so the app works with zero setup. For fluent,
synthesized answers, point it at a real model:

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...
export MODEL=<current-claude-model>     # from https://docs.claude.com
# (or LLM_PROVIDER=openai with OPENAI_API_KEY)
```

For stronger retrieval, use neural embeddings:

```bash
pip install sentence-transformers
export EMBEDDING_PROVIDER=sentence-transformers
```

The grounded system prompt (in `app/llm.py`) instructs the model to answer only
from the provided passages, cite them, and reply "I could not find this in your
document" otherwise.

---

## Run with Docker

```bash
docker compose up --build
# http://localhost:8000
```

Pass keys through the environment (see `docker-compose.yml` comments and
`.env.example`).

---

## Deployment

> Deploying to a cloud provider uses **your own account and credentials**, so
> you run these steps yourself — they can't be done on your behalf. All of them
> just deploy the container this repo already builds.

**Option A — Render (simplest):**
1. Push this folder to a GitHub repository.
2. In Render, create a **New Web Service** from that repo.
3. Render detects the `Dockerfile` automatically. Set the port to `8000`.
4. Add any environment variables (`LLM_PROVIDER`, `ANTHROPIC_API_KEY`, `MODEL`).
5. Deploy. Render gives you a public URL.

**Option B — Fly.io:**
```bash
fly launch        # detects the Dockerfile; choose a region
fly secrets set ANTHROPIC_API_KEY=sk-ant-... MODEL=<model> LLM_PROVIDER=anthropic
fly deploy
```

**Option C — Azure (ties into your cloud coursework):**
1. Build and push the image to Azure Container Registry (`az acr build`).
2. Create an **Azure Container App** (or App Service for Containers) from that image.
3. Set the target port to `8000` and add your environment variables.
4. Azure provides the public ingress URL.

For any option, confirm the service is healthy by hitting `/health`.

---

## Roadmap to the full capstone

The MVP intentionally keeps a few things simple. These are the upgrades that
turn it into the complete project — and the strongest things to demo:

- **Distributed ingestion (Distributed Systems):** move document parsing /
  OCR / embedding onto a worker pool behind Redis or RabbitMQ (already stubbed
  in `docker-compose.yml`) so uploads are processed asynchronously and scale
  independently of the API.
- **Persistent vector DB (Cloud / ML):** replace the in-memory store with
  Qdrant or Postgres + pgvector for durability and multi-document search.
- **Trained models (ML):** fine-tune sentence embeddings on legal text and
  train a **clause classifier on the CUAD dataset** ("show me the termination
  clause"); add a cross-encoder reranker. Measure the gain at each step.
- **Evaluation harness (ML):** measure retrieval quality (e.g. LegalBench-RAG)
  and, crucially, **citation accuracy / hallucination rate**. Honest measurement
  is the part reviewers respect most.
- **Hybrid search:** combine keyword + semantic retrieval so exact terms
  (defined words, section numbers) aren't missed.
- **Auth & privacy:** per-user document isolation; a fully local model option so
  sensitive documents never leave the machine.

## How it maps to your courses

| Course | In this project |
|---|---|
| Artificial Intelligence | LLM orchestration, grounded prompting, retrieval |
| Machine Learning | Embeddings, similarity search; (roadmap) fine-tuning + clause classifier + evaluation |
| Distributed Systems | (Roadmap) queue + worker pool decoupled from the API |
| Cloud Computing | Containerized deploy, env-based config; (roadmap) managed vector DB + scaling |
