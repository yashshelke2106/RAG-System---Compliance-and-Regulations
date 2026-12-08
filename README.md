# Compliance & Regulatory Q&A Assistant

> A grounded, **citation-first** RAG service for regulated domains. It answers questions over compliance/regulatory PDFs with **verified citations** (*"per §4.2, page 2"*), **refuses** when the answer isn't in the corpus, and enforces **role-based document access inside the database query**. It ships with Postgres + pgvector, a Redis cache and rate limiter, JWT/API-key auth, Prometheus metrics, an audit trail, Docker Compose, and CI that blocks merges on eval regressions.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Store](https://img.shields.io/badge/store-Postgres%20%2B%20pgvector-336791)
![Tests](https://img.shields.io/badge/tests-69%20passing-2ecc9b)

---

## Architecture

```
                         ┌──────────── docker compose ─────────────────────────────────┐
 client ── JWT / API key ─►  api (FastAPI, N uvicorn workers)                            │
                         │    │ request-id · auth · rate limit (Redis) · answer cache    │
                         │    ▼                                                          │
                         │  retrieval ── pgvector HNSW (dense) ─┐  both with the ACL in │
                         │            └─ Postgres full-text ────┴─ the SQL WHERE clause │
                         │    ▼ RRF fusion ─► cross-encoder rerank                       │
                         │    ▼ gate 1: score < threshold ──► refuse (no LLM call)       │
                         │  generator: Claude | OpenAI | local Flan-T5 (timeout+retry)   │
                         │    ▼ gate 2: INSUFFICIENT_CONTEXT ──► refuse                  │
                         │  citation verification ── gate 3 (strict mode) ──► refuse    │
                         │    ▼                                                          │
                         │  answer + verified [n] citations                              │
                         │    ├─► audit_log table (who, what, which sources, cost)       │
                         │    └─► /metrics (Prometheus)                                  │
                         │  ingest (one-shot): hash-based incremental PDF sync           │
                         └───────────────────────────────────────────────────────────────┘
```

| Concern | Implementation |
|---|---|
| Retrieval | dense (pgvector HNSW, cosine) + lexical (Postgres full-text, OR-query) → Reciprocal Rank Fusion → cross-encoder rerank |
| Access control | JWT `roles` claim or hashed API key → roles; `chunks.allowed_roles && $roles` inside both searches; denied users get the same refusal as an out-of-corpus question |
| Guardrails | input: prompt-injection block, PII (Aadhaar, PAN, card w/ Luhn, phone, email, IFSC, account no.) redacted before retrieval, LLM, cache and logs; output: every figure must appear in the cited passages, prompt-leak block, PII redaction |
| Grounding | 3 refusal gates; per-sentence citation check (invalid / uncited / unsupported); passages marked as untrusted in the prompt |
| Generation | `LLM_BACKEND=auto`: Claude if `ANTHROPIC_API_KEY` is set, else OpenAI (default `gpt-5.4-mini`), else local Flan-T5. The OpenAI adapter handles reasoning models (`max_completion_tokens`, `reasoning_effort`, unsupported-param retry, empty-output recovery); timeout plus exponential-backoff retries on 429/5xx; 503 on failure (no silent downgrade) |
| Caching | Redis, keyed by question + **roles** + **index version** + model; ingesting a new doc version or changing an ACL invalidates the cache automatically |
| Rate limiting | per user per minute in Redis, `429` + `Retry-After`; fails open if Redis is down (configurable) |
| Ingestion | SHA-256 per PDF: unchanged → skip, changed → replace in one transaction (version + 1), ACL-only change → roles update, `--prune` removes deleted docs |
| Observability | JSON logs with request ID, `X-Request-ID` header, Prometheus histograms/counters (stage latency, tokens, cost, cache, refusals, citation status), `audit_log` table, `/admin/stats` p50/p95 |
| Operations | `/health` (liveness), `/ready` (config, DB, index, Redis, generator), `APP_ENV=prod` fails fast on missing secrets and rejects demo keys |
| Quality gate | CI runs lint, unit tests, Postgres integration tests, a Docker build, and a model-backed eval that fails the build on regression or any ACL leak |

---

## Run it

### Docker (Postgres + Redis + API)

```bash
cp .env.example .env              # set JWT_SECRET, and ANTHROPIC_API_KEY or OPENAI_API_KEY
docker compose up --build         # db, redis, ingest (one-shot), api
open http://localhost:8000        # dashboard;  /docs for OpenAPI
```

Drop new or updated PDFs into `data/raw/` and run `docker compose run --rm ingest`. Only changed files are re-embedded.

### Local, no infrastructure

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m src.rag.cli build                       # FAISS + BM25 files (STORE_BACKEND=local)
uvicorn src.rag.api:app --reload
```

### Using OpenAI or Anthropic

```bash
export OPENAI_API_KEY=sk-...           # or ANTHROPIC_API_KEY=sk-ant-...
export LLM_BACKEND=openai              # optional with one key; required to choose when both are set
export LLM_MODEL=gpt-5.4-mini          # optional; any chat model id, e.g. gpt-4.1-mini, claude-haiku-5-5
python -m scripts.check_llm            # one real call: prints answer, tokens, cost, latency
```

### Calling the API

```bash
# Service account (API key)
curl -s localhost:8000/v1/query -H "X-API-Key: demo-aml-key" -H "Content-Type: application/json" \
     -d '{"question":"What triggers enhanced due diligence?"}'

# User (JWT from your IdP; for dev, mint one)
TOKEN=$(python -m src.rag.cli token priya --role privacy_officer)
curl -s localhost:8000/v1/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
     -d '{"question":"What is the breach notification deadline?"}'
```

Response: `answer`, `refused` and `refusal_reason`, `citations[]` (doc, §section, page, snippet), `citation_report` (`verified`/`partial`/`uncited`, plus offending sentences), `usage` (model, tokens, cost), `latency_ms` per stage, `request_id`.

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/query` | user / service | grounded answer |
| `GET /v1/documents` | user / service | documents the caller is allowed to see (with version) |
| `GET /admin/stats` | `admin` role | p50/p95 per stage, refusals by reason, tokens, cost, citation mix |
| `GET /metrics` | `METRICS_TOKEN` if set | Prometheus scrape |
| `GET /health`, `/ready` | none | liveness / readiness |

### Demo credentials (dev only)

| API key | Role | Sees |
|---|---|---|
| `demo-aml-key` | `aml_analyst` | AML Policy, KYC Standard |
| `demo-privacy-key` | `privacy_officer` | Privacy Policy, KYC Standard |
| `demo-admin-key` | `admin` | everything + `/admin/stats` |

These keys are public and are **rejected when `APP_ENV=prod`**. Create real service keys with `python -m src.rag.cli add-user <id> --role <role>`; they are stored as SHA-256 hashes. Document roles live in `config/acl.json`.

---

## Evaluation and the CI gate

```bash
python -m eval.evaluate --retrieval-only --chunk-sweep && python -m eval.gate   # what CI runs
python -m eval.evaluate                                           # + generation, citations, cost
```

- **Retrieval ablation:** dense vs lexical vs hybrid vs hybrid+rerank, with **Precision@k and Recall@k for k = 1, 3, 5, 10**, plus Hit@1/3/5, MRR, nDCG@5, and Hit@5 per question type. Precision@k is capped at (relevant chunks)/k, so with short single-section answers P@5 tops out around 0.2–0.4; read it alongside recall.
- **Chunking:** chunk length distribution, plus `--chunk-sweep`, which rebuilds the index at several `CHUNK_SIZE`/overlap settings and re-runs retrieval (gold labels are section-level, so they survive re-chunking)
- **Guardrails:** attack block rate on the tuned set *and* on a held-out set never used for tuning, false-positive rate on all legitimate questions, PII redaction recall, numeric-grounding accuracy
- **Refusal:** threshold sweep for gate 1; end-to-end refusal P/R/F1 including near-miss and prompt-injection questions
- **Citations:** precision against gold sections, and the status mix
- **Access control:** leakage rate. CI fails on anything above 0.
- **Latency and cost** over the run

`eval/thresholds.json` holds the minimums CI enforces. They start conservative because no model-backed run had happened when they were set. After the first CI run, raise each one to just under the observed value.

> **Corpus caveat:** the bundled corpus is 3 short synthetic documents (~22 chunks). BM25 alone gets Hit@5 = 1.0 on it, so retrieval metrics can't tell the methods apart until real regulatory PDFs replace it.

## Tests

```bash
pytest -q                                                    # 64 unit tests, no models, no services
TEST_DATABASE_URL=postgresql://... pytest -q -m integration  # 5 Postgres + pgvector tests
```

Coverage includes auth (expired and wrong-audience JWTs, demo keys in prod), 401/403/422/429/503 paths, ACL in SQL and in memory, cache isolation by role/index version/model, Redis-down fail-open, retry and backoff classification, prompt-injection framing, incremental ingest (skip / replace / ACL change / prune), audit log, citation verification, all refusal gates, and the eval gate.

---

## Production notes: what this does and doesn't cover

Covered here: stateless API workers, shared state in Postgres/Redis, schema migrations, incremental ingestion, authn/authz, rate limiting, caching with correct invalidation, timeouts and retries, health/readiness, metrics, structured logs, an audit trail, containerisation, and CI quality gates.

Still needed before real users (deployment-specific):
- **TLS and ingress:** put a reverse proxy or load balancer in front; the app speaks plain HTTP.
- **Identity provider:** switch `JWT_ALGORITHM` to RS256 with your IdP's public key (and JWKS rotation) instead of a shared HS256 secret.
- **Secrets manager:** env vars from Vault/SSM/Secret Manager, not a `.env` file.
- **Database operations:** backups, point-in-time recovery, and retention on `audit_log` that matches your record-keeping policy.
- **PII:** `LOG_QUESTION_TEXT=false` if questions can contain client data; add redaction if needed.
- **Load testing:** set `WEB_CONCURRENCY` and pool sizes from measured p95. Each worker holds its own embedding and reranker models (~300MB).
- **Prompt-injection detection is regex-based.** It blocks 10/10 on the set it was tuned on but only 1/10 on held-out attacks. The real defenses are structural: roles come from auth, not from the prompt; the ACL is in SQL; the retrieval gate refuses off-corpus requests; and citation and numeric checks run on the output. An ML classifier is the next step for the input filter.
- **Citation support:** the check is lexical. An NLI or LLM-judge check catches paraphrase and negation errors it misses.
- **pgvector filtered search:** with a restrictive ACL over a large table, HNSW can return fewer than k rows. On pgvector ≥ 0.8, enable `hnsw.iterative_scan`.

---

## Configuration

All settings are environment variables. See `.env.example` for the full annotated list. The ones that matter most:

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `dev` | `prod` enforces secrets, Postgres and Redis, and rejects demo keys |
| `STORE_BACKEND` | `local` | `local` (FAISS + BM25 files) or `postgres` |
| `LLM_BACKEND` | `auto` | `auto` / `anthropic` / `openai` / `local` |
| `REFUSAL_THRESHOLD` | `0.15` | gate 1; tune with the sweep |
| `STRICT_CITATIONS` | `false` | gate 3; turn on with an API model |
| `CACHE_TTL_S` / `RATE_LIMIT_PER_MIN` | `3600` / `30` | caching and abuse limits |
| `PRICING_FILE` | `config/pricing.json` | USD per 1M tokens. Unknown prices log as `null`; **fill in before quoting costs** |

---

## Repository structure

```
├── .github/workflows/ci.yml   # lint+unit, Postgres integration, eval gate, docker build
├── Dockerfile, docker-compose.yml, .env.example
├── migrations/001_init.sql    # documents, chunks (vector + tsvector + roles), audit_log
├── config/                    # users.json (hashed keys), acl.json, pricing.json
├── data/raw/                  # source PDFs
├── src/rag/
│   ├── api.py                 # FastAPI: auth, rate limit, request-id, errors, routes
│   ├── pipeline.py            # cache → retrieve → gates → generate → verify → audit
│   ├── hybrid_retriever.py    # dense + lexical + RRF + rerank, ablation modes
│   ├── index.py               # SearchIndex protocol, LocalIndex (FAISS+BM25)
│   ├── pg_store.py            # PgIndex: pgvector + full-text + SQL ACL + incremental sync
│   ├── db.py                  # connection pool, migration runner
│   ├── access.py              # Principal, RBAC, hashed API keys, JWT
│   ├── cache.py               # Redis answer cache + rate limiter (with fallbacks)
│   ├── llm.py                 # generator adapter, retries, prompt hardening, cost
│   ├── citations.py           # citation building + verification
│   ├── guardrails.py          # injection / PII / numeric-grounding / prompt-leak checks
│   ├── observability.py       # stage tracer, JSONL / Postgres audit log, stats
│   ├── telemetry.py           # JSON logging, request-id context, Prometheus metrics
│   └── cli.py                 # migrate / ingest / build / ask / stats / token / add-user
├── eval/                      # eval_set.json, metrics.py, evaluate.py, gate.py, thresholds.json
├── web/index.html             # dashboard
└── tests/                     # 64 unit + 5 Postgres integration tests
```

> `Compliance-RAG-Codebase-Explained.pdf` describes v0.1 and is out of date.
