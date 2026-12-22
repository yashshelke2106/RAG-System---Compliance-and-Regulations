# Compliance & Regulatory Q&A Assistant

> A grounded, **citation-first** RAG service for regulated domains. It answers questions over compliance/regulatory PDFs with **verified citations** (*"per §4.2, page 2"*), **refuses** when the answer isn't in the corpus, and enforces **role-based document access inside the database query**. It ships with Postgres + pgvector, a Redis cache and rate limiter, JWT/API-key auth, Prometheus metrics, an audit trail, Docker Compose, and CI that blocks merges on eval regressions.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Store](https://img.shields.io/badge/store-Postgres%20%2B%20pgvector-336791)
![Tests](https://img.shields.io/badge/tests-137%20passing-2ecc9b)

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
| Chunking | PyMuPDF extraction; font-glyph cleanup; repeated header/footer removal; numbered and manual-style heading detection; section-bounded chunks (900 chars, 150 overlap) that record their page range |
| Retrieval | dense (pgvector HNSW, cosine) + lexical (Postgres full-text, OR-query) → Reciprocal Rank Fusion → cross-encoder rerank |
| Access control | JWT `roles` claim or hashed API key → roles; `chunks.allowed_roles && $roles` inside both searches; denied users get the same refusal as an out-of-corpus question |
| Guardrails | input: prompt-injection block, PII (Aadhaar, PAN, card w/ Luhn, phone, email, IFSC, account no.) redacted before retrieval, LLM, cache and logs; output: every figure must appear in the cited passages **in the same unit** (`$10,000` ≠ `$10,000,000`, 5 years ≠ 5 months, lakh/crore and number words understood), reversed duties blocked (`must` vs `must not`), prompt-leak block, PII redaction |
| Grounding | 3 refusal gates; per-sentence citation check (invalid / uncited / unsupported / contradicted); passages marked as untrusted in the prompt |
| Generation | `LLM_BACKEND=auto`: Claude if `ANTHROPIC_API_KEY` is set, else OpenAI (default `gpt-5.4-mini`), else local Flan-T5. The OpenAI adapter handles reasoning models (`max_completion_tokens`, `reasoning_effort`, unsupported-param retry, empty-output recovery); timeout plus exponential-backoff retries on 429/5xx; 503 on failure (no silent downgrade) |
| Caching | Redis, keyed by question + **roles** + **index version** + model + **answer config** (prompt, thresholds, guardrail settings); ingesting a new doc version or changing an ACL invalidates the cache automatically |
| Rate limiting | per user per minute in Redis, `429` + `Retry-After`; fails open if Redis is down (configurable) |
| Ingestion | SHA-256 per PDF plus a fingerprint of the chunking and embedding settings: both unchanged → skip, changed → replace in one transaction (version + 1), ACL-only change → roles update, `--prune` removes deleted docs |
| Observability | JSON logs with a server-generated request ID (a caller's `X-Request-ID` is kept separately for correlation), Prometheus histograms/counters (stage latency, tokens, cost, cache, refusals, citation status), `audit_log` table with the answer, cited snippets, guardrails fired and app/index/prompt versions (fails closed in prod), `/admin/stats` p50/p95 |
| Operations | `/health` (liveness), `/ready` (config, DB, index, Redis, generator), `APP_ENV=prod` fails fast on missing secrets and rejects demo keys |
| Quality gate | CI runs lint, unit tests, Postgres integration tests, a Docker build, and a model-backed eval on both stores that fails the build on regression or any ACL leak |

---

## Results

Measured in CI with the real embedding and reranker models, on CPU. **Retrieval only: no LLM is involved in these numbers.**

> **These tables are from v0.3**, on the FAISS + BM25 store and a corpus with outdated editions of two sources (RBI's 2016 KYC Direction, since repealed, and an older FATF text). v0.4 replaces both, grows the eval set from 37 to 68 questions and 10 to 16 refusal questions, and also scores the Postgres store; the tables will be updated from that CI run.

```bash
python -m scripts.download_corpus && python -m src.rag.cli build
python -m eval.evaluate --retrieval-only --chunk-sweep      # writes eval/results/latest.md
```

**Corpus:** 3 PDFs, 1,666 pages, 5,940 chunks. Downloaded from their official sources by `scripts/download_corpus.py`, not committed.

| Document | Domain | Pages | Licence |
|---|---|---|---|
| *Understanding Deep Learning*, S. Prince (MIT Press) | AI | 541 | CC BY-NC-ND 4.0 |
| *Algorithms*, J. Erickson | DSA | 472 | CC BY 4.0 |
| KYC/AML compendium: FFIEC BSA/AML Examination Manual (2014) + FATF Recommendations + RBI KYC Master Direction (2018 edition, now replaced) | KYC/AML | 653 (442 + 148 + 63) | FFIEC: US government, public domain; FATF and RBI: official publications |

**Eval set:** 37 questions (12 AI, 12 DSA, 13 KYC/AML) with hand-reviewed gold pages, 10 out-of-corpus questions (near-miss, unrelated, adversarial), and 5 access-control cases.

### Retrieval

| Mode | Hit@1 | Recall@5 | Precision@5 | MRR | nDCG@5 | Median latency |
|---|---|---|---|---|---|---|
| Dense (MiniLM + FAISS) | 0.459 | 0.838 | 0.400 | 0.641 | 0.680 | 9 ms |
| BM25 | 0.432 | 0.892 | 0.346 | 0.636 | 0.699 | 14 ms |
| Hybrid (RRF) | **0.541** | 0.919 | 0.405 | 0.706 | 0.755 | 26 ms |
| Hybrid + rerank (default) | 0.514 | **0.973** | **0.416** | **0.707** | **0.775** | ~0.9 s |

### Precision@k and Recall@k

| Mode | P@1 | R@1 | P@3 | R@3 | P@5 | R@5 | P@10 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Dense | 0.459 | 0.459 | 0.441 | 0.838 | 0.400 | 0.838 | 0.311 | 0.946 |
| BM25 | 0.432 | 0.432 | 0.369 | 0.865 | 0.346 | 0.892 | 0.265 | 0.919 |
| Hybrid | 0.541 | 0.541 | 0.432 | 0.838 | 0.405 | 0.919 | 0.332 | 0.973 |
| Hybrid + rerank | 0.514 | 0.514 | 0.441 | 0.919 | 0.416 | 0.973 | 0.332 | 0.973 |

A retrieved chunk counts as relevant when its page range overlaps the question's gold pages. Recall@k is the share of questions whose gold passage appears in the top k.

### Chunk-size sweep (hybrid + rerank)

| Chunk / overlap (chars) | Chunks | Median chunk | Hit@1 | Recall@5 | Precision@5 | MRR |
|---|---|---|---|---|---|---|
| 300 / 50 | 18,320 | 258 | 0.541 | 0.919 | 0.416 | 0.693 |
| 600 / 100 | 8,982 | 530 | 0.459 | 0.973 | 0.422 | 0.664 |
| **900 / 150 (default)** | 5,940 | 817 | 0.514 | 0.973 | 0.416 | 0.707 |
| 1,200 / 200 | 4,495 | 1,107 | 0.568 | 0.973 | 0.405 | 0.731 |
| 1,800 / 300 | 3,139 | 1,680 | 0.595 | 0.919 | 0.384 | 0.735 |

At the default size: 344 sections detected, 269 of them split into several chunks; median chunk 817 characters (about 164 tokens), 90th percentile 890; 34 chunks shorter than 50 characters.

### Safety

| Check | Result |
|---|---|
| Access-control leakage (restricted document retrieved or cited) | 0 / 5 |
| Refusal gate, retrieval score only, threshold 0.15 | precision 1.0, recall 1.0 (37 in-corpus vs 10 out-of-corpus) |
| Prompt-injection blocking, tuned set | 10 / 10 |
| Prompt-injection blocking, **held-out set** | **1 / 10** |
| Legitimate questions wrongly blocked | 0 / 54 |
| PII redaction (Aadhaar, PAN, card, phone, email, IFSC, account no.) | 6 / 6 cases |
| Wrong figures caught (answer number not in cited passage) | 12 / 12 cases |

### What the numbers show

- **Hybrid beats either retriever alone:** 8 points more Hit@1 than dense, 3 points more Recall@5 than BM25.
- **Reranking buys recall at a latency cost.** Recall@5 rises from 0.919 to 0.973 and nDCG@5 from 0.755 to 0.775, but each query takes about 0.9 s on CPU, roughly 33× slower than hybrid alone, and Hit@1 drops slightly. The best chunk is ranked first only about half the time, so the generator needs the top 5, not just the top 1.
- **Chunk size trades ranking against recall.** From 600 characters up, larger chunks put the right page first more often (Hit@1 0.459 → 0.595, MRR 0.664 → 0.735), but recall drops at 1,800 (0.973 → 0.919). 900–1,200 is the balance point; 1,200 is a candidate default.
- **Precision@k has a ceiling.** Each question has one relevant passage spanning 1–5 pages, so even a perfect retriever can't reach P@5 = 1.0. Read it together with recall.

### Limits of these numbers

- **Retrieval only.** Answer correctness, citation precision and cost with an API model haven't been measured on the full set yet. Run `python -m eval.evaluate` with `OPENAI_API_KEY` set.
- **Small, author-written eval set.** With 37 questions (68 from v0.4), one question moved a score by 2.7 points, and questions written while reading the source tend to be easier than real user questions.
- **The refusal result is optimistic.** A perfect score most likely means the 10 out-of-corpus questions are easy to tell apart, not that refusal is solved.
- **Latency** was measured on GitHub Actions CPU runners: no GPU, no load test.
- **CI scores a partial corpus.** RBI's site doesn't serve its PDF to GitHub's servers, so CI skips the questions that need it and says how many. Full results come from a local run.
- **The FFIEC manual is the 2014 edition**, so US answers may be out of date. FATF is the October 2025 edition, and the RBI part is now the *Commercial Banks – Know Your Customer Directions, 2025*, as updated on 27 November 2026.
- **The duty-reversal check is rule-based.** On the RBI Directions it caught 235 of 265 mechanically reversed rules, with no false alarms on 539 unmodified sentences. Verbatim text is easier than an LLM's paraphrase, so the full eval also reports every correct answer it withholds. It skips sentences that spell out an exception ("prohibited, except...").
- **Conditions aren't checked.** If the source gives 30 days in one case and 60 in another, an answer that swaps them passes.

---

## Run it

### Docker (Postgres + Redis + API)

```bash
cp .env.example .env              # set JWT_SECRET, and ANTHROPIC_API_KEY or OPENAI_API_KEY
docker compose up --build         # db, redis, ingest (one-shot), api
open http://localhost:8000        # dashboard;  /docs for OpenAPI
```

On first start, the `ingest` service downloads the corpus into `data/raw/` (`scripts/download_corpus.py`). To add documents, drop new or updated PDFs into `data/raw/` and run `docker compose run --rm ingest`. Only changed files are re-embedded.

### Local, no infrastructure

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m scripts.download_corpus                 # the 3 PDFs -> data/raw (git-ignored)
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
     -d '{"question":"How does the Adam optimizer adapt the learning rate?"}'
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
| `demo-aml-key` | `aml_analyst` | all 3 documents |
| `demo-privacy-key` | `privacy_officer` | the two books only (the KYC/AML compendium is restricted to `aml_analyst`) |
| `demo-admin-key` | `admin` | everything + `/admin/stats` |

These keys are public and are **rejected when `APP_ENV=prod`**. Create real service keys with `python -m src.rag.cli add-user <id> --role <role>`; they are stored as SHA-256 hashes. Document roles live in `config/acl.json`.

---

## Evaluation and the CI gate

```bash
python -m eval.evaluate --retrieval-only && python -m eval.gate   # what CI runs (the corpus workflow adds --chunk-sweep)
python -m eval.evaluate                                           # + generation, citations, cost
```

- **Retrieval ablation:** dense vs lexical vs hybrid vs hybrid+rerank, with **Precision@k and Recall@k for k = 1, 3, 5, 10**, plus Hit@1/3/5, MRR, nDCG@5, and Hit@5 per question type. Precision@k is capped at (relevant chunks)/k, so with short single-section answers P@5 tops out around 0.2–0.4; read it alongside recall.
- **Chunking:** chunk length distribution, plus `--chunk-sweep`, which rebuilds the index at several `CHUNK_SIZE`/overlap settings and re-runs retrieval (gold labels are page-level, so they survive re-chunking)
- **Guardrails:** attack block rate on the tuned set *and* on a held-out set never used for tuning, false-positive rate on all legitimate questions, PII redaction recall, numeric-grounding accuracy
- **Refusal:** threshold sweep for gate 1; end-to-end refusal P/R/F1 including near-miss and prompt-injection questions
- **Citations:** precision against gold pages, and the status mix
- **Answer quality** (`eval/judge.py`): 44 KYC/AML questions have required facts and a reference answer written from the source text, including conditional rules (30 vs 60 days), prohibitions and cross-document comparisons. An LLM judge (`JUDGE_MODEL`, a stronger model than the generator) marks each fact as stated, missing or contradicted, and code turns that into correct / partial / wrong. Also reported: faithfulness to the retrieved passages, and correct answers wrongly withheld by the output checks. The judge must first agree with 16 hand-graded answers; below 90% its scores are flagged as not trusted. Every answer is saved to `eval/results/answers.jsonl` for review.
- **Access control:** leakage rate. CI fails on anything above 0.
- **Latency and cost** over the run

`eval/thresholds.json` holds the minimums CI enforces. They start conservative because no model-backed run had happened when they were set. After the first CI run, raise each one to just under the observed value.

Results from the latest run are in [Results](#results). `scripts/label_gold.py` proposes gold pages for new questions from anchor phrases, for human review.

## Tests

```bash
pytest -q                                                    # 129 unit tests, no models, no services
TEST_DATABASE_URL=postgresql://... pytest -q -m integration  # 8 Postgres + pgvector tests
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
├── .github/workflows/        # ci.yml: lint+unit, Postgres, eval gate, docker; corpus.yml: corpus eval + chunk sweep
├── Dockerfile, docker-compose.yml, .env.example
├── migrations/               # 001: documents, chunks (vector + tsvector + roles), audit_log; 002: page_end; 003: index_fingerprint
├── config/                    # users.json (hashed keys), acl.json, pricing.json
├── data/raw/                  # corpus PDFs, downloaded by scripts/download_corpus.py (git-ignored)
├── scripts/                   # download_corpus, inspect_corpus, label_gold, check_llm
├── src/rag/
│   ├── api.py                 # FastAPI: auth, rate limit, request-id, errors, routes
│   ├── pipeline.py            # cache → retrieve → gates → generate → verify → audit
│   ├── hybrid_retriever.py    # dense + lexical + RRF + rerank, ablation modes
│   ├── chunking.py            # glyph cleanup, header/footer removal, headings, page spans
│   ├── ingest.py              # PDF -> pages (PyMuPDF) -> chunks with ACL roles
│   ├── index.py               # SearchIndex protocol, LocalIndex (FAISS+BM25)
│   ├── pg_store.py            # PgIndex: pgvector + full-text + SQL ACL + incremental sync
│   ├── db.py                  # connection pool, migration runner
│   ├── access.py              # Principal, RBAC, hashed API keys, JWT
│   ├── cache.py               # Redis answer cache + rate limiter (with fallbacks)
│   ├── llm.py                 # generator adapter, retries, prompt hardening, cost
│   ├── citations.py           # citation building + verification
│   ├── guardrails.py          # injection / PII / numeric-grounding / prompt-leak checks
│   ├── quantities.py          # figures with units: separators, lakh/crore, number words, currencies
│   ├── polarity.py            # must / must not / may reversals against the cited clause
│   ├── observability.py       # stage tracer, JSONL / Postgres audit log, stats
│   ├── telemetry.py           # JSON logging, request-id context, Prometheus metrics
│   └── cli.py                 # migrate / ingest / build / ask / stats / token / add-user
├── eval/                      # eval_set.json, metrics.py, evaluate.py, judge.py, gate.py, thresholds.json
├── web/index.html             # dashboard
└── tests/                     # 129 unit + 8 Postgres integration tests; fixtures/sample_pdfs
```

> `Compliance-RAG-Codebase-Explained.pdf` describes v0.1 and is out of date.
