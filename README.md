# Compliance & Regulatory Q&A Assistant

> A grounded, **citation-first** Retrieval-Augmented Generation (RAG) system for regulated domains. It answers questions over compliance/regulatory PDFs with **verified citations** (*"per §4.2, page 2"*), **refuses** when the answer isn't in the corpus, enforces **role-based document access**, and logs **latency, tokens and cost** for every request.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Retrieval](https://img.shields.io/badge/retrieval-FAISS%20%2B%20BM25%20hybrid-4f7cff)
![Tests](https://img.shields.io/badge/tests-33%20passing-2ecc9b)

Runs **fully local by default, with no API keys**: sentence-transformers embeddings, a FAISS dense index, BM25 lexical search, a cross-encoder reranker and a Flan-T5 generator. Set `LLM_BACKEND=anthropic` or `openai` to swap the generator for an API model; cost tracking then becomes meaningful.

---

## What's in it

| Capability | How |
|---|---|
| Hybrid retrieval | FAISS (dense) + BM25 (lexical), fused with Reciprocal Rank Fusion, reranked by a cross-encoder |
| Refusal | 3 gates: low retrieval score → model says `INSUFFICIENT_CONTEXT` → (optional) no valid citation |
| Citation verification | every sentence is checked for a valid `[n]` marker and lexical support in the cited passage; status `verified` / `partial` / `uncited` |
| Access control | API key → user → roles; document ACL applied **inside retrieval**, before fusion and ranking |
| Observability | per-stage latency (dense, bm25, fusion, rerank, generate, citation check), tokens, cost; JSONL audit log; `/metrics` p50/p95 |
| Evaluation | 30 in-corpus + 10 out-of-corpus (incl. near-miss & adversarial) + 5 ACL cases; retrieval ablation, threshold sweep, refusal P/R/F1, citation precision, leakage rate |

---

## How it works

```
PDFs ─► ingest (+ACL roles per doc) ─► section-aware chunking ─┬─► FAISS dense index
                                                               └─► BM25 lexical index
query + X-API-Key ─► principal (user, roles)
        │
        ▼
 dense search ──┐   (both filtered by ACL: restricted chunks never enter the pool)
 BM25 search  ──┴─► RRF fusion ─► cross-encoder rerank
                                        │
                   top score < threshold ? ──► REFUSE (gate 1, no LLM call)
                                        ▼
                     generator (local Flan-T5 | Claude | OpenAI)
                                        │
                   INSUFFICIENT_CONTEXT ? ──► REFUSE (gate 2)
                                        ▼
                   citation verification ── STRICT_CITATIONS & uncited ? ──► REFUSE (gate 3)
                                        ▼
            answer + verified [n] citations → doc §section, page
                                        │
            every request ─► storage/logs/queries.jsonl (latency, tokens, cost, user, sources)
```

**Why filter before retrieval.** If restricted chunks were removed only after generation, they could still shape the answer and the refusal score. Filtering inside both retrievers means they never reach ranking, the prompt or the citations. A user without access gets the *same* refusal as for an out-of-corpus question, so the system doesn't reveal that the document exists.

**Why verify citations.** A model emitting `[1]` proves nothing. The checker flags markers pointing to passages that weren't supplied, sentences with no citation, and sentences whose cited passage doesn't contain their content words. An answer that cites nothing no longer gets every retrieved source attached as if it were grounded.

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt        # first run downloads ~500MB of models

python -m src.rag.cli build                                     # build FAISS + BM25
python -m src.rag.cli ask "What triggers enhanced due diligence?"
python -m src.rag.cli ask "What is the breach deadline?" --role aml_analyst   # ACL: refused
python -m src.rag.cli stats                                     # p50/p95, refusals, cost

uvicorn src.rag.api:app --reload       # dashboard at http://127.0.0.1:8000/
```

### API

```bash
curl -s localhost:8000/query -H "X-API-Key: demo-aml-key" \
     -H "Content-Type: application/json" \
     -d '{"question":"What triggers enhanced due diligence?"}'
```

```json
{
  "request_id": "3f9c2a1b7d10",
  "answer": "EDD is required where the customer is a Politically Exposed Person ... [1].",
  "refused": false,
  "refusal_reason": null,
  "top_score": 0.94,
  "citations": [{"marker": "[1]", "source": "AML Policy §4.1, page 2", "...": "..."}],
  "citation_report": {"status": "verified", "invalid_markers": [], "uncited_sentences": [], "unsupported": []},
  "usage": {"model": "google/flan-t5-base", "input_tokens": 412, "output_tokens": 38, "cost_usd": 0.0},
  "latency_ms": {"dense": 14.2, "bm25": 0.6, "fusion": 0.1, "rerank": 61.3, "generate": 880.4, "citation_check": 0.3, "total": 957.9}
}
```
*(Illustrative shape; run it to get real numbers.)*

`GET /metrics` (admin key only) returns p50/p95 latency per stage, refusal rate by reason, token totals, cost and citation-status counts from the log.

### Demo users

| API key | Role | Can see |
|---|---|---|
| `demo-aml-key` | `aml_analyst` | AML Policy, KYC Standard |
| `demo-privacy-key` | `privacy_officer` | Privacy Policy, KYC Standard |
| `demo-admin-key` | `admin` | everything + `/metrics` |

Keys are stored as SHA-256 hashes in `config/users.json`; document roles live in `config/acl.json`. These demo keys are public; create real ones with `python -m src.rag.cli add-user <user_id> --role <role>` and delete the demo entries before any real deployment.

---

## Evaluation

```bash
python -m eval.evaluate --retrieval-only   # fast, no generator
python -m eval.evaluate                    # full: also refusal, citations, latency, cost
```

Writes `eval/results/latest.json` and `eval/results/latest.md`:

- **Retrieval ablation:** `dense` vs `bm25` vs `hybrid` (RRF) vs `hybrid_rerank`, with Hit@1/3/5, MRR, Recall@5 (multi-gold for cross-document questions), nDCG@5, Hit@5 per question type (direct, paraphrase, acronym, definition, cross-doc)
- **Gate-1 threshold sweep:** refusal precision/recall/F1 across thresholds, so `REFUSAL_THRESHOLD` comes from data instead of a guess
- **End-to-end:** refusal P/R/F1 over in-corpus vs out-of-corpus questions (including *near-misses*, where the corpus mentions the topic but not the asked detail, and a prompt-injection attempt), answer keyword accuracy, citation precision, citation-status mix
- **Access control:** leakage rate (a restricted doc retrieved or cited for a role that can't see it). The target is 0.
- **Latency & cost:** p50/p95 per stage, tokens and USD over the run

> **Known limitation:** the bundled corpus is 3 short synthetic documents (~22 chunks). At that size, even BM25 alone reaches Hit@5 = 1.0, so the retrieval numbers **can't** separate the methods. The harness is built for a real corpus: drop public regulatory PDFs into `data/raw/`, rebuild, and extend `eval/eval_set.json`.

## Tests

```bash
pytest -q
```

33 tests, run **without downloading models** (fake retriever and generator): chunking, RRF, citation verification (invalid, uncited and unsupported markers), all three refusal gates, ACL filtering and no-existence-leak behaviour, hashed-key auth, API 401/403, latency/cost logging, and the eval metric functions.

---

## Configuration

All settings live in `src/rag/config.py` and can be overridden via `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | dense embeddings |
| `RERANKER_MODEL` | `ms-marco-MiniLM-L-6-v2` | cross-encoder rerank |
| `LLM_BACKEND` | `local` | `local` (Flan-T5), `anthropic`, `openai` |
| `LLM_MODEL` | backend default | generator model id |
| `REFUSAL_THRESHOLD` | `0.15` | gate 1: min rerank score to answer (tune with the sweep) |
| `STRICT_CITATIONS` | `false` | gate 3: refuse answers with no valid citation |
| `CITATION_SUPPORT_THRESHOLD` | `0.5` | min share of a sentence's content words found in its cited passage |
| `PRICING_FILE` | `config/pricing.json` | USD per 1M tokens; unknown price → cost logged as `null` |
| `USERS_FILE` / `ACL_FILE` | `config/users.json` / `config/acl.json` | auth + document access |
| `LOG_DIR` | `storage/logs` | `queries.jsonl` latency/cost/audit log |
| `LOG_QUESTION_TEXT` | `true` | set `false` if questions may contain client data |
| `RERANK_TOP_K` | `5` | passages fed to the generator |

> Flan-T5-base often omits `[n]` markers, so with the local backend expect many `uncited` answers. Keep `STRICT_CITATIONS=false` locally and turn it on with an API model.

---

## Repository structure

```
├── config/
│   ├── users.json            # sha256(api_key) -> user + roles (demo keys)
│   ├── acl.json              # document -> allowed roles
│   └── pricing.json          # USD / 1M tokens per model (verify before use)
├── data/raw/                 # sample compliance PDFs (generated, original content)
├── src/rag/
│   ├── config.py             # env-overridable settings
│   ├── schemas.py            # Chunk / ScoredChunk / Citation / CitationReport / Usage / Answer
│   ├── access.py             # Principal, RBAC, hashed-key user directory, ACL loading
│   ├── chunking.py           # section-aware chunking (§ + page metadata)
│   ├── ingest.py             # PDF -> chunks (+ ACL roles)
│   ├── embeddings.py         # sentence-transformers (local)
│   ├── vector_store.py       # FAISS index + ACL-filtered search
│   ├── bm25_store.py         # BM25 index + ACL-filtered search
│   ├── reranker.py           # cross-encoder reranker
│   ├── hybrid_retriever.py   # dense + BM25 + RRF + rerank, ablation modes
│   ├── llm.py                # generator adapter (local / Anthropic / OpenAI) + token cost
│   ├── citations.py          # citation building + verification
│   ├── observability.py      # stage tracer, JSONL query/audit log, summary stats
│   ├── pipeline.py           # orchestration + 3-gate refusal
│   ├── api.py                # FastAPI: /query (auth), /metrics (admin), dashboard
│   └── cli.py                # build / ask / stats / add-user
├── web/index.html            # single-file dashboard (served at /)
├── eval/
│   ├── eval_set.json         # in-corpus, out-of-corpus, ACL cases
│   ├── metrics.py            # Hit@k, MRR, Recall, nDCG, refusal P/R/F1, sweep
│   └── evaluate.py           # harness -> eval/results/latest.{json,md}
├── scripts/                  # generate_sample_pdfs.py, build_index.py
└── tests/                    # 33 model-free tests
```

---

## Production notes

- **Vector DB:** FAISS flat indexes can't pre-filter, so ACL filtering over-fetches and filters. At scale, use a store with metadata filtering (pgvector `WHERE`, Qdrant payload filters) so the filter runs inside the ANN search.
- **Citation support:** the lexical-overlap check is cheap and deterministic but misses paraphrase and negation. The next step up is an NLI model or an LLM judge per sentence.
- **Auth:** the API-key directory is a demo of the shape (identity → roles → document ACL). In production, roles come from the identity provider (OIDC/SAML groups).
- **Logs:** `queries.jsonl` doubles as the audit trail. Ship it to a log store with retention that matches the firm's record-keeping policy.

> `Compliance-RAG-Codebase-Explained.pdf` describes v0.1 and doesn't yet cover access control, citation verification or observability.
