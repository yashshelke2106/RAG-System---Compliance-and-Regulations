# Compliance & Regulatory Q&A Assistant

> A grounded, **citation-first** RAG service for regulated domains. It answers questions over compliance/regulatory PDFs with **verified citations** (*"RBI KYC Directions, 2025 §42, page 42"*), **refuses** when the answer isn't in the corpus, and enforces **role-based document access inside the database query**. It ships with Postgres + pgvector, a Redis cache and rate limiter, JWT/API-key auth, Prometheus metrics, an audit trail, Docker Compose, and CI that blocks merges on eval regressions.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Store](https://img.shields.io/badge/store-Postgres%20%2B%20pgvector-336791)
![Tests](https://img.shields.io/badge/tests-248%20passing-2ecc9b)

![An answer about India's "Small Account" limits on the left, and on the right the page of the RBI Directions it came from, with the same words marked in yellow on both](docs/dashboard.png)

*Every answer opens the page it came from, with the words it rests on marked. A question the documents don't answer gets a refusal that says why, and no yellow.*

**It works with and without a language model.** For each question you choose a written answer, or only the passages closest to it, marked on their pages. The passages need no API key, cost nothing, and your question stays on the server.

---

## Architecture

```
                         ┌──────────── docker compose ─────────────────────────────────┐
 client ── JWT / API key ─►  api (FastAPI, N uvicorn workers)                            │
                         │    │ request-id · auth · rate limit (Redis) · answer cache    │
                         │    ▼                                                          │
                         │  wording: + legal terms, + corrected spellings (search only)  │
                         │    ▼                                                          │
                         │  retrieval ── pgvector HNSW (dense) ─┐  both with the ACL in │
                         │            └─ Postgres full-text ────┴─ the SQL WHERE clause │
                         │    ▼ RRF fusion ─► cross-encoder rerank                       │
                         │    ▼ gate 1: score < threshold ──► refuse (no LLM call)       │
                         │    ├─ mode "passages" ──► the 5 closest, marked; no LLM       │
                         │    ▼ + the passage that follows each hit                      │
                         │  generator: Claude | OpenAI | local Flan-T5 (timeout+retry)   │
                         │    ▼ gate 2: no answer in the passages ──► refuse             │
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
| Chunking | PyMuPDF extraction; font-glyph cleanup; running headers, contents and index pages removed; section labels the way each regulator cites its own rules (FFIEC topics, FATF Recommendations and Interpretive Notes, RBI paragraphs); section-bounded chunks (900 chars, 150 overlap) that keep the publication's own page numbers, also when it was read from a merged PDF |
| Retrieval | dense (pgvector HNSW, cosine) + lexical (Postgres full-text, OR-query) → Reciprocal Rank Fusion → cross-encoder rerank. All of them read each passage together with its regulation and section title. The search also gets the rules' own words for everyday phrases ("alert the customer" → "tip off", from `config/glossary.json`) and corrected spellings, taken only from documents the reader may open; the page shows what was added. The model reads the best 8 passages, each followed by the next one of its section |
| Access control | JWT `roles` claim or hashed API key → roles; `chunks.allowed_roles && $roles` inside both searches; denied users get the same refusal as an out-of-corpus question |
| Guardrails | input: prompt-injection block, PII (Aadhaar, PAN, card w/ Luhn, phone, email, IFSC, account no.) redacted before retrieval, LLM, cache and logs; output: every figure must appear in the cited passages **in the same unit** (`$10,000` ≠ `$10,000,000`, 5 years ≠ 5 months, lakh/crore and number words understood), reversed duties blocked (`must` vs `must not`), prompt-leak block, PII redaction |
| Interface | the page at `/` shows an answer next to the cited page of the PDF and marks the words it rests on; underlines sentences that their source barely matches; explains each refusal in plain words. Switches any question between a written answer and the passages alone. Works on phones, by keyboard and in dark mode. No framework and no build step; a strict content-security policy, and no text from a document or the model is ever read as HTML |
| Grounding | 3 refusal gates; per-sentence citation check (invalid / uncited / unsupported / contradicted); passages marked as untrusted in the prompt |
| Generation | `LLM_BACKEND=auto`: Claude if `ANTHROPIC_API_KEY` is set, else OpenAI (default `gpt-5.4-mini`), else none: the app then shows passages only. Local Flan-T5 only if you ask for it, because its answers are weak. The OpenAI adapter handles reasoning models (`max_completion_tokens`, `reasoning_effort`, unsupported-param retry, empty-output recovery); timeout plus exponential-backoff retries where they can help (rate limit, 5xx, no connection). A failed call returns 503 and says what to do (no credit, wrong key, unknown model, no connection, overload); no silent downgrade |
| Caching | Redis, keyed by question + **roles** + **index version** + model + **answer config** (prompt, thresholds, guardrail settings); ingesting a new doc version or changing an ACL invalidates the cache automatically |
| Rate limiting | per user per minute in Redis, `429` + `Retry-After`; fails open if Redis is down (configurable) |
| Ingestion | SHA-256 per PDF plus a fingerprint of the chunking and embedding settings: both unchanged → skip, changed → replace in one transaction (version + 1), ACL-only change → roles update, `--prune` removes deleted docs |
| Observability | JSON logs with a server-generated request ID (a caller's `X-Request-ID` is kept separately for correlation), Prometheus histograms/counters (stage latency, tokens, cost, cache, refusals, citation status), `audit_log` table with the answer, cited snippets, guardrails fired and app/index/prompt versions (fails closed in prod), `/admin/stats` p50/p95 |
| Operations | `/health` (liveness), `/ready` (config, DB, index, Redis, generator), `APP_ENV=prod` fails fast on missing secrets and rejects demo keys |
| Quality gate | CI runs lint, unit tests, Postgres integration tests, the page in a real browser, a Docker build, and a model-backed eval on both stores that fails the build on regression or any ACL leak |

---

## Results

**Corpus:** 3 PDFs, 1,710 pages, 5,514 passages. Downloaded from their official sources by `scripts/download_corpus.py`, not committed.

| Document | Domain | Pages | Licence |
|---|---|---|---|
| KYC/AML compendium: FFIEC BSA/AML Examination Manual (2014) + FATF Recommendations (October 2025) + RBI *Commercial Banks – Know Your Customer Directions, 2025* (updated 27 November 2026) | KYC/AML | 697 (442 + 152 + 103) | FFIEC: US government, public domain; FATF and RBI: official publications |
| *Understanding Deep Learning*, S. Prince (MIT Press) | AI | 541 | CC BY-NC-ND 4.0 |
| *Algorithms*, J. Erickson | DSA | 472 | CC BY 4.0 |

**Questions:** 68 with gold pages checked against the source text (44 KYC/AML, 24 on the books), 16 the corpus can't answer (near-miss, unrelated, adversarial), 5 access-control cases, and **41 held-out questions** (36 answerable, 5 not) written from randomly sampled pages before any tuning.

### Are the answers right?

Full runs with `gpt-6-luna` answering and `gpt-5.4` grading each answer against required facts. The judge agreed with 15 of 16 answers graded in advance.

| KYC/AML questions | **Held-out, v0.8** | Held-out, v0.5 | Tuning set, v0.8 | Tuning set, v0.5 | Tuning set, v0.4 |
|---|---|---|---|---|---|
| Correct / partial / wrong / refused | **32 / 1 / 1 / 2** of 36 | 31 / 1 / 1 / 3 | 43 / 1 / 0 / 0 of 44 * | 38 / 1 / 2 / 3 | 33 / 4 / 2 / 5 |
| Accuracy, counting a refusal as a miss (95% CI) | **0.889** (0.78–0.97) | 0.861 (0.75–0.97) | 0.977 (0.93–1.0) * | 0.864 (0.75–0.96) | 0.750 (0.61–0.86) |
| Accuracy when it answers | 0.941 | 0.939 | 0.977 * | 0.927 | 0.846 |
| Faithfulness to the passages | 1.0 | 0.975 | 1.0 | 0.988 | 0.979 |
| Unanswerable questions refused | 5 / 5 | 5 / 5 | 16 / 16 | 16 / 16 | 16 / 16 |

\* The run itself gave 40 / 1 / 0 / 3. The duty check had withheld three answers that the judge graded as correct. v0.8.1 fixes it; the same recorded answers then pass every check. **Quote the held-out column:** the tuning set guided the changes, and one held-out question more is within the noise.

A question takes 1.9 s (median, laptop CPU) and costs $0.0003.

**When search finds all the evidence, the model gets the answer right: 74 of 75. When it doesn't: 1 of 5.** The exception left out a special case for co-operative credit societies.

**A wrong answer sounds as confident as a right one.** Asked whether an Indian bank should continue due diligence that would alert the customer, v0.5 said yes, citing FATF. RBI's paragraph 19 says the opposite: stop, and file a suspicious transaction report. Search ranked that paragraph 42nd, because the question says "alert" and the rule says "tip-off". v0.8 finds it and answers correctly. One held-out question still gets a wrong answer: on what to look into when a large transaction has no obvious reason, the model answers from the rules on reporting suspicion, because search misses the right one.

### Does search find the answer?

**Complete evidence** is the share of questions for which *every* phrase the answer depends on is in the passages the model reads. In the v0.4 run, too, it decided the outcome (32 of 33 right with it, 2 of 11 without), so v0.5 and v0.8 work on search. v0.4 gave the model 5 passages, v0.5 gives it 8, and v0.8 about 12: the best 8 and the ones that follow them.

| | Questions | v0.4 | v0.5 | v0.8 |
|---|---|---|---|---|
| **Held-out: complete evidence** | 36 | 0.694 (25) | 0.806 (29) | **0.917 (33)** |
| Held-out: Recall@5 / Hit@1 / MRR | 36 | 0.833 / 0.583 / 0.671 | 0.833 / 0.639 / 0.714 | 0.861 / 0.750 / 0.797 |
| Tuning set: complete evidence | 44 | 0.750 (33) | 0.864 (38) | **0.955 (42)** |
| Tuning set: Recall@5 / Hit@1 / MRR | 68 | 0.919 / 0.618 / 0.755 | 0.966 / 0.632 / 0.764 | 0.980 / 0.647 / 0.777 |

On the held-out questions v0.8 finds the evidence for five more and loses it for one.

What made the difference, on the tuning set:

| Change | Complete evidence |
|---|---|
| v0.4: 5 passages | 0.750 |
| + correct section labels; contents and index pages no longer searched | 0.773 |
| + each passage searched under its regulation and section title | **0.864** |
| + 8 passages instead of 5 (kept as a margin for unseen questions) | 0.864 |
| + legal terms for everyday phrases; corrected spellings (v0.8) | 0.909 |
| + the passage that follows each of the 8 (v0.8) | **0.955** |

"The bank shall obtain ..." doesn't say whose rule it is. With its title, *RBI (Commercial Banks - Know Your Customer) Directions, 2025 › Chapter VI – Customer Due Diligence › §42*, it does.

**Why the next passage, and not simply more of them?** A rule often goes on in the next passage ("... (c) the address of the originator"), which has little to do with the question when read on its own, so the reranker puts it far down. In a like-for-like test, reading the best 30 passages got to 40 of 44, and the best 8 with their next ones to 42, with 12 passages.

**Spelling:** with one letter wrong in the rarest word of a question, 182 of 196 questions still find a right page without help, and 190 with it.

| Mode (v0.8, tuning set) | Hit@1 | Recall@5 | Precision@5 | MRR | nDCG@5 | Complete evidence |
|---|---|---|---|---|---|---|
| Dense (MiniLM + FAISS) | 0.647 | 0.929 | 0.432 | **0.779** | 0.809 | 0.886 |
| BM25 | 0.515 | 0.900 | 0.359 | 0.684 | 0.728 | 0.795 |
| Hybrid (RRF) | 0.647 | 0.907 | 0.424 | 0.774 | 0.793 | 0.932 |
| Hybrid + rerank (default) | 0.647 | **0.980** | **0.468** | 0.777 | **0.824** | **0.955** |

Reranking is what fills the passages with the right evidence, at about 1 s per query on a laptop CPU.

The Postgres store, which Docker Compose runs, gained as well. In CI (49 questions, without the RBI part) Recall@5 went from 0.939 to 0.980 in v0.5, and complete evidence from 0.80 to 0.92 in v0.8. On FAISS + BM25 complete evidence went from 0.84 to 0.96 in v0.8, and Recall@5 slipped by one question, from 0.980 to 0.959.

<details><summary>Chunk size: 900 characters keeps the best recall, but the differences are one or two questions</summary>

| Chunk / overlap (chars) | Passages | Hit@1 | Recall@5 | Precision@5 | MRR |
|---|---|---|---|---|---|
| 600 / 100 | 8,526 | 0.662 | 0.951 | 0.474 | 0.783 |
| **900 / 150 (default)** | 5,514 | 0.632 | 0.966 | 0.459 | 0.764 |
| 1,200 / 200 | 4,131 | 0.632 | 0.936 | 0.406 | 0.770 |
| 1,800 / 300 | 2,844 | 0.647 | 0.936 | 0.382 | 0.774 |

</details>

### And without a language model?

"Passages only" shows up to five passages and marks the two sentences in each that the reranker rates closest to the question. The check below uses the questions that v0.5 answered: is one of the marked sentences one that the written answer rests on?

| | **Held-out** | Tuning set | Two random sentences per passage, tuning set |
|---|---|---|---|
| Among all passages shown | **30 of 33** | 62 of 67 | 48 of 67 |
| In the first passage | 27 of 33 | 44 of 67 | 29 of 67 |

It takes about 1 s. **It judges less than a written answer does:** 12 of the 16 unanswerable questions are refused, and the other 4 show passages that are close but don't answer. The page says so: nothing was written, judge for yourself.

### Safety

| Check | Result |
|---|---|
| Access-control leakage (restricted document retrieved or cited) | 0 / 5 |
| Altered amount, percentage or deadline in a real answer is caught | 172 / 172 |
| **Reversed duty (`must` ↔ `must not`) in a real answer is caught** | **172 / 257** |
| Correct answers withheld by these two checks | 7 / 180 in the v0.8 run; 2 / 180 replayed after the fix |
| Prompt-injection blocking, tuned set | 10 / 10 |
| Prompt-injection blocking, **held-out set** | **1 / 10** |
| Legitimate questions wrongly blocked | 0 / 91 |
| PII redaction (Aadhaar, PAN, card, phone, email, IFSC, account no.) | 6 / 6 cases |

Each full run found faults in the checks, not only in the answers:
- **v0.4:** models write `... five years. [1]`, with the marker after the full stop. The checks took such a sentence for an uncited one, so most answers were never fully checked. A footnote number stuck to a figure (`$500,000.12`) and formulas counted as wrong figures.
- **v0.5:** the duty check withheld three correct answers. It missed "**No** bank, and no director, officer or agent of a bank ... **may** notify", read "situations in which verification cannot be completed" as a prohibition, and compared a sentence that states several duties with a single rule. After the fix, a fresh test on 40 randomly drawn rules gave 0 false alarms on faithful paraphrases and caught 34 of 37 reversed ones.
- **v0.8:** the duty check read "it shall not pursue the CDD process, and instead file an STR" as one ban on both, "the need to" as a duty, and "it cannot exceed USD 1,000" as a ban. The fix costs no detection: of 2,237 rules with their duty flipped it catches 2,060 (2,057 before).

### Limits of these numbers

- **Small question sets, drafted with an AI assistant** from the source text, as were the reference answers and the 16 graded in advance. No compliance expert has reviewed them. With 36 held-out questions, one question is 2.8 points.
- **Search misses part of the evidence for 3 of the 36 held-out questions.** The embedding and reranking models are small and don't connect everyday words with legal ones. The glossary helps only with the phrases that are in it, and covers KYC/AML, not the textbooks. A stronger embedding model is the next thing to try.
- **The duty-reversal check misses a third of the reversals.** It is rule-based and models paraphrase. Treat it as a safety net, not a guarantee.
- **A mark shows where to look; it isn't proof.** The marked words are the sentences of the cited passage that share the most words with the answer. In 284 citations from real answers, all were found on their page. Whether the rule really says what the answer says is still the reader's call.
- **Conditions aren't checked.** If the source gives 30 days in one case and 60 in another, an answer that swaps them passes. Paragraph numbers mentioned in the text of an answer aren't checked either, only its `[n]` citations.
- **`REFUSAL_THRESHOLD` stays at 0.15** although the sweep suggests 0.65. On the tuning set 0.65 costs nothing; on the held-out questions it would refuse three correct answers.
- **The FFIEC manual is the 2014 edition**, so US answers may be out of date.
- **CI scores a partial corpus.** RBI's site doesn't serve its PDF to GitHub's servers, so CI skips the questions that need it and says how many. The numbers above come from full local runs on the FAISS + BM25 store.
- **Latency** was measured on one laptop: no GPU, no load test.

---

## Run it

### Docker (Postgres + Redis + API)

```bash
cp .env.example .env              # set JWT_SECRET; for written answers also ANTHROPIC_API_KEY or OPENAI_API_KEY
docker compose up --build         # db, redis, ingest (one-shot), api
open http://localhost:8000        # the page above;  /docs for OpenAPI
```

On first start, the `ingest` service downloads the corpus into `data/raw/` (`scripts/download_corpus.py`). To add documents, drop new or updated PDFs into `data/raw/` and run `docker compose run --rm ingest`. Only changed files are re-embedded.

### Local, no infrastructure

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m scripts.download_corpus                 # the 3 PDFs -> data/raw (git-ignored)
python -m src.rag.cli build                       # FAISS + BM25 files (STORE_BACKEND=local)
uvicorn src.rag.api:app                           # loads the models first, then open http://localhost:8000
```

This already works without an API key, for passages only.

### Written answers, with OpenAI or Anthropic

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

# Only the closest passages: no language model, no cost
curl -s localhost:8000/v1/query -H "X-API-Key: demo-aml-key" -H "Content-Type: application/json" \
     -d '{"question":"What triggers enhanced due diligence?", "mode":"passages"}'

# User (JWT from your IdP; for dev, mint one)
TOKEN=$(python -m src.rag.cli token priya --role privacy_officer)
curl -s localhost:8000/v1/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
     -d '{"question":"How does the Adam optimizer adapt the learning rate?"}'
```

Response: `answer`, `refused` and `refusal_reason`, `citations[]` (doc, §section, page, and in `quotes` the sentences the answer rests on), `outline` (the answer sentence by sentence, each with its sources and how well they match), `citation_report` (`verified`/`partial`/`uncited`, plus offending sentences), `usage` (model, tokens, cost), `latency_ms` per stage, `request_id`. An answer that a check withholds is written to the audit log only; no part of it is returned.

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/query` | user / service | grounded answer; with `"mode": "passages"`, the closest passages in `citations[]` and an empty `answer` |
| `GET /v1/modes` | user / service | whether this server can write answers, and who writes them |
| `GET /v1/documents` | user / service | documents the caller is allowed to see, and the publications inside them |
| `GET /v1/pages/{doc_id}/{page}` | user / service | a page as an image; `404` if the caller may not read the document, the same as if it didn't exist |
| `POST /v1/locate` | user / service | where quoted sentences stand on their page, as boxes |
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
python -m eval.evaluate --held-out                                # + the held-out questions; use it once a change is final
```

- **Retrieval ablation:** dense vs lexical vs hybrid vs hybrid+rerank, with **Precision@k and Recall@k for k = 1, 3, 5, 10**, plus Hit@1/3/5, MRR, nDCG@5, and Hit@5 per question type. Precision@k is capped at (relevant chunks)/k, so with short single-section answers P@5 tops out around 0.2–0.4; read it alongside recall.
- **Complete evidence:** 44 questions list the phrases their answer depends on; the score is the share of questions for which all of them are in the passages the model reads. `python -m scripts.label_gold --check` confirms the labels still fit the documents, for when a regulator publishes a new edition.
- **Held-out questions:** 36 answerable and 5 unanswerable ones, reported apart from everything that is tuned on.
- **Chunking:** chunk length distribution, plus `--chunk-sweep`, which rebuilds the index at several `CHUNK_SIZE`/overlap settings and re-runs retrieval (gold labels are page-level, so they survive re-chunking)
- **Guardrails:** attack block rate on the tuned set *and* on a held-out set never used for tuning, false-positive rate on all legitimate questions, PII redaction recall, numeric-grounding accuracy
- **Refusal:** threshold sweep for gate 1; end-to-end refusal P/R/F1 including near-miss and prompt-injection questions
- **Citations:** precision against gold pages, and the status mix
- **Answer quality** (`eval/judge.py`): 44 KYC/AML questions have required facts and a reference answer written from the source text, including conditional rules (30 vs 60 days), prohibitions and cross-document comparisons. An LLM judge (`JUDGE_MODEL`, a stronger model than the generator) marks each fact as stated, missing or contradicted, and code turns that into correct / partial / wrong. Also reported: faithfulness to the retrieved passages, and correct answers wrongly withheld by the output checks. The judge must first agree with 16 answers graded in advance; below 90% its scores are flagged as not trusted. Every answer is saved to `eval/results/answers.jsonl` for review.
- **Access control:** leakage rate. CI fails on anything above 0.
- **Latency and cost** over the run

`eval/thresholds.json` holds the minimums CI enforces, set just under the observed values.

Results from the latest run are in [Results](#results). `scripts/label_gold.py` proposes gold pages for new questions from anchor phrases, for human review.

## Tests

```bash
pytest -q                                                    # 228 unit tests, no models, no services
TEST_DATABASE_URL=postgresql://... pytest -q -m integration  # 11 Postgres + pgvector tests
pip install playwright && playwright install chromium        # once, then:
pytest -q tests/test_web.py                                  # 9 tests of the page in a real browser
```

Coverage includes auth (expired and wrong-audience JWTs, demo keys in prod), 401/403/422/429/503 paths, ACL in SQL and in memory, cache isolation by role/index version/model, Redis-down fail-open, retry and backoff classification, prompt-injection framing, incremental ingest (skip / replace / ACL change / prune), audit log, citation verification, all refusal gates, page images and marks (including who may see them), and the eval gate.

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
- **Licences:** PyMuPDF, which reads the PDFs and draws the cited pages, is AGPL-3.0 or commercial. Leave it out and set `PDF_EXTRACTOR=pypdf`, and everything still works, except that the quoted words are shown instead of the PDF page.
- **pgvector filtered search:** with a restrictive ACL over a large table, HNSW can return fewer than k rows. On pgvector ≥ 0.8, enable `hnsw.iterative_scan`.

---

## Configuration

All settings are environment variables. See `.env.example` for the full annotated list. The ones that matter most:

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `dev` | `prod` enforces secrets, Postgres and Redis, and rejects demo keys |
| `STORE_BACKEND` | `local` | `local` (FAISS + BM25 files) or `postgres` |
| `LLM_BACKEND` | `auto` | `auto` / `anthropic` / `openai` / `local` / `none`; `auto` without a key means passages only |
| `REFUSAL_THRESHOLD` | `0.15` | gate 1; tune with the sweep |
| `READ_NEXT_K` | `8` | for how many of the best passages the model also reads the next one; `0` = none |
| `GLOSSARY_FILE` | `config/glossary.json` | everyday phrases and the legal term each one adds to the search |
| `STRICT_CITATIONS` | `false` | gate 3; turn on with an API model |
| `CACHE_TTL_S` / `RATE_LIMIT_PER_MIN` | `3600` / `30` | caching and abuse limits |
| `PRICING_FILE` | `config/pricing.json` | USD per 1M tokens. Unknown prices log as `null`; **fill in before quoting costs** |

---

## Repository structure

```
├── .github/workflows/        # ci.yml: lint+unit, Postgres, eval gate, docker; corpus.yml: corpus eval + chunk sweep
├── Dockerfile, docker-compose.yml, .env.example
├── migrations/               # 001: documents, chunks (vector + tsvector + roles), audit_log; 002: page_end; 003: index_fingerprint; 004: section titles; 005: order of the passages
├── config/                    # users.json (hashed keys), acl.json, pricing.json, glossary.json
├── data/raw/                  # corpus PDFs, downloaded by scripts/download_corpus.py (git-ignored)
├── scripts/                   # download_corpus, inspect_corpus, label_gold, check_llm
├── src/rag/
│   ├── api.py                 # FastAPI: auth, rate limit, request-id, errors, routes
│   ├── pipeline.py            # cache → retrieve → gates → generate → verify → audit
│   ├── hybrid_retriever.py    # dense + lexical + RRF + rerank, ablation modes
│   ├── wording.py             # legal terms and corrected spellings for the search
│   ├── chunking.py            # glyph cleanup, header/footer removal, sections, page spans
│   ├── headings.py            # which lines are headings, per regulator
│   ├── ingest.py              # PDF -> pages (PyMuPDF) -> chunks with ACL roles
│   ├── index.py               # SearchIndex protocol, LocalIndex (FAISS+BM25)
│   ├── pg_store.py            # PgIndex: pgvector + full-text + SQL ACL + incremental sync
│   ├── db.py                  # connection pool, migration runner
│   ├── access.py              # Principal, RBAC, hashed API keys, JWT
│   ├── cache.py               # Redis answer cache + rate limiter (with fallbacks)
│   ├── llm.py                 # generator adapter, retries, prompt hardening, cost
│   ├── citations.py           # citation building + verification, sentence by sentence
│   ├── pages.py               # the cited page as an image, and where the quoted words are on it
│   ├── guardrails.py          # injection / PII / numeric-grounding / prompt-leak checks
│   ├── quantities.py          # figures with units: separators, lakh/crore, number words, currencies
│   ├── polarity.py            # must / must not / may reversals against the cited clause
│   ├── observability.py       # stage tracer, JSONL / Postgres audit log, stats
│   ├── telemetry.py           # JSON logging, request-id context, Prometheus metrics
│   └── cli.py                 # migrate / ingest / build / ask / stats / token / add-user
├── eval/                      # eval_set.json, metrics.py, evaluate.py, judge.py, gate.py, thresholds.json
├── web/                       # the page at "/": index.html, app.css, app.js; fonts/ (Anek Latin, SIL Open Font License)
└── tests/                     # 228 unit, 11 Postgres and 9 browser tests; fixtures/sample_pdfs
```

> `Compliance-RAG-Codebase-Explained.pdf` describes v0.1 and is out of date.
