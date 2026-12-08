# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models TRANSFORMERS_OFFLINE=0
WORKDIR /app

FROM base AS deps
COPY requirements.txt .
# CPU-only torch keeps the image ~1.5GB smaller than the default CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

FROM deps AS models
# Bake models into the image so containers start without network access.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
ARG PRELOAD_GENERATOR=false
ARG GENERATOR_MODEL=google/flan-t5-base
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}')" \
 && if [ "$PRELOAD_GENERATOR" = "true" ]; then python -c "from transformers import AutoTokenizer, \
AutoModelForSeq2SeqLM as M; AutoTokenizer.from_pretrained('${GENERATOR_MODEL}'); M.from_pretrained('${GENERATOR_MODEL}')"; fi

FROM models AS runtime
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app src ./src
COPY --chown=app:app config ./config
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app web ./web
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app eval ./eval
# The corpus is not in git: the ingest service runs scripts/download_corpus.py into data/raw.
RUN mkdir -p storage data/raw && chown -R app:app storage data /models
USER app
ENV TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).status==200 else 1)"
CMD ["sh", "-c", "uvicorn src.rag.api:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY:-2} --proxy-headers --no-access-log"]
