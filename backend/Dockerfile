# IMPORTANT: this Dockerfile must be built with the REPOSITORY ROOT as its
# build context, not the backend/ folder — the migration SQL it copies in
# lives at database/migrations/, a sibling of backend/, not inside it.
#
# On Render: set "Dockerfile Path" to backend/Dockerfile and
# "Docker Build Context Directory" to . (the repo root). Locally:
#   docker build -f backend/Dockerfile -t repomind-backend .   (run from the repo root)
#   add --build-arg LOCAL_MODELS=1 for the image with local models

FROM python:3.11-slim

# git is required at runtime to clone public repos for ingestion
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user: the server clones untrusted repositories, so
# it shouldn't hold root inside the container.
RUN useradd --create-home --uid 10001 app
WORKDIR /app
RUN chown app:app /app
USER app
# HF_HOME: where local models are stored, if they're baked in (step 3).
ENV PATH="/home/app/.local/bin:${PATH}" \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface

# LOCAL_MODELS=0 (default): the hosted-light image. Embeddings come from the
# Gemini API and there's no reranker, so no PyTorch: ~120 MB of RAM at
# runtime, which fits a 512 MB free instance.
# LOCAL_MODELS=1: also installs CPU PyTorch + sentence-transformers and bakes
# both local models into the image (for EMBEDDING_PROVIDER=local /
# RERANKER=local). Needs ~1 GB of RAM, measured.
ARG LOCAL_MODELS=0

# 1) Server dependencies.
COPY --chown=app:app backend/requirements.txt backend/requirements-local.txt backend/
RUN pip install --user -r backend/requirements.txt

# 2) Optional local models. CPU PyTorch is installed from PyTorch's own
#    index first: the plain PyPI torch==2.5.1 is the CUDA build, which drags
#    in several GB of NVIDIA packages a CPU host can never use. Models are
#    downloaded at build time so a free instance doesn't re-download them
#    after every spin-down. The names must match app/config.py.
ARG LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG LOCAL_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN if [ "$LOCAL_MODELS" = "1" ]; then \
      pip install --user --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 && \
      pip install --user -r backend/requirements-local.txt && \
      python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${LOCAL_EMBEDDING_MODEL}'); CrossEncoder('${LOCAL_RERANKER_MODEL}')"; \
    fi

# 3) Application code last, so code changes don't invalidate the layers above.
COPY --chown=app:app backend/ backend/
COPY --chown=app:app database/ database/
# The published evaluation report (if any) for the Evaluation tab; local
# timestamped reports are excluded by .dockerignore.
COPY --chown=app:app evaluation/reports/ evaluation/reports/

WORKDIR /app/backend

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
