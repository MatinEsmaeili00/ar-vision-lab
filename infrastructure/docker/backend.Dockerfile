# AR Vision Lab - backend image (ARM64 + CUDA 13, tested on DGX Spark / GB10)
#
# No model weights are baked in. They live in host directories that are mounted
# at runtime (see docker-compose.yml), so rebuilding never re-downloads them.

# ---------- frontend build ----------
FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- python runtime ----------
FROM python:3.12-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg libgl1 libglib2.0-0 build-essential curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# cu130 wheels: the GB10 (sm_121) has no kernels in the cu126/cu128 wheels.
# Same choice as github.com/MatinEsmaeili00/sam3-unity.
RUN pip install --no-cache-dir torch==2.14.0 torchvision==0.29.0 \
      --index-url https://download.pytorch.org/whl/cu130
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
# One math thread per object: many small matrices get slower, not faster, with 20 threads (Kass: 277 ms -> 43 ms).
ENV PYTHONPATH=/app/backend PYTHONUNBUFFERED=1 MPLBACKEND=Agg HF_HOME=/models/huggingface OPENBLAS_NUM_THREADS=1

FROM base AS runtime
COPY backend/ ./backend/
COPY research/ ./research/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY --from=web /web/dist ./frontend/dist
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}
EXPOSE 8090
CMD ["python", "-m", "arvl"]
