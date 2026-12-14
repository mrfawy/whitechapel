# The game server and the training image, from one Dockerfile at the repository's
# root (doc/training-manual.md, section 10).
#
#   docker build --target server -t whitechapel-server .
#   docker build --target train -t whitechapel-train .                    # CUDA torch (GPU)
#   docker build --target train --build-arg TORCH=cpu -t whitechapel-train .
#
# Dependencies come from uv.lock, so every image matches this machine's and srv's.

FROM python:3.11-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/
# the virtualenv lives outside /app, so docker-compose can mount the code over /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1 \
    UV_NO_SYNC=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app
# the workspace: its root and its packages (each package's pyproject.toml names its
# dependencies; the packages install editable, so code mounted over /app runs live)
COPY pyproject.toml uv.lock .python-version ./
COPY packages packages


# ---------- the game server (Flask-SocketIO under gunicorn) ----------
FROM base AS server
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-default-groups --package whitechapel-api
COPY . .
EXPOSE 5000
# Flask-SocketIO in threading mode: one worker (the game state lives in it), many threads
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "100", "whitechapel.api.app:createApp()"]


# ---------- training: the warm-up and the league ----------
# Run it like make at the repository's root: docker run whitechapel-train league (its settings: packages/train/config/league.toml)
FROM base AS train
# TORCH=gpu: the CUDA build (the host needs the NVIDIA driver and container toolkit; docker run --gpus all)
# TORCH=cpu: the CPU build, as on this machine and srv
ARG TORCH=gpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends make procps \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --all-packages --no-default-groups --group ${TORCH}
COPY . .
# what training produces, each kept on a volume at its usual place (the league records
# checkpoint paths relative to the root, /app here, so they stay valid when copied back)
VOLUME ["/app/training/checkpoints", "/app/training/logs", "/app/training/leagues", "/app/training/curricula"]
# TensorBoard, reachable from outside the container
ENV TB_HOST=0.0.0.0
EXPOSE 6006
ENTRYPOINT ["make"]
CMD ["help"]
