# syntax=docker/dockerfile:1

FROM node:26-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never MODEL_DIR=/app/models
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project
COPY README.md ./
COPY src/ src/
COPY data/ data/
RUN uv sync --locked --no-default-groups
# Download the model and build the index now, so the container starts fast and needs no network.
RUN .venv/bin/python -c "from shl_recommender.catalog import load_catalog; from shl_recommender.search import SearchEngine; SearchEngine(load_catalog())" \
    && chmod -R a+rX models

FROM python:3.14-slim
WORKDIR /app
RUN useradd --no-create-home app
COPY --from=build /app /app
COPY --from=web /web/dist web/dist
ENV PATH=/app/.venv/bin:$PATH MODEL_DIR=/app/models HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PORT=8000
USER app
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn shl_recommender.api:app --host 0.0.0.0 --port $PORT"]
