# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Dependencies first, for layer caching.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    EVIDENCELENS_DATA_DIR=/data \
    HF_HOME=/models

RUN useradd --create-home --uid 10001 evidencelens \
    && mkdir -p /data /models \
    && chown -R evidencelens:evidencelens /data /models

USER evidencelens
VOLUME ["/data", "/models"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

# Binding a non-loopback address requires EVIDENCELENS_API_TOKEN.
CMD ["evidencelens", "serve", "--host", "0.0.0.0", "--port", "8000"]
