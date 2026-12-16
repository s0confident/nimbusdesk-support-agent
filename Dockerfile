FROM ghcr.io/astral-sh/uv:0.7.8-python3.11-bookworm-slim
WORKDIR /srv/nimbusdesk
ENV UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra embeddings --no-install-project
COPY nimbusdesk ./nimbusdesk
COPY scripts ./scripts
COPY data ./data
COPY configs ./configs
COPY prompts ./prompts
COPY SOURCE_REVISION ./SOURCE_REVISION
RUN useradd --uid 10001 --create-home nimbus && mkdir -p /cache/huggingface && chown -R nimbus /cache
USER nimbus
CMD ["uv", "run", "--frozen", "--no-sync", "uvicorn", "nimbusdesk.api:factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
