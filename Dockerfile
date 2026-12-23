FROM ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv
FROM python:3.15.2-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS base
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never PATH="/app/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --locked --no-editable
ARG GIT_SHA
ARG GIT_DIRTY
ENV GIT_SHA=$GIT_SHA GIT_DIRTY=$GIT_DIRTY
RUN mkdir /runs && chown 1000:1000 /runs
FROM base AS test
RUN uv sync --locked --no-editable --extra api
USER 1000:1000
CMD ["python", "-m", "unittest", "discover", "-s", "src/games_rl/tests"]
FROM base AS api
RUN uv sync --locked --no-editable --extra api
USER 1000:1000
CMD ["uvicorn", "games_rl.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
FROM base AS experiment
USER 1000:1000
ENTRYPOINT ["games-rl"]
CMD ["--help"]
