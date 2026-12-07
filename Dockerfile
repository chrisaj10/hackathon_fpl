# syntax=docker/dockerfile:1
# Container image for the fpl-bot CLI, built with uv.
# Base image ships uv + Python 3.11 so no separate install step is needed.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

# Don't buffer stdout/stderr so logs stream live in Azure.
ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Install dependencies first (better layer caching) using only the lockfiles.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Build the project environment from the frozen lockfile (no dev tools).
# NOTE: pyproject.toml pins a Microsoft package feed as the default index.
# If this step fails to download packages from a cloud builder, that private
# feed is unreachable there -> switch the [[tool.uv.index]] url in
# pyproject.toml to public PyPI (https://pypi.org/simple/) and rebuild.
RUN uv sync --frozen --no-dev

# data/ and artifacts/ are provided at runtime by the mounted Azure Files share,
# so they are intentionally NOT copied into the image.
COPY entrypoint.sh ./entrypoint.sh
# Strip any Windows CRLF line endings so bash runs the script on Linux.
RUN sed -i 's/\r$//' ./entrypoint.sh && chmod +x ./entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
