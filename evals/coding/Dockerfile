# Build on an official task image so its repository and test dependencies persist.
ARG TASK_IMAGE
FROM ghcr.io/astral-sh/uv:0.13.1 AS uv
FROM ${TASK_IMAGE}
USER root
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/birdcode-python
COPY birdcode /opt/birdcode-src/birdcode
COPY pyproject.toml uv.lock /opt/birdcode-src/
RUN cd /opt/birdcode-src && uv sync --frozen --no-dev --python 3.12
ENV BASH_ENV=/root/.bashrc
WORKDIR /testbed
