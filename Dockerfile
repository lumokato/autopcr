# Native build stages produce assets and target wheels without executing ARM code.
ARG AUTOPCR_WEB_COMMIT=66b69f8d563185a28b836d77fc426463da1affc8
FROM --platform=$BUILDPLATFORM docker.m.daocloud.io/library/node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee AS frontend-builder
ARG AUTOPCR_WEB_COMMIT
RUN npm install --global pnpm@11.9.0
WORKDIR /web
COPY frontend/upstream/ ./
COPY frontend/overrides/pnpm-workspace.yaml ./pnpm-workspace.yaml
RUN pnpm install --frozen-lockfile
COPY frontend/overrides/src/ ./src/
RUN pnpm run build

FROM --platform=$BUILDPLATFORM docker.m.daocloud.io/library/python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370 AS builder
ARG TARGETARCH
RUN test "$TARGETARCH" = arm64
COPY requirements.txt /requirements.txt
# Bookworm has glibc 2.36. Explicit --platform does not expand older glibc tags,
# so include the compatible range (UnityPy publishes a 2_17-only wheel).
# zhconv 1.4.3 ships only an sdist. Build its pure-Python wheel natively;
# the target install below still accepts only wheels compatible with ARM64.
RUN pip install --no-cache-dir --upgrade pip && \
    pip wheel --no-cache-dir --no-deps --wheel-dir /wheels zhconv==1.4.3 && \
    set -- --platform manylinux2014_aarch64 && \
    for minor in $(seq 17 36); do \
      set -- "$@" --platform "manylinux_2_${minor}_aarch64"; \
    done && \
    pip install --no-cache-dir --no-compile --only-binary=:all: "$@" \
      --implementation cp --python-version 310 --abi cp310 \
      --find-links /wheels --target /deps -r /requirements.txt
RUN test -f /usr/share/zoneinfo/Asia/Shanghai
ARG AUTOPCR_WEB_COMMIT
WORKDIR /app
COPY . .
RUN printf 'source-%s+autopcr-overlay\n' "$AUTOPCR_WEB_COMMIT" \
      > autopcr/http_server/client_version && rm -rf frontend

# No RUN instructions below: Tianjin's unprivileged LXC has no binfmt support.
FROM docker.m.daocloud.io/library/python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370
ARG AUTOPCR_WEB_COMMIT
ARG SOURCE_COMMIT
ENV PYTHONIOENCODING=utf-8 TZ=Asia/Shanghai
LABEL org.opencontainers.image.revision="$SOURCE_COMMIT" \
      org.opencontainers.image.autopcr-web-commit="$AUTOPCR_WEB_COMMIT" \
      org.opencontainers.image.autopcr-web-overlay="execution-mode-20261001"
COPY --from=builder /usr/share/zoneinfo/Asia/Shanghai /etc/localtime
COPY --from=builder /deps/ /usr/local/lib/python3.10/site-packages/
WORKDIR /app
COPY --from=builder /app/ ./
COPY --from=frontend-builder /web/dist ./autopcr/http_server/ClientApp
EXPOSE 13200
CMD ["python3", "_httpserver_test.py"]
