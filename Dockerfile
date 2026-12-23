# ARA API server. Build: docker build -t ara:local .
# Run against a model server on the host: docker run -p 8000:8000 ara:local serve -c configs/default.yaml
# (edit base_url to http://host.docker.internal:11434/v1 for Ollama on the host)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY ara ./ara
RUN pip install .

COPY configs ./configs
COPY data ./data

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin ara \
 && mkdir -p /app/.index /app/runs && chown 10001 /app/.index /app/runs
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"
ENTRYPOINT ["ara"]
CMD ["serve", "-c", "configs/k8s.yaml"]
