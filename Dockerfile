FROM python:3.12-slim-trixie AS analysis
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp PYTHONPATH=/app/src
RUN pip install --no-cache-dir "psycopg[binary]>=3.2,<4" "zstandard>=0.22,<1" "duckdb>=1,<2" "polars>=1,<2" "pyarrow>=18" "lxml>=5,<7" "lingua-language-detector==2.1.1"
COPY src/torparse/__init__.py src/torparse/blobs.py src/torparse/snapshot.py src/torparse/clean.py src/torparse/dedup.py src/torparse/export.py src/torparse/report.py src/torparse/guard.py /app/src/torparse/
RUN python -c "from torparse.clean import language; assert language('Қазақстан Республикасының мемлекеттік тілі қазақ тілі. Қазақстанның табиғаты өте әдемі.') == 'kk'"
RUN python -m torparse.export --help >/dev/null && python -m torparse.report --help >/dev/null
ENTRYPOINT ["python", "-m", "torparse.snapshot"]

# Optional M9 build. Only public model artifacts are downloaded at build time.
FROM analysis AS gpu
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
RUN pip install --no-cache-dir transformers==4.57.6 sentencepiece numpy

FROM gpu AS embeddings
COPY src/torparse/embed.py /app/src/torparse/
RUN python -m torparse.embed download
# The downloader uses umask 077 as root. Compose runs with the host user's UID.
# Expose only the public model artifacts, leaving the download cache private.
RUN chmod 0755 /model && chmod 0644 /model/*.json /model/model.safetensors /model/sentencepiece.bpe.model
ENV HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
USER 65534:65534
RUN python -c "from torparse.embed import Encoder; Encoder('cpu').query('hello')"
ENTRYPOINT ["python", "-m", "torparse.embed"]

# Optional M10. Keep the large weights layer independent of classifier edits.
FROM gpu AS classify
COPY src/torparse/llm_weights.py /app/src/torparse/
RUN python -m torparse.llm_weights
RUN pip install --no-cache-dir accelerate==1.10.1
ENV HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
USER 65534:65534
RUN python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('/qwen', local_files_only=True)"
COPY src/torparse/classify.py src/torparse/classify_context.py src/torparse/classify_decode.py src/torparse/classify_audit.py /app/src/torparse/
RUN python -m torparse.classify --help >/dev/null && \
    python -c "from transformers import AutoTokenizer; from torparse.classify import Choices, LABELS; c = Choices(AutoTokenizer.from_pretrained('/qwen', local_files_only=True), LABELS); c.start(()); c.start((1,2,3,4,5))"
ENTRYPOINT ["python", "-m", "torparse.classify"]

# Collector services: Python, Tor and the PostgreSQL client tools.
FROM python:3.15-slim-trixie AS app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
# pg_dump must not be older than the server (18), so it comes from PostgreSQL's own repository.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates postgresql-common tor \
 && /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y \
 && apt-get install -y --no-install-recommends postgresql-client-18 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir --no-deps .
CMD ["torparse", "--help"]

FROM app AS test
RUN pip install --no-cache-dir pytest
COPY tests tests
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
