ARG PY_VERSION=3.12

# ---------- builder ----------
FROM python:${PY_VERSION} AS builder

WORKDIR /app

RUN pip install --no-cache-dir "poetry>=1.6,<2.0" && poetry --version

COPY pyproject.toml poetry.lock* ./

RUN poetry export -f requirements.txt -o requirements.txt --without-hashes

RUN pip install --no-cache-dir \
    --target=/app/python_packages \
    -r requirements.txt


# ---------- runtime ----------
FROM python:${PY_VERSION}-slim

# Add to PYTHONPATH so model.py can import
ENV PYTHONPATH="/opt/python"

COPY --from=builder /app/python_packages /opt/python


WORKDIR /app
COPY . .
COPY --from=repo_root ./logging_configs.yaml .

CMD ["python", "app.py"]
