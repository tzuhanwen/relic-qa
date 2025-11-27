# ---------- Builder ----------
FROM python:3.12 AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential python3-dev git \
    && rm -rf /var/lib/apt/lists/*

# Install deps into a site-packages style folder
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    sentence-transformers \
    uvicorn \
    # transformers \
    # accelerate \
    # numpy \
    --target=/app/python_packages

RUN pip install --no-cache-dir "poetry>=1.6,<2.0" && poetry --version

COPY pyproject.toml poetry.lock* ./

RUN poetry export -f requirements.txt -o requirements.txt
RUN pip install --no-cache-dir \
    --target=/app/python_packages \
    -r requirements.txt
    

# ---------- Runtime ----------
FROM python:3.12-slim

# Copy site-packages from builder
COPY --from=builder /app/python_packages /opt/python

# Add to PYTHONPATH so model.py can import
ENV PYTHONPATH="/opt/python"

WORKDIR /app

COPY . .

ENTRYPOINT ["python", "-m"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
