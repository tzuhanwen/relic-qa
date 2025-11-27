# ---------- Builder stage ----------
FROM python:3.11-slim AS builder

# Install system deps (如果你有需要 gcc/uvloop/ffi 就在這補)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install poetry
ENV POETRY_VERSION=1.8.3
RUN pip install --no-cache-dir poetry==$POETRY_VERSION

# Disable venv, so it installs into global (方便搬)
RUN poetry config virtualenvs.create false

WORKDIR /app

# Copy only pyproject & lock -> maximize Docker cache
COPY pyproject.toml poetry.lock* ./

# Install dependencies (no project files yet)
RUN poetry install --no-interaction --no-ansi --no-root

# Now copy source code
COPY . .

# Optional: build wheel for the project
RUN poetry build --format wheel

# ---------- Final stage ----------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy dependencies from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy source code
COPY . .

CMD ["python", "-m", "backend.run"]
