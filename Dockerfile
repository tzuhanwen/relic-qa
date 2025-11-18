FROM python:3.11-slim

WORKDIR /app

COPY . .

WORKDIR /app/backend

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers

RUN pip install --no-cache-dir poetry && \
    poetry install --no-root --no-interaction --no-ansi

CMD ["poetry", "run", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
