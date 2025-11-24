FROM python:3.11-slim

WORKDIR /app

COPY . .

WORKDIR /app/backend

RUN pip install --no-cache-dir poetry && \
    poetry install --no-root --no-interaction --no-ansi

CMD ["poetry", "run", "python", "-m", "run"]
