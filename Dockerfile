FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app
WORKDIR /app/app

ENV CHROMA_DIR=/app/app/chroma_store \
    SEED_DIR=/app/app/docs \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app_chroma:app", "--host", "0.0.0.0", "--port", "8000"]
