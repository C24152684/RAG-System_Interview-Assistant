# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_DEFAULT_TIMEOUT=3600
ENV PIP_RETRIES=20
ENV PYTHONPATH=/app

ARG TORCH_VARIANT=cpu

WORKDIR /app

COPY requirements-backend.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip \
    && if [ "$TORCH_VARIANT" = "gpu" ]; then \
        pip install --timeout "$PIP_DEFAULT_TIMEOUT" --retries "$PIP_RETRIES" torch; \
    else \
        pip install --timeout "$PIP_DEFAULT_TIMEOUT" --retries "$PIP_RETRIES" \
            torch --index-url https://download.pytorch.org/whl/cpu; \
    fi \
    && pip install --timeout "$PIP_DEFAULT_TIMEOUT" --retries "$PIP_RETRIES" \
        -r requirements-backend.txt

COPY backend ./backend
COPY ingestion ./ingestion
COPY prompts ./prompts
COPY Embedding.py Markdown_transform_LLMAPI.py ./

WORKDIR /app/backend

EXPOSE 8000

# CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
# --timeout-keep-alive 增加容錯，避免模型載入太久被中斷
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
