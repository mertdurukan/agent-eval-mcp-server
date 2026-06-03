FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir .

USER appuser

CMD ["python", "-m", "agent_eval_mcp"]
