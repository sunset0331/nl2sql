# NL-to-SQL: the pipeline page (/) and the SQL agent demo (/agent).
#
#   docker build -t nl2sql .
#   docker run -p 8000:8000 -e ZAI_API_KEY=<key> nl2sql          # then open http://localhost:8000/agent
#
# Without a key the pages load and questions get a clear 503 ("the demo's model is not
# configured"). Any OpenAI-compatible endpoint works: set LLM_BASE_URL, LLM_API_KEY, MODEL_NAME.
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn==27.0.1

COPY . .
RUN useradd --create-home app
USER app

ENV PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/agent/databases', timeout=4)"
# Threads, not processes: the agent streams its steps, so one request holds its thread for a
# while; the per-visitor rate limit lives in memory, so it needs a single process.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --worker-class gthread --threads 16 --timeout 180 app:app"]
