FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code.
COPY app ./app
COPY static ./static
COPY sample_docs ./sample_docs

EXPOSE 8000

# Note: a single web process. For higher throughput run multiple workers
# (e.g. add: --workers 2) once you move state out of process memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
