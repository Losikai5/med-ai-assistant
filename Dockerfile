# Med-AI — single image running both the FastAPI backend and the Streamlit frontend.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app

# Runtime libs needed by tensorflow-cpu / scikit-learn (OpenMP).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the rest of the application.
COPY . .

RUN chmod +x start.sh

# 8501 = Streamlit (web UI), 8000 = FastAPI (internal API)
EXPOSE 8501 8000

CMD ["./start.sh"]
