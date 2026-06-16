# Med-AI — single image running both the FastAPI backend and the Streamlit frontend.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app

# Runtime libs needed by tensorflow-cpu / scikit-learn (OpenMP) + curl for model fetch.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the rest of the application.
COPY . .

# Fetch model files if they weren't shipped in the build context.
# (Hugging Face Spaces builds from a context without the large model blobs;
# Render/VPS builds from the full git repo and already have them, so this is skipped.)
ARG MODEL_BASE=https://raw.githubusercontent.com/Losikai5/med-ai-assistant/main
RUN set -e; mkdir -p model; \
    for f in model/skin_classifier.h5 disease_model.pkl symptom_features.pkl; do \
        if [ ! -f "$f" ]; then \
            echo "Fetching $f from GitHub..."; \
            curl -fSL --retry 5 --retry-delay 3 -o "$f" "$MODEL_BASE/$f"; \
        fi; \
    done

RUN chmod +x start.sh

# 8501 = Streamlit (web UI), 8000 = FastAPI (internal API)
EXPOSE 8501 8000

CMD ["./start.sh"]
