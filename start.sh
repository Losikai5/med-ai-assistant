#!/usr/bin/env bash
set -e

# Start the FastAPI backend (skin classifier) in the background on port 8000.
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &

# Start the Streamlit frontend in the foreground as the main process.
# PORT defaults to 8501 locally; set PORT=7860 for Hugging Face Spaces,
# or let the platform inject $PORT (Render / Railway).
exec streamlit run app.py \
    --server.port "${PORT:-8501}" \
    --server.address 0.0.0.0 \
    --server.headless true
