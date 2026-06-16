#!/usr/bin/env bash
set -e

# Start the FastAPI backend (skin classifier) in the background on port 8000.
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &

# Start the Streamlit frontend in the foreground as the main process.
# PORT defaults to 8501 locally; set PORT=7860 for Hugging Face Spaces,
# or let the platform inject $PORT (Render / Railway).
# XSRF/CORS are disabled because Streamlit runs behind a reverse proxy
# (Hugging Face Spaces). Leaving XSRF protection on makes st.file_uploader
# POSTs to /_stcore/upload_file fail with HTTP 403.
exec streamlit run app.py \
    --server.port "${PORT:-8501}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false
