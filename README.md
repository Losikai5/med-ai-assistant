---
title: Med AI Assistant
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Med-AI — AI Medical Assistant

> ⚠️ **For educational and research purposes only. Not a substitute for professional medical advice.**

A unified medical assistant with three tools:

- **🤒 Symptom Checker** — select symptoms, get a probable diagnosis + precautions (scikit-learn model).
- **🩺 Skin Disease Classifier** — upload a skin image, get top-3 predictions across 10 conditions (TensorFlow/EfficientNet).
- **🏥 Hospital Locator** — find nearby healthcare facilities via OpenStreetMap.

## Architecture

Two processes that ship in **one Docker image**:

| Process | Tech | Port |
|---------|------|------|
| Frontend | Streamlit (`app.py`) | `8501` (web UI) |
| Backend  | FastAPI (`backend/main.py`) | `8000` (internal) |

The Streamlit app calls the FastAPI backend at `API_URL` (default `http://127.0.0.1:8000`, which is correct inside the single container).

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `PORT` | `8501` | Public port for the Streamlit UI (set `7860` on HF Spaces) |
| `AUTH_COOKIE_KEY` | value in `auth_config.yaml` | **Set this in production** — signing key for the auth cookie |
| `API_URL` | `http://127.0.0.1:8000` | URL of the FastAPI backend |
| `DB_PATH` | `users.db` | SQLite path for user accounts |
| `MODEL_PATH` | `model/skin_classifier.h5` | Skin classifier model |
| `CLASS_NAMES_PATH` | `model/class_names.json` | Skin classifier labels |

## Run locally

```bash
python -m venv venv && source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# Terminal 1 — backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — frontend
streamlit run app.py
```

Or with Docker (runs both):

```bash
docker build -t med-ai .
docker run -p 8501:8501 -e AUTH_COOKIE_KEY="$(openssl rand -hex 32)" med-ai
# open http://localhost:8501
```

## Deploy

### Hugging Face Spaces (Docker) — recommended for a free demo
1. Create a new **Docker** Space.
2. Push this repo to it (or connect the GitHub repo).
3. In **Settings → Variables and secrets**, add secret `AUTH_COOKIE_KEY` and variable `PORT=7860`.
4. Spaces builds the `Dockerfile` automatically and serves the UI.

### Render / Railway
1. New **Web Service** → from this GitHub repo → **Docker** runtime.
2. Set env var `AUTH_COOKIE_KEY` (and `PORT` is injected automatically).
3. Choose an instance with **≥ 2 GB RAM** (TensorFlow needs it).

### VPS (single container)
```bash
docker build -t med-ai .
docker run -d --restart unless-stopped -p 80:8501 \
  -e AUTH_COOKIE_KEY="$(openssl rand -hex 32)" med-ai
```

## Notes / limitations
- **Auth & accounts** use SQLite (`users.db`), which is **ephemeral** on most PaaS hosts — registrations reset on redeploy. Use a managed database (e.g. Postgres) for persistence.
- Default login: `admin` (see `auth_config.yaml`). Change credentials before any real use.
- Memory: the skin classifier loads a ~48 MB TensorFlow model; budget ~1.5–2 GB RAM.
