import os
import sqlite3
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import requests
import yaml
from yaml.loader import SafeLoader
import streamlit_authenticator as stauth
from PIL import Image
from map_utils import render_hospital_map

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Med-AI | Medical Assistant",
    page_icon="🏥",
    layout="wide"
)

# ── Database helpers ──────────────────────────────────────────────────────────
DB_PATH = os.environ.get("DB_PATH", "users.db")

def _init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                email    TEXT UNIQUE NOT NULL,
                name     TEXT NOT NULL,
                password TEXT NOT NULL
            )
        """)

def _load_users():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT username, email, name, password FROM users"
        ).fetchall()
    return {row[0]: {"email": row[1], "name": row[2], "password": row[3]} for row in rows}

def _save_user(username, data):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO users (username, email, name, password) VALUES (?, ?, ?, ?)",
            (username, data.get("email", ""), data.get("name", username), data["password"])
        )

# ── Authentication setup ──────────────────────────────────────────────────────
AUTH_CONFIG_PATH = os.environ.get("AUTH_CONFIG_PATH", "auth_config.yaml")

_init_db()

with open(AUTH_CONFIG_PATH) as f:
    auth_config = yaml.load(f, Loader=SafeLoader)

# Migrate YAML users to DB on first run
if not _load_users() and auth_config.get("credentials", {}).get("usernames"):
    for uname, udata in auth_config["credentials"]["usernames"].items():
        _save_user(uname, udata)

# Always build credentials fresh from DB
auth_config["credentials"] = {"usernames": _load_users()}

# Cookie signing key: prefer the AUTH_COOKIE_KEY env var (set this in production),
# fall back to the value in auth_config.yaml for local development only.
cookie_key = os.environ.get("AUTH_COOKIE_KEY", auth_config["cookie"]["key"])

authenticator = stauth.Authenticate(
    auth_config["credentials"],
    auth_config["cookie"]["name"],
    cookie_key,
    auth_config["cookie"]["expiry_days"],
)

if not st.session_state.get("authentication_status"):
    tab_login, tab_register = st.tabs(["Login", "Create Account"])

    with tab_login:
        authenticator.login()
        if st.session_state.get("authentication_status") is False:
            st.error("Username or password is incorrect.")

    with tab_register:
        try:
            email, username, name = authenticator.register_user(captcha=False)
            if email:
                _save_user(username, auth_config["credentials"]["usernames"][username])
                st.success(f"Account created for **{name}**! Switch to the Login tab to sign in.")
        except Exception as e:
            st.error(e)

    st.stop()

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

# ── Asset loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_symptom_assets():
    model       = joblib.load("disease_model.pkl")
    features    = joblib.load("symptom_features.pkl")
    precautions = pd.read_csv("precautions.csv")
    precautions["Disease"] = precautions["Disease"].str.strip()
    return model, features, precautions

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/caduceus.png", width=72)
    st.title("Med-AI")
    st.caption(f"Logged in as **{st.session_state.get('name', '')}**")
    authenticator.logout("Logout", "sidebar")
    st.divider()

    page = st.radio(
        "Navigate to",
        options=["🏠 Home", "🤒 Symptom Checker", "🩺 Skin Disease Classifier"],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("⚠️ For educational purposes only. Always consult a qualified medical professional.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("Welcome to Med-AI 🏥")
    st.markdown("A unified AI-powered medical assistant built for educational and research purposes.")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.info("### 🤒 Symptom Checker\nDescribe your symptoms and receive a potential diagnosis with recommended precautions.")

    with col2:
        st.success("### 🩺 Skin Classifier\nUpload a skin image and receive an AI-assisted analysis across 10 dermatological conditions.")

    st.divider()
    st.caption("Select a tool from the sidebar to get started.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SYMPTOM CHECKER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤒 Symptom Checker":
    st.title("🤒 Disease Symptom Checker")
    st.markdown("Select your symptoms below to receive a potential diagnosis and recommended precautions.")
    st.divider()

    try:
        model, features, precautions_df = load_symptom_assets()

        selected_symptoms = st.multiselect(
            "Search or select symptoms:",
            options=features,
            help="You can type to search for a symptom, for example 'headache'."
        )

        if st.button("Analyse Symptoms", type="primary"):
            if not selected_symptoms:
                st.warning("Please select at least one symptom before proceeding.")
            else:
                input_data = np.zeros(len(features))
                for s in selected_symptoms:
                    input_data[features.index(s)] = 1

                prediction   = model.predict(input_data.reshape(1, -1))[0]
                confidence   = np.max(model.predict_proba(input_data.reshape(1, -1))) * 100

                st.divider()

                if confidence < 45:
                    st.error(
                        f"Confidence is too low ({confidence:.1f}%). "
                        "The system cannot provide a reliable diagnosis. Please consult a doctor."
                    )
                else:
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.subheader(f"Potential Diagnosis: **{prediction}**")
                    with col2:
                        st.metric("System Confidence", f"{confidence:.1f}%")

                    advice = precautions_df[precautions_df["Disease"] == prediction]
                    if not advice.empty:
                        st.markdown("### Recommended Precautions")
                        c1, c2 = st.columns(2)
                        with c1:
                            st.write(f"✅ {advice['Precaution_1'].values[0]}")
                            st.write(f"✅ {advice['Precaution_2'].values[0]}")
                        with c2:
                            st.write(f"✅ {advice['Precaution_3'].values[0]}")
                            st.write(f"✅ {advice['Precaution_4'].values[0]}")

                    # Hospital locator — shown after every successful diagnosis
                    render_hospital_map()

    except FileNotFoundError as e:
        st.error(f"Required file not found: {e}. Ensure disease_model.pkl, symptom_features.pkl and precautions.csv are in the root folder.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SKIN DISEASE CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🩺 Skin Disease Classifier":
    st.title("🩺 Skin Disease Classifier")
    st.markdown("Upload a clear, well-lit image of the affected skin area to receive an AI-assisted analysis.")
    st.warning("This tool analyses images across 10 dermatological conditions. It is not a substitute for professional diagnosis.")
    st.divider()

    # Sidebar disease list
    with st.sidebar:
        st.markdown("---")
        st.markdown("**Detectable Conditions**")
        try:
            diseases = requests.get(f"{API_URL}/diseases", timeout=5).json()["diseases"]
            for d in diseases:
                with st.expander(d["name"]):
                    st.caption(d["description"])
                    for s in d["symptoms"]:
                        st.write(f"• {s}")
        except Exception:
            st.caption("Disease list unavailable — ensure the API is running.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a skin image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear photograph of the affected skin area."
        )
        if uploaded_file:
            st.image(Image.open(uploaded_file), caption="Uploaded Image", use_column_width=True)

    with col2:
        st.subheader("Analysis Results")

        if not uploaded_file:
            st.info("Upload an image on the left to see the analysis here.")
        else:
            with st.spinner("Analysing image — please wait..."):
                try:
                    uploaded_file.seek(0)
                    response = requests.post(
                        f"{API_URL}/predict",
                        files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                        timeout=30
                    )
                    result = response.json()

                    if response.status_code == 200:
                        predictions = result["predictions"]
                        top         = predictions[0]

                        st.success(f"**Top Match: {top['disease']}**")
                        st.metric("Confidence", f"{top['confidence']}%")
                        st.info(top["description"])
                        st.markdown(f"💊 **Advice:** {top['advice']}")
                        st.divider()

                        st.markdown("**Top 3 Predictions**")
                        for pred in predictions:
                            st.markdown(f"**{pred['rank']}. {pred['disease']}** — {pred['confidence']}%")
                            st.progress(min(int(pred["confidence"]), 100))

                        st.divider()
                        st.caption(result["disclaimer"])

                        # Hospital locator — shown after every successful prediction
                        render_hospital_map()
                    else:
                        st.error(f"Prediction failed: {result.get('detail', 'Unknown error')}")

                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to the API. Ensure the FastAPI backend is running on port 8000.")
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Med-AI v1.0 · Built with TensorFlow, FastAPI & Streamlit · Educational purposes only.")
