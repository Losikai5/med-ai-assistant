import os
import json
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import io

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Skin Disease Classifier API",
    description="Upload a skin image and get top-3 disease predictions",
    version="1.0.0"
)

# Allow Streamlit frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Load model and class names on startup ────────────────────────────────────
print("Loading model...")
# Paths default to running from the repo root (e.g. `uvicorn backend.main:app`).
# Override with env vars if your working directory differs.
MODEL_PATH       = os.environ.get("MODEL_PATH", "model/skin_classifier.h5")
CLASS_NAMES_PATH = os.environ.get("CLASS_NAMES_PATH", "model/class_names.json")

model = load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

print(f"Model loaded ✅ — {len(class_names)} classes")

# ── Disease info dictionary ──────────────────────────────────────────────────
disease_info = {
    "Eczema": {
        "description": "A condition causing inflamed, itchy, cracked skin.",
        "symptoms": ["itchy skin", "red patches", "dry skin", "rashes"],
        "advice": "Moisturise regularly. Avoid triggers like soaps and stress."
    },
    "Melanoma": {
        "description": "A serious form of skin cancer developing in melanocytes.",
        "symptoms": ["unusual mole", "dark patch", "bleeding lesion"],
        "advice": "Seek immediate medical attention. Early detection is critical."
    },
    "Atopic Dermatitis": {
        "description": "Chronic skin inflammation causing itchy, red skin.",
        "symptoms": ["intense itching", "red rashes", "dry scaly skin"],
        "advice": "Use prescribed topical creams. Avoid known allergens."
    },
    "Basal Cell Carcinoma": {
        "description": "The most common type of skin cancer, rarely spreads.",
        "symptoms": ["pearly bump", "flat flesh-coloured lesion", "bleeding sore"],
        "advice": "Consult a dermatologist promptly for evaluation."
    },
    "Melanocytic Nevi": {
        "description": "Common moles formed by clusters of pigmented cells.",
        "symptoms": ["brown or black mole", "smooth edges", "uniform colour"],
        "advice": "Monitor for changes in size, shape or colour. See a doctor if changes occur."
    },
    "Benign Keratosis": {
        "description": "Non-cancerous skin growths that appear with age.",
        "symptoms": ["waxy growth", "light tan to black patches", "slightly raised"],
        "advice": "Usually harmless. See a doctor if irritated or uncertain."
    },
    "Psoriasis & Lichen Planus": {
        "description": "Chronic conditions causing skin cell buildup and rashes.",
        "symptoms": ["red patches", "silvery scales", "dry cracked skin", "itching"],
        "advice": "Use medicated creams. Avoid triggers like stress and infections."
    },
    "Seborrheic Keratoses": {
        "description": "Common non-cancerous skin growths in older adults.",
        "symptoms": ["waxy brown growth", "scaly texture", "slightly raised"],
        "advice": "Harmless but can be removed if bothersome. Consult a dermatologist."
    },
    "Tinea & Fungal Infections": {
        "description": "Fungal infections affecting the skin, hair and nails.",
        "symptoms": ["ring-shaped rash", "scaly skin", "itching", "redness"],
        "advice": "Use antifungal creams. Keep skin dry and clean."
    },
    "Warts & Viral Infections": {
        "description": "Skin growths caused by the human papillomavirus (HPV).",
        "symptoms": ["rough bumps", "flesh-coloured growths", "small fleshy grainy bumps"],
        "advice": "Avoid touching or picking warts. Over-the-counter treatments available."
    }
}

# ── Helper: preprocess image for EfficientNetB3 ──────────────────────────────
def prepare_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)          # EfficientNet's own normalisation
    arr = np.expand_dims(arr, axis=0)    # add batch dimension → (1, 224, 224, 3)
    return arr

# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Skin Disease Classifier API is running",
        "version": "1.0.0",
        "classes": len(class_names)
    }

@app.get("/diseases")
def get_diseases():
    """Return list of all detectable diseases with descriptions."""
    return {
        "total": len(class_names),
        "diseases": [
            {
                "id": i,
                "name": name,
                "description": disease_info.get(name, {}).get("description", ""),
                "symptoms": disease_info.get(name, {}).get("symptoms", [])
            }
            for i, name in enumerate(class_names)
        ]
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Accept a skin image and return top-3 disease predictions."""

    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported"
        )

    # Read and preprocess image
    image_bytes = await file.read()
    try:
        img_array = prepare_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {str(e)}")

    # Run prediction
    predictions = model.predict(img_array, verbose=0)[0]

    # Get top 3 predictions
    top3_indices = np.argsort(predictions)[::-1][:3]
    top3 = [
        {
            "rank": i + 1,
            "disease": class_names[idx],
            "confidence": round(float(predictions[idx]) * 100, 2),
            "description": disease_info.get(class_names[idx], {}).get("description", ""),
            "advice": disease_info.get(class_names[idx], {}).get("advice", "")
        }
        for i, idx in enumerate(top3_indices)
    ]

    return {
        "predictions": top3,
        "disclaimer": "This is not a substitute for professional medical diagnosis. Always consult a qualified dermatologist."
    }