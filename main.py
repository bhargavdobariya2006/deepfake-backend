import io
import os
import base64
import cv2
import requests
import numpy as np
from PIL import Image, ImageChops
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SIGHTENGINE_USER = os.getenv("SIGHTENGINE_API_USER", "")
SIGHTENGINE_SECRET = os.getenv("SIGHTENGINE_API_SECRET", "")


def get_region_name(x_ratio: float, y_ratio: float) -> str:
    v = "Top" if y_ratio < 0.33 else ("Middle" if y_ratio < 0.66 else "Bottom")
    h = "Left" if x_ratio < 0.33 else ("Center" if x_ratio < 0.66 else "Right")
    return "Center" if (v == "Middle" and h == "Center") else f"{v}-{h}"


def generate_ela_heatmap(image: Image.Image) -> tuple[str, str]:
    """Error Level Analysis (ELA) thi suspicious region ane heatmap banave che."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    diff = ImageChops.difference(image, resaved)
    diff_np = np.array(diff, dtype=np.float32)
    gray = cv2.cvtColor(diff_np, cv2.COLOR_RGB2GRAY)

    # Smooth & normalize
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    norm = (blur - blur.min()) / (blur.max() - blur.min() + 1e-8)

    # Peak suspicious point
    peak_y, peak_x = np.unravel_index(np.argmax(norm), norm.shape)
    region_label = get_region_name(peak_x / norm.shape[1], peak_y / norm.shape[0])

    # Heatmap overlay
    heatmap_uint8 = np.uint8(255 * norm)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    orig_np = np.array(image)
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap_color, 0.4, 0)

    out_buf = io.BytesIO()
    Image.fromarray(overlay).save(out_buf, format="JPEG")
    heatmap_b64 = base64.b64encode(out_buf.getvalue()).decode("utf-8")

    return heatmap_b64, region_label


@app.get("/")
def health_check():
    return {"status": "ok", "engine": "Sightengine + ELA"}


@app.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    if not SIGHTENGINE_USER or not SIGHTENGINE_SECRET:
        raise HTTPException(status_code=500, detail="Sightengine API keys missing on server.")

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Sightengine API call (checks both AI-generated & Deepfake)
    res = requests.post(
        "https://api.sightengine.com/1.0/check.json",
        files={"media": (file.filename or "image.jpg", image_bytes, file.content_type or "image/jpeg")},
        data={
            "models": "genai,deepfake",
            "api_user": SIGHTENGINE_USER,
            "api_secret": SIGHTENGINE_SECRET,
        },
        timeout=30,
    )

    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Sightengine error: {res.text}")

    data = res.json()
    type_scores = data.get("type", {})
    ai_score = float(type_scores.get("ai_generated", 0.0))
    df_score = float(type_scores.get("deepfake", 0.0))

    fake_prob = max(ai_score, df_score)
    is_fake = fake_prob >= 0.5

    if is_fake:
        heatmap_b64, region = generate_ela_heatmap(image)
        return {
            "result": "Fake",
            "confidence": round(fake_prob * 100, 2),
            "suspicious_region": region,
            "heatmap_base64": heatmap_b64,
        }

    return {
        "result": "Real",
        "confidence": round((1.0 - fake_prob) * 100, 2),
        "suspicious_region": None,
        "heatmap_base64": None,
    }
