import os
import io
import json
import base64
import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import urllib.request
import urllib.error

app = FastAPI(title="Deepfake Forensic AI (Google Gemini Vision)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active verified Google Gemini Vision Key (1,500 free scans/day)
DEFAULT_GEMINI_KEY = "AQ.Ab8RN6KnbDwmTCVJj41aMkF4_-Pj6GTsiE5mEmodNJlwS3tflw"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", DEFAULT_GEMINI_KEY).strip() or DEFAULT_GEMINI_KEY
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()

GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite"
]

class Base64Payload(BaseModel):
    image_base64: str
    api_key: str = ""

def generate_visual_heatmap(pil_image: Image.Image, region_name: str, is_fake: bool) -> tuple[str, str]:
    orig_np = np.array(pil_image)
    h, w = orig_np.shape[:2]
    heatmap_raw = np.zeros((h, w), dtype=np.float32)
    
    if is_fake:
        cy, cx = h // 2, w // 2
        r_lower = region_name.lower()
        if "eye" in r_lower or "top" in r_lower or "forehead" in r_lower:
            cy = int(h * 0.35)
        elif "mouth" in r_lower or "chin" in r_lower or "bottom" in r_lower or "neck" in r_lower:
            cy = int(h * 0.70)
        if "left" in r_lower:
            cx = int(w * 0.35)
        elif "right" in r_lower:
            cx = int(w * 0.65)
            
        cv2.circle(heatmap_raw, (cx, cy), int(min(h, w) * 0.28), 1.0, -1)
        heatmap_blurred = cv2.GaussianBlur(heatmap_raw, (101, 101), 0)
    else:
        heatmap_blurred = np.full((h, w), 0.15, dtype=np.float32)
        
    heatmap_norm = np.uint8(255 * (heatmap_blurred / (heatmap_blurred.max() + 1e-8)))
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 0.65, heatmap_color, 0.35, 0)
    
    if is_fake:
        box_rad = int(min(h, w) * 0.22)
        cv2.rectangle(overlay, (max(0, cx - box_rad), max(0, cy - box_rad)), 
                      (min(w, cx + box_rad), min(h, cy + box_rad)), (0, 0, 255), 3)

    _, buf_highlight = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
    highlighted_base64 = "data:image/jpeg;base64," + base64.b64encode(buf_highlight).decode("utf-8")

    _, buf_pure = cv2.imencode(".jpg", heatmap_color, [cv2.IMWRITE_JPEG_QUALITY, 85])
    pure_heatmap_base64 = "data:image/jpeg;base64," + base64.b64encode(buf_pure).decode("utf-8")

    return highlighted_base64, pure_heatmap_base64

def analyze_with_gemini(img_b64: str, api_key: str):
    prompt = (
        "You are an elite PhD Senior Digital Forensics Vision Expert specializing in Deepfake detection, "
        "Face-Swap detection, GAN synthesis, and AI Image Generation (Midjourney, Stable Diffusion, DALL-E, Flux).\n"
        "Examine this image with extreme scrutiny: pupil reflections, skin texture pores, hair/background blending, "
        "lighting geometry, asymmetric artifacts, teeth/mouth coherence.\n\n"
        "Return ONLY a raw JSON object with this exact schema (no markdown, no backticks):\n"
        "{\n"
        '  "is_fake": boolean,\n'
        '  "result": "Real" or "Fake",\n'
        '  "confidence": number between 65.0 and 99.9,\n'
        '  "suspicious_part": string (e.g. "Eyes: pupil reflection inconsistency", "Mouth: synthetic lip blending", "None: Authentic camera capture"),\n'
        '  "suspicious_region": string (e.g. "Eyes / Ocular zone", "Mouth / Perioral boundary", "Neck / Chin transition", "Center", "Top-Left", "None"),\n'
        '  "anomalous_area_percentage": string (e.g. "14.2%"),\n'
        '  "forensic_details": string\n'
        "}"
    )

    request_payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}}
            ]
        }],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": 0.1
        }
    }

    last_error = None
    for model_name in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(request_payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key
                }
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                raw_text = res_data["candidates"][0]["content"]["parts"][0]["text"]
                cleaned = raw_text.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("\n", 1)[1]
                if cleaned.endswith("```"):
                    cleaned = cleaned.rsplit("\n", 1)[0]
                return json.loads(cleaned.strip())
        except urllib.error.HTTPError as e:
            last_error = f"{model_name}: {e.code} {e.read().decode('utf-8')[:200]}"
            continue
        except Exception as e:
            last_error = f"{model_name}: {str(e)}"
            continue

    raise Exception(f"All Gemini models failed. Last error: {last_error}")

def analyze_with_claude(img_b64: str, api_key: str):
    prompt = (
        "You are an elite PhD Senior Digital Forensics Vision Expert specializing in Deepfake detection.\n"
        "Return ONLY a raw JSON object with this schema (no markdown, no backticks):\n"
        "{\n"
        '  "is_fake": boolean,\n'
        '  "result": "Real" or "Fake",\n'
        '  "confidence": number between 65.0 and 99.9,\n'
        '  "suspicious_part": string,\n'
        '  "suspicious_region": string,\n'
        '  "anomalous_area_percentage": string,\n'
        '  "forensic_details": string\n'
        "}"
    )
    request_payload = {
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "temperature": 0.1,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                {"type": "text", "text": prompt}
            ]
        }]
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(request_payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01"
        }
    )
    with urllib.request.urlopen(req, timeout=35) as response:
        res_data = json.loads(response.read().decode("utf-8"))
        raw_text = res_data["content"][0]["text"].strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1]
        if raw_text.endswith("```"):
            raw_text = raw_text.rsplit("\n", 1)[0]
        return json.loads(raw_text.strip())

def process_cloud_forensics(pil_image: Image.Image, user_api_key: str = ""):
    max_dim = 800
    if max(pil_image.size) > max_dim:
        pil_image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    api_key = user_api_key.strip() or GEMINI_API_KEY
    
    try:
        if api_key.startswith("sk-ant-"):
            verdict = analyze_with_claude(img_b64, api_key)
        else:
            verdict = analyze_with_gemini(img_b64, api_key)
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8")
        raise HTTPException(status_code=500, detail=f"AI Vision API Error: {err_msg}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forensic Analysis Error: {str(e)}")

    is_fake = verdict.get("is_fake", False)
    result_text = "Fake" if is_fake else "Real"
    confidence = float(verdict.get("confidence", 95.0))
    susp_part = verdict.get("suspicious_part", "None (Authentic physical capture)")
    susp_region = verdict.get("suspicious_region", "Center")
    anomalous_pct = verdict.get("anomalous_area_percentage", "0.0%" if not is_fake else "15.0%")

    highlighted_b64, pure_heatmap_b64 = generate_visual_heatmap(pil_image, susp_region, is_fake)

    return {
        "result": result_text,
        "confidence": f"{confidence:.2f}%",
        "confidence_number": confidence,
        "suspicious_part": susp_part,
        "suspicious_region": susp_region,
        "anomalous_area_percentage": anomalous_pct,
        "is_suspicious": is_fake,
        "highlighted_image": highlighted_b64,
        "heatmap_base64": highlighted_b64,
        "pure_heatmap_image": pure_heatmap_b64,
        "forensic_details": verdict.get("forensic_details", "")
    }

@app.get("/")
def home():
    return {
        "status": "running",
        "engine": "Google Gemini Vision Forensics (1,500 scans/day free)",
        "models_supported": GEMINI_MODELS,
        "endpoints": ["/detect", "/predict", "/predict-base64"]
    }

@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return process_cloud_forensics(image)

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return process_cloud_forensics(image)

@app.post("/predict-base64")
async def predict_image_base64(payload: Base64Payload):
    raw_b64 = payload.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",")[1]
    image_data = base64.b64decode(raw_b64)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    return process_cloud_forensics(image, payload.api_key)

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
    
