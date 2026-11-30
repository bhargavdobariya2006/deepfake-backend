import base64
import cv2
import io
import json
import os
import urllib.error
import urllib.request
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
from pydantic import BaseModel

app = FastAPI(title="Deepfake Forensic AI (Anthropic Claude 3.5 Sonnet Edition)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


class Base64Payload(BaseModel):
  image_base64: str
  api_key: str = ""


def generate_visual_heatmap(
    pil_image: Image.Image, region_name: str, is_fake: bool
) -> tuple[str, str]:
  orig_np = np.array(pil_image)
  h, w = orig_np.shape[:2]

  heatmap_raw = np.zeros((h, w), dtype=np.float32)

  if is_fake:
    cy, cx = h // 2, w // 2
    r_lower = region_name.lower()
    if "eye" in r_lower or "top" in r_lower or "forehead" in r_lower:
      cy = int(h * 0.35)
    elif (
        "mouth" in r_lower
        or "chin" in r_lower
        or "bottom" in r_lower
        or "neck" in r_lower
    ):
      cy = int(h * 0.70)
    if "left" in r_lower:
      cx = int(w * 0.35)
    elif "right" in r_lower:
      cx = int(w * 0.65)

    cv2.circle(heatmap_raw, (cx, cy), int(min(h, w) * 0.28), 1.0, -1)
    heatmap_blurred = cv2.GaussianBlur(heatmap_raw, (101, 101), 0)
  else:
    heatmap_blurred = np.full((h, w), 0.15, dtype=np.float32)

  heatmap_norm = np.uint8(
      255 * (heatmap_blurred / (heatmap_blurred.max() + 1e-8))
  )
  heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

  orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
  overlay = cv2.addWeighted(orig_bgr, 0.65, heatmap_color, 0.35, 0)

  if is_fake:
    box_rad = int(min(h, w) * 0.22)
    cv2.rectangle(
        overlay,
        (max(0, cx - box_rad), max(0, cy - box_rad)),
        (min(w, cx + box_rad), min(h, cy + box_rad)),
        (0, 0, 255),
        3,
    )

  _, buf_highlight = cv2.imencode(
      ".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 85]
  )
  highlighted_base64 = "data:image/jpeg;base64," + base64.b64encode(
      buf_highlight
  ).decode("utf-8")

  _, buf_pure = cv2.imencode(".jpg", heatmap_color, [cv2.IMWRITE_JPEG_QUALITY, 85])
  pure_heatmap_base64 = "data:image/jpeg;base64," + base64.b64encode(
      buf_pure
  ).decode("utf-8")

  return highlighted_base64, pure_heatmap_base64


def analyze_with_claude_ai(pil_image: Image.Image, user_api_key: str = ""):
  max_dim = 800
  if max(pil_image.size) > max_dim:
    pil_image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

  buf = io.BytesIO()
  pil_image.save(buf, format="JPEG", quality=85)
  img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

  api_key = user_api_key or ANTHROPIC_API_KEY
  if not api_key:
    raise HTTPException(
        status_code=400,
        detail=(
            "Anthropic Claude API Key missing! Set ANTHROPIC_API_KEY environment"
            " variable on Render or in App Settings."
        ),
    )

  prompt = (
      "You are an elite PhD Senior Digital Media Forensics Specialist with"
      " world-class expertise in detecting Deepfakes, Face-Swaps, GAN"
      " manipulations, and AI image generators (Midjourney v6, Flux, Stable"
      " Diffusion, DALL-E 3).\n\nAnalyze this image with forensic precision."
      " Look at:\n- Corneal reflections in the pupils (are light reflections"
      " optically consistent?)\n- Facial pore patterns (natural biological"
      " texture vs AI diffusion smoothing)\n- Teeth/lip boundary and perioral"
      " transitions (synthetic warping/blurring)\n- Ear and earlobe symmetry"
      " and cartilage structure\n- Hair strand rendering and silhouette"
      " splicing artifacts\n- Lighting angle coherence across the subject vs"
      " background\n\nReturn ONLY a valid JSON object with no markdown"
      ' formatting and no backticks:\n{\n  "is_fake": boolean,\n  "result":'
      ' "Real" or "Fake",\n  "confidence": number between 65.0 and 99.9,\n '
      ' "suspicious_part": string (concise explanation of the exact anatomical'
      ' anomaly found, or "None: Natural optical camera capture"),\n '
      ' "suspicious_region": string (one of: "Eyes / Ocular zone", "Mouth /'
      ' Perioral boundary", "Neck / Chin transition", "Hair / Head silhouette'
      ' boundary", "Skin texture", "Center", "Top-Left", "Top-Right",'
      ' "Bottom-Left", "Bottom-Right", "None"),\n  "anomalous_area_percentage":'
      ' string (e.g. "14.2%"),\n  "forensic_details": string (2-3 sentences of'
      " deep technical optical forensic reasoning)\n}"
  )

  request_payload = {
      "model": "claude-3-5-sonnet-20241022",
      "max_tokens": 1024,
      "temperature": 0.1,
      "messages": [{
          "role": "user",
          "content": [
              {
                  "type": "image",
                  "source": {
                      "type": "base64",
                      "media_type": "image/jpeg",
                      "data": img_b64,
                  },
              },
              {"type": "text", "text": prompt},
          ],
      }],
  }

  req = urllib.request.Request(
      "https://api.anthropic.com/v1/messages",
      data=json.dumps(request_payload).encode("utf-8"),
      headers={
          "Content-Type": "application/json",
          "x-api-key": api_key,
          "anthropic-version": "2023-06-01",
      },
  )

  try:
    with urllib.request.urlopen(req, timeout=35) as response:
      res_data = json.loads(response.read().decode("utf-8"))
      raw_text = res_data["content"][0]["text"]
      cleaned = raw_text.strip()
      if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]
      if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("\n", 1)[0]
      ai_verdict = json.loads(cleaned.strip())
  except urllib.error.HTTPError as e:
    err_msg = e.read().decode("utf-8")
    raise HTTPException(
        status_code=500, detail=f"Claude Vision API Error: {err_msg}"
    )
  except Exception as e:
    raise HTTPException(
        status_code=500, detail=f"Forensic Analysis Error: {str(e)}"
    )

  is_fake = ai_verdict.get("is_fake", False)
  result_text = "Fake" if is_fake else "Real"
  confidence = float(ai_verdict.get("confidence", 95.0))
  susp_part = ai_verdict.get(
      "suspicious_part", "None (Authentic physical capture)"
  )
  susp_region = ai_verdict.get("suspicious_region", "Center")
  anomalous_pct = ai_verdict.get(
      "anomalous_area_percentage", "0.0%" if not is_fake else "15.0%"
  )

  highlighted_b64, pure_heatmap_b64 = generate_visual_heatmap(
      pil_image, susp_region, is_fake
  )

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
      "forensic_details": ai_verdict.get("forensic_details", ""),
  }


@app.get("/")
def home():
  has_key = bool(ANTHROPIC_API_KEY)
  return {
      "status": "running",
      "platform": "Anthropic Claude 3.5 Sonnet Vision + Render Cloud",
      "ai_engine": "Claude 3.5 Sonnet Multimodal Forensics",
      "api_key_configured": has_key,
      "endpoints": ["/detect", "/predict", "/predict-base64"],
  }


@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
  contents = await file.read()
  image = Image.open(io.BytesIO(contents)).convert("RGB")
  return analyze_with_claude_ai(image)


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
  contents = await file.read()
  image = Image.open(io.BytesIO(contents)).convert("RGB")
  return analyze_with_claude_ai(image)


@app.post("/predict-base64")
async def predict_image_base64(payload: Base64Payload):
  raw_b64 = payload.image_base64
  if "," in raw_b64:
    raw_b64 = raw_b64.split(",")[1]
  image_data = base64.b64decode(raw_b64)
  image = Image.open(io.BytesIO(image_data)).convert("RGB")
  return analyze_with_claude_ai(image, payload.api_key)


if __name__ == "__main__":
  import uvicorn

  port = int(os.environ.get("PORT", 8000))
  uvicorn.run(app, host="0.0.0.0", port=port)
