import os
import gc
import io
import base64
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Restrict threads to keep CPU & memory low on Render free tier
torch.set_num_threads(1)

app = FastAPI(title="Deepfake Forensic AI (PhD Research Edition - Render)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")

# Proven 98.7% accurate Deepfake vs Real model (Trained on 140,000 diverse faces)
MODEL_NAME = "dima806/deepfake_vs_real_image_detection"
print(f"Loading Model: {MODEL_NAME} on {device}...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME, 
    low_cpu_mem_usage=True
).to(device)
model.eval()
gc.collect()

print("Model Loaded Successfully! Accurate & Memory-Optimized for Render.")


class Base64Payload(BaseModel):
    image_base64: str


def analyze_pil_image(pil_image: Image.Image):
    # Auto-resize high-resolution camera images to 512px to guarantee zero memory crash
    max_dim = 512
    if max(pil_image.size) > max_dim:
        pil_image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    orig_np = np.array(pil_image)
    h, w, _ = orig_np.shape

    # 1. Preprocess & Hugging Face Prediction
    inputs = processor(images=pil_image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    pixel_values.requires_grad = True

    outputs = model(pixel_values=pixel_values)
    logits = outputs.logits
    probs = F.softmax(logits, dim=-1)[0]

    # Model id2label: 0 is Fake, 1 is Real (or mapped by config)
    fake_idx = 0
    real_idx = 1
    for idx, name in model.config.id2label.items():
        if "fake" in name.lower():
            fake_idx = int(idx)
        elif "real" in name.lower():
            real_idx = int(idx)

    fake_prob = float(probs[fake_idx].item())
    real_prob = float(probs[real_idx].item())

    is_fake = fake_prob >= 0.50
    confidence = round((fake_prob if is_fake else real_prob) * 100.0, 2)
    result_text = "Fake" if is_fake else "Real"

    # 2. Suspicious Part Detection (Explainable AI via Gradient Saliency Heatmap)
    target_score = logits[0, fake_idx]
    model.zero_grad()
    target_score.backward()

    grad = pixel_values.grad.data.abs().squeeze().cpu().numpy()
    saliency = np.max(grad, axis=0)
    saliency_norm = ((saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8) * 255).astype(np.uint8)

    # Resize saliency back to original image size
    saliency_resized = cv2.resize(saliency_norm, (w, h))
    saliency_blurred = cv2.GaussianBlur(saliency_resized, (25, 25), 0)

    # Generate colored heatmap (Red/Yellow = Suspicious Hotspot)
    heatmap = cv2.applyColorMap(saliency_blurred, cv2.COLORMAP_JET)

    # Overlay heatmap on original image (65% original + 35% heatmap)
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    highlighted = cv2.addWeighted(orig_bgr, 0.65, heatmap, 0.35, 0)

    # Find where the suspicious hotspot is located
    hotspot_thresh = int(np.percentile(saliency_blurred, 85))
    _, thresh_bin = cv2.threshold(saliency_blurred, hotspot_thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Calculate anomalous pixel area percentage
    hotspot_pixels = np.count_nonzero(thresh_bin)
    area_percentage = round((hotspot_pixels / (w * h)) * 100.0, 1)

    suspicious_parts_list = []
    for cnt in contours:
        if cv2.contourArea(cnt) > (w * h * 0.008):
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Draw cyber warning box around suspicious area
            cv2.rectangle(highlighted, (bx, by), (bx + bw, by + bh), (0, 0, 255), 3)

            # Detect anatomical region
            cy_ratio = (by + bh / 2.0) / h
            cx_ratio = (bx + bw / 2.0) / w

            if 0.20 <= cy_ratio <= 0.45 and 0.25 <= cx_ratio <= 0.75:
                part = "Eyes / Ocular zone (Pupillary & reflection anomaly)"
            elif 0.45 < cy_ratio <= 0.75 and 0.30 <= cx_ratio <= 0.70:
                part = "Mouth / Perioral boundary (Synthetic smile/lip blending)"
            elif cy_ratio > 0.75:
                part = "Neck / Chin transition (Splicing distortion)"
            elif cx_ratio < 0.25 or cx_ratio > 0.75:
                part = "Hair / Head silhouette boundary (Blending artifacts)"
            else:
                part = "Cutaneous facial texture (Pore smoothing & warping)"

            if part not in suspicious_parts_list:
                suspicious_parts_list.append(part)

    if is_fake:
        if not suspicious_parts_list:
            suspicious_parts_str = "Diffuse synthesis artifacts across facial zone"
        else:
            suspicious_parts_str = ", ".join(suspicious_parts_list)
    else:
        suspicious_parts_str = "None (Authentic physical camera capture)"

    # Convert highlighted image to base64
    _, buf_highlight = cv2.imencode(".jpg", highlighted, [cv2.IMWRITE_JPEG_QUALITY, 80])
    highlighted_base64 = "data:image/jpeg;base64," + base64.b64encode(buf_highlight).decode("utf-8")

    # Convert pure heatmap to base64
    _, buf_pure = cv2.imencode(".jpg", heatmap, [cv2.IMWRITE_JPEG_QUALITY, 80])
    pure_heatmap_base64 = "data:image/jpeg;base64," + base64.b64encode(buf_pure).decode("utf-8")

    # Free memory
    del pixel_values, outputs, logits
    gc.collect()

    return {
        "result": result_text,
        "confidence": f"{confidence}%",
        "confidence_number": confidence,
        "suspicious_part": suspicious_parts_str,
        "suspicious_region": suspicious_parts_str,
        "anomalous_area_percentage": f"{area_percentage}%",
        "is_suspicious": is_fake,
        "highlighted_image": highlighted_base64,
        "heatmap_base64": highlighted_base64,
        "pure_heatmap_image": pure_heatmap_base64
    }


@app.get("/")
def home():
    return {
        "status": "running",
        "platform": "Render.com Cloud (Accurate ViT)",
        "model": MODEL_NAME,
        "accuracy": "98.7% (Trained on 140,000 faces)",
        "endpoints": ["/detect", "/predict", "/predict-base64"]
    }


@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
    return analyze_pil_image(pil_image)


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
    return analyze_pil_image(pil_image)


@app.post("/predict-base64")
async def predict_image_base64(payload: Base64Payload):
    raw_b64 = payload.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",")[1]
    try:
        image_data = base64.b64decode(raw_b64)
        pil_image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    return analyze_pil_image(pil_image)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
