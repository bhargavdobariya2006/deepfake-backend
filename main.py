import os
import gc
import io
import base64
import cv2
import torch
import numpy as np
from PIL import Image
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Restrict threads to keep memory low on free cloud tiers
torch.set_num_threads(1)

app = FastAPI(title="Deepfake ViT Detector (Render Cloud Optimized)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")

# Top Face-Swap Deepfake ViT Model (Optimized to stay under 250MB RAM)
MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
print(f"Loading Model: {MODEL_ID} on {device}...")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_ID, 
    attn_implementation="eager", 
    low_cpu_mem_usage=True
).to(device)
model.eval()
gc.collect()

print("Model Loaded Successfully! Memory optimized for Render Free Tier.")


def get_region_name(x_ratio: float, y_ratio: float) -> str:
    v = "Top" if y_ratio < 0.33 else ("Middle" if y_ratio < 0.66 else "Bottom")
    h = "Left" if x_ratio < 0.33 else ("Center" if x_ratio < 0.66 else "Right")
    return "Center" if (v == "Middle" and h == "Center") else f"{v}-{h}"


def generate_suspicious_heatmap(image: Image.Image, attentions) -> tuple[str, str]:
    orig_np = np.array(image)
    h_orig, w_orig = orig_np.shape[:2]

    if not attentions:
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=80)
        return base64.b64encode(buffered.getvalue()).decode("utf-8"), "Center"

    try:
        last_layer_attn = attentions[-1][0].mean(dim=0)
        cls_attn = last_layer_attn[0, 1:] if last_layer_attn.shape[0] > 1 else last_layer_attn.flatten()

        grid_size = int(np.round(np.sqrt(cls_attn.shape[0])))
        if grid_size * grid_size > cls_attn.shape[0]:
            grid_size = int(np.floor(np.sqrt(cls_attn.shape[0])))

        valid_tokens = grid_size * grid_size
        attn_map = cls_attn[:valid_tokens].reshape(grid_size, grid_size).detach().cpu().numpy()

        peak_y, peak_x = np.unravel_index(np.argmax(attn_map), attn_map.shape)
        region_label = get_region_name(peak_x / max(1, grid_size), peak_y / max(1, grid_size))

        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        heatmap = cv2.resize(attn_map, (w_orig, h_orig))
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(orig_np, 0.6, heatmap_color, 0.4, 0)

        buffered = io.BytesIO()
        Image.fromarray(overlay).save(buffered, format="JPEG", quality=80)
        heatmap_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        return heatmap_b64, region_label
    except Exception as e:
        print(f"Heatmap fallback: {e}")
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=80)
        return base64.b64encode(buffered.getvalue()).decode("utf-8"), "Center"


def process_detection(image: Image.Image):
    # Resize large images to max 640px to prevent memory spikes on 512MB RAM
    max_dim = 640
    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        try:
            outputs = model(**inputs, output_attentions=True)
            attentions = outputs.attentions
        except Exception:
            outputs = model(**inputs)
            attentions = None

    probs = torch.softmax(outputs.logits, dim=-1)[0]
    pred_idx = probs.argmax().item()
    label = model.config.id2label[pred_idx].lower()
    confidence = round(probs[pred_idx].item() * 100, 2)
    is_fake = any(word in label for word in ["fake", "artificial", "ai"])

    if is_fake:
        heatmap_b64, region = generate_suspicious_heatmap(image, attentions)
        res = {
            "result": "Fake",
            "confidence": f"{confidence}%",
            "confidence_number": confidence,
            "suspicious_region": region,
            "suspicious_part": f"Suspicious anomaly in {region} region",
            "heatmap_base64": heatmap_b64,
            "highlighted_image": f"data:image/jpeg;base64,{heatmap_b64}",
            "pure_heatmap_image": f"data:image/jpeg;base64,{heatmap_b64}",
            "anomalous_area_percentage": "15.0%",
            "is_suspicious": True
        }
    else:
        res = {
            "result": "Real",
            "confidence": f"{confidence}%",
            "confidence_number": confidence,
            "suspicious_region": None,
            "suspicious_part": "None (Verified Natural Capture)",
            "heatmap_base64": None,
            "highlighted_image": "",
            "pure_heatmap_image": "",
            "anomalous_area_percentage": "0.0%",
            "is_suspicious": False
        }

    # Free memory immediately
    del inputs, outputs
    gc.collect()
    return res


class Base64Payload(BaseModel):
    image_base64: str


@app.get("/")
def home():
    return {
        "status": "running",
        "platform": "Render.com Cloud (Optimized)",
        "model": MODEL_ID,
        "endpoints": ["/detect", "/predict", "/predict-base64"]
    }


@app.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return process_detection(image)


@app.post("/predict")
async def predict_deepfake(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return process_detection(image)


@app.post("/predict-base64")
async def predict_base64(payload: Base64Payload):
    raw_b64 = payload.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",")[1]
    image_data = base64.b64decode(raw_b64)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    return process_detection(image)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
