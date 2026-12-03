import io
import base64
import cv2
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoImageProcessor, SiglipForImageClassification

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = SiglipForImageClassification.from_pretrained(MODEL_ID)
model.eval()

# Sir na screenshot pramane label mapping
ID2LABEL = {0: "Fake", 1: "Real"}


def get_region_name(x_ratio: float, y_ratio: float) -> str:
    v = "Top" if y_ratio < 0.33 else ("Middle" if y_ratio < 0.66 else "Bottom")
    h = "Left" if x_ratio < 0.33 else ("Center" if x_ratio < 0.66 else "Right")
    return "Center" if (v == "Middle" and h == "Center") else f"{v}-{h}"


def generate_siglip_heatmap(image: Image.Image, inputs) -> tuple[str, str]:
    """SigLIP vision patches mathi suspicious region ane heatmap banave che."""
    with torch.no_grad():
        vision_out = model.vision_model(pixel_values=inputs["pixel_values"])
        # Shape: (1, num_patches, hidden_dim)
        patch_tokens = vision_out.last_hidden_state[0]
        patch_scores = patch_tokens.norm(dim=-1).cpu().numpy()

    grid_size = int(np.sqrt(patch_scores.shape[0]))
    attn_map = patch_scores[: grid_size * grid_size].reshape(grid_size, grid_size)

    # Peak suspicious region
    peak_y, peak_x = np.unravel_index(np.argmax(attn_map), attn_map.shape)
    region_label = get_region_name(peak_x / grid_size, peak_y / grid_size)

    # Normalize & resize heatmap
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
    orig_np = np.array(image)
    heatmap = cv2.resize(attn_map, (orig_np.shape[1], orig_np.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_np, 0.6, heatmap_color, 0.4, 0)

    buffered = io.BytesIO()
    Image.fromarray(overlay).save(buffered, format="JPEG")
    heatmap_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return heatmap_b64, region_label


@app.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]

    pred_idx = probs.argmax().item()
    result_label = ID2LABEL.get(pred_idx, "Real")
    confidence = round(probs[pred_idx].item() * 100, 2)

    response = {
        "result": result_label,
        "confidence": confidence,
        "suspicious_region": None,
        "heatmap_base64": None,
    }

    if result_label == "Fake":
        heatmap_b64, region = generate_siglip_heatmap(image, inputs)
        response["suspicious_region"] = region
        response["heatmap_base64"] = heatmap_b64

    return response
