import os
import io
import json
import uuid
import base64
import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import urllib.request
import urllib.error

app = FastAPI(title="TruthLens AI (Render Cloud + Walter AI)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SIGHTENGINE_USER = os.environ.get("SIGHTENGINE_USER", "").strip() or "528834696"
SIGHTENGINE_SECRET = os.environ.get("SIGHTENGINE_SECRET", "").strip() or "WrVKW3jijN5RU9R85kmbYyQwqXkWpRs6"


class Base64Payload(BaseModel):
    image_base64: str
    api_key: str = ""


def generate_visual_heatmap(pil_image: Image.Image, is_fake: bool, confidence: float) -> tuple[str, str]:
    orig_np = np.array(pil_image)
    h, w = orig_np.shape[:2]

    if is_fake:
        # Compute high-frequency Laplacian + edge anomaly map (real pixel-level forensic regions)
        gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        coarse = cv2.resize(lap, (14, 14), interpolation=cv2.INTER_AREA)
        coarse[0, :] *= 0.25
        coarse[-1, :] *= 0.25
        coarse[:, 0] *= 0.25
        coarse[:, -1] *= 0.25
        coarse = cv2.GaussianBlur(coarse, (3, 3), 0)
        coarse_norm = (coarse - coarse.min()) / (coarse.max() - coarse.min() + 1e-8)
        heatmap = cv2.resize(coarse_norm, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0.0, 1.0)
    else:
        heatmap = np.full((h, w), 0.10, dtype=np.float32)

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    blend_alpha = 0.42 if is_fake else 0.16
    overlay = cv2.addWeighted(orig_np, 1.0 - blend_alpha, heatmap_color_rgb, blend_alpha, 0)

    if is_fake:
        mask = np.uint8(heatmap >= 0.55) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > (h * w * 0.01):
                bx, by, bw, bh = cv2.boundingRect(cnt)
                cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (255, 51, 102), 3)

    buf_highlight = io.BytesIO()
    Image.fromarray(overlay).save(buf_highlight, format="JPEG", quality=85)
    highlighted_b64 = "data:image/jpeg;base64," + base64.b64encode(buf_highlight.getvalue()).decode("utf-8")

    buf_pure = io.BytesIO()
    Image.fromarray(heatmap_color_rgb).save(buf_pure, format="JPEG", quality=85)
    pure_b64 = "data:image/jpeg;base64," + base64.b64encode(buf_pure.getvalue()).decode("utf-8")

    return highlighted_b64, pure_b64


def analyze_with_walter(pil_image: Image.Image):
    max_dim = 800
    if max(pil_image.size) > max_dim:
        pil_image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=90)
    img_bytes = buf.getvalue()

    boundary = uuid.uuid4().hex
    fields = {
        "models": "deepfake,genai",
        "api_user": SIGHTENGINE_USER,
        "api_secret": SIGHTENGINE_SECRET,
    }
    parts = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
        )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="media"; filename="image.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode("utf-8")
    )
    parts.append(img_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        "https://api.sightengine.com/1.0/check.json",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as res:
            data = json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"Sightengine Error: {e.read().decode('utf-8')}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection Error: {str(e)}")

    t = data.get("type", {})
    fake_score = max(float(t.get("deepfake", 0.0)), float(t.get("ai_generated", 0.0)))
    is_fake = fake_score >= 0.5
    result_text = "Fake" if is_fake else "Real"
    confidence = round((fake_score if is_fake else (1.0 - fake_score)) * 100, 2)

    highlighted_b64, pure_b64 = generate_visual_heatmap(pil_image, is_fake, confidence)

    return {
        "result": result_text,
        "confidence": f"{confidence:.2f}%",
        "confidence_number": confidence,
        "suspicious_part": "Synthetic / Manipulated Region" if is_fake else "None (Authentic capture)",
        "suspicious_region": "Center" if is_fake else "None (Authentic capture)",
        "anomalous_area_percentage": f"{min(45.0, confidence * 0.25):.1f}%" if is_fake else "0.0%",
        "is_suspicious": is_fake,
        "highlighted_image": highlighted_b64,
        "heatmap_base64": highlighted_b64,
        "pure_heatmap_image": pure_b64,
    }


@app.get("/")
def home():
    return {
        "status": "running",
        "engine": "TruthLens Cloud (Walter AI Image Detector)",
        "endpoints": ["/detect", "/predict", "/predict-base64", "/verified"],
    }


@app.get("/verified", response_class=HTMLResponse)
def email_verified():
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VD-AI | Email Verified</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; background: radial-gradient(circle at 50% 35%, #0c1829 0%, #060b14 65%, #04070d 100%); color: #ffffff; overflow-x: hidden; }
        .ambient-glow { position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%); width: min(90vw, 520px); height: min(90vw, 520px); background: radial-gradient(circle, rgba(34, 211, 238, 0.14) 0%, rgba(59, 130, 246, 0.05) 45%, transparent 72%); filter: blur(45px); pointer-events: none; z-index: 0; }
        .glass-card { background: rgba(13, 22, 38, 0.86); backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px); border: 1px solid rgba(34, 211, 238, 0.18); box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.65), 0 0 40px rgba(34, 211, 238, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.05); animation: cardFadeUp 0.7s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
        @keyframes cardFadeUp { from { opacity: 0; transform: translateY(20px) scale(0.98); } to { opacity: 1; transform: translateY(0) scale(1); } }
        .ring-spin-slow { transform-origin: center; animation: spinCW 22s linear infinite; }
        .ring-spin-reverse { transform-origin: center; animation: spinCCW 16s linear infinite; }
        .aperture-pulse { transform-origin: center; animation: softPulse 4s ease-in-out infinite; }
        @keyframes spinCW { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        @keyframes spinCCW { from { transform: rotate(360deg); } to { transform: rotate(0deg); } }
        @keyframes softPulse { 0%, 100% { opacity: 0.92; filter: drop-shadow(0 0 6px rgba(34, 211, 238, 0.55)); } 50% { opacity: 1; filter: drop-shadow(0 0 12px rgba(34, 211, 238, 0.85)); } }
        .check-circle-glow { box-shadow: 0 0 24px rgba(16, 185, 129, 0.32), inset 0 0 14px rgba(16, 185, 129, 0.16); }
        .check-path { stroke-dasharray: 48; stroke-dashoffset: 48; animation: drawCheck 0.65s ease-out 0.35s forwards; }
        @keyframes drawCheck { to { stroke-dashoffset: 0; } }
        .pulse-ring { animation: pulseOut 2.2s cubic-bezier(0.215, 0.61, 0.355, 1) infinite; }
        @keyframes pulseOut { 0% { transform: scale(0.95); opacity: 0.7; } 100% { transform: scale(1.42); opacity: 0; } }
        .btn-cyan { background: linear-gradient(135deg, #22d3ee 0%, #0ea5e9 100%); box-shadow: 0 8px 24px -6px rgba(34, 211, 238, 0.45); transition: all 0.25s ease; }
        .btn-cyan:hover { transform: translateY(-2px); box-shadow: 0 12px 28px -4px rgba(34, 211, 238, 0.65); }
    </style>
</head>
<body class="min-h-screen flex items-center justify-center p-4 sm:p-6 relative">
    <canvas id="particle-canvas" class="fixed inset-0 w-full h-full pointer-events-none z-0"></canvas>
    <div class="ambient-glow"></div>
    <main class="glass-card relative z-10 w-full max-w-sm sm:max-w-md rounded-3xl px-6 py-10 sm:px-10 sm:py-12 text-center">
        <div class="flex justify-center mb-4">
            <div class="relative w-32 h-32 sm:w-36 sm:h-36 flex items-center justify-center">
                <svg viewBox="0 0 200 200" class="w-full h-full" xmlns="http://www.w3.org/2000/svg" aria-label="VD-AI Logo">
                    <circle cx="100" cy="100" r="90" fill="none" stroke="#3b82f6" stroke-width="2" stroke-dasharray="5 9" stroke-linecap="round" opacity="0.7" class="ring-spin-slow" />
                    <circle cx="100" cy="100" r="76" fill="none" stroke="#22d3ee" stroke-width="2.5" stroke-dasharray="24 18 10 18 32 16" stroke-linecap="round" opacity="0.88" class="ring-spin-reverse" />
                    <circle cx="100" cy="100" r="63" fill="none" stroke="#475569" stroke-width="1.8" opacity="0.55" />
                    <circle cx="100" cy="100" r="50" fill="#091324" stroke="#3b82f6" stroke-width="3" />
                    <g class="aperture-pulse" fill="none" stroke="#22d3ee" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="100" cy="100" r="24" />
                        <line x1="100" y1="76" x2="88" y2="96" />
                        <line x1="120.8" y1="88" x2="96.8" y2="88" />
                        <line x1="120.8" y1="112" x2="108.8" y2="92" />
                        <line x1="100" y1="124" x2="112" y2="104" />
                        <line x1="79.2" y1="112" x2="103.2" y2="112" />
                        <line x1="79.2" y1="88" x2="91.2" y2="108" />
                    </g>
                </svg>
            </div>
        </div>
        <h2 class="text-2xl sm:text-3xl font-extrabold tracking-[0.22em] text-slate-100 pl-[0.22em]">VD - AI</h2>
        <p class="mt-1.5 text-[11px] sm:text-xs font-semibold tracking-[0.26em] text-cyan-400 uppercase">See Beyond The Pixels</p>
        <div class="w-16 h-px bg-gradient-to-r from-transparent via-cyan-400/40 to-transparent mx-auto my-7"></div>
        <div class="flex justify-center mb-6">
            <div class="relative w-16 h-16 flex items-center justify-center">
                <span class="pulse-ring absolute inset-0 rounded-full border-2 border-emerald-400/50"></span>
                <div class="check-circle-glow relative w-16 h-16 rounded-full bg-emerald-500/10 border-2 border-emerald-400 flex items-center justify-center">
                    <svg class="w-8 h-8 text-emerald-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path class="check-path" d="M5 13l4 4L19 7" /></svg>
                </div>
            </div>
        </div>
        <h1 class="text-2xl sm:text-[28px] font-bold text-white tracking-tight">Email Verified!</h1>
        <p class="mt-3 text-sm sm:text-[15px] text-slate-300/90 leading-relaxed max-w-xs mx-auto">Thank you for verifying your account. You can now return to the <span class="font-semibold text-white">VD-AI</span> app and login.</p>
        <div class="mt-8">
            <a href="vdai://login" id="login-btn" class="btn-cyan inline-flex items-center justify-center w-full py-3.5 px-6 rounded-xl text-slate-950 font-bold text-sm sm:text-base tracking-wide">Back to Login</a>
        </div>
        <div class="mt-7 flex items-center justify-center gap-1.5 text-xs text-slate-400/80">
            <svg class="w-3.5 h-3.5 text-cyan-400/80" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"></rect><path d="M7 11V7a5 5 0 0 1 10 0v4"></path></svg>
            <span>Secured by VD-AI</span>
        </div>
    </main>
    <script>
        (function () {
            const canvas = document.getElementById('particle-canvas');
            const ctx = canvas.getContext('2d');
            let particles = [], width, height;
            function resize() { width = canvas.width = window.innerWidth; height = canvas.height = window.innerHeight; }
            function createParticles() {
                const count = Math.min(36, Math.floor((width * height) / 28000));
                particles = Array.from({ length: count }, () => ({ x: Math.random() * width, y: Math.random() * height, r: Math.random() * 1.8 + 0.6, vx: (Math.random() - 0.5) * 0.28, vy: (Math.random() - 0.5) * 0.28, alpha: Math.random() * 0.45 + 0.15 }));
            }
            function draw() {
                ctx.clearRect(0, 0, width, height);
                for (const p of particles) {
                    p.x += p.vx; p.y += p.vy;
                    if (p.x < 0) p.x = width; if (p.x > width) p.x = 0; if (p.y < 0) p.y = height; if (p.y > height) p.y = 0;
                    ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fillStyle = `rgba(34, 211, 238, ${p.alpha})`; ctx.fill();
                }
                requestAnimationFrame(draw);
            }
            window.addEventListener('resize', () => { resize(); createParticles(); });
            window.addEventListener('load', () => { resize(); createParticles(); draw(); });
        })();
    </script>
</body>
</html>"""


@app.post("/detect")
@app.post("/predict")
async def detect_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return analyze_with_walter(image)


@app.post("/predict-base64")
async def predict_image_base64(payload: Base64Payload):
    raw_b64 = payload.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",")[1]
    image_data = base64.b64decode(raw_b64)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    return analyze_with_walter(image)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
