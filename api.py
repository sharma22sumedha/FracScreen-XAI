import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

EFFNET_WEIGHTS = MODELS_DIR / "efficientnet_b0_best.pt"
RESNET_WEIGHTS = MODELS_DIR / "resnet50_best.pt"
YOLO_WEIGHTS = MODELS_DIR / "yolo_best.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------
# Tunable settings
# ----------------------------------------------------------------------------
YOLO_CONF = 0.10                 # low threshold; weak fracture detections are common
YOLO_IMGSZ_FALLBACK = 640        # used if the weights don't store their training size

GLARE_PIXEL_THRESHOLD = 240      # gray value treated as blown-out highlight
GLARE_SUPPRESS_RATIO = 0.005     # >0.5% saturated pixels -> inpaint glare
GLARE_WARN_RATIO = 0.02          # >2% saturated pixels  -> quality warning + inconclusive

MODEL_DISAGREEMENT_LIMIT = 0.40  # |p_resnet - p_effnet| above this -> inconclusive
DECISION_THRESHOLD = 0.50        # replace with a value picked on your validation set

# Set True ONLY if your classifiers were trained with square padding.
# If training used a plain Resize((224, 224)), keep False so inference matches training.
USE_PAD_TO_SQUARE = False

# The frontend reads all four heatmaps. Keep True unless you change the frontend.
COMPUTE_ALL_CAMS = True

app = FastAPI(title="OsteoVision AI Backend", version="3.2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model", "net"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        return ckpt
    raise ValueError("Unsupported checkpoint format")


def clean_key(key: str) -> str:
    for prefix in ("module.", "model.", "backbone."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def load_classifier(arch: str, weight_path: Path) -> Tuple[nn.Module, int]:
    if not weight_path.exists():
        raise FileNotFoundError(f"Model weight file not found: {weight_path}")

    try:
        ckpt = torch.load(weight_path, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(weight_path, map_location=DEVICE)

    if isinstance(ckpt, nn.Module):
        ckpt.to(DEVICE).eval()
        return ckpt, 2

    state_dict = extract_state_dict(ckpt)
    clean_sd = {clean_key(k): v for k, v in state_dict.items()}

    out_features = 2
    for k, v in clean_sd.items():
        if k.endswith(("fc.weight", "classifier.1.weight", "classifier.weight")) and v.ndim == 2:
            out_features = v.shape[0]
            break

    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, out_features)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, out_features)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    if missing:
        print(f"[OsteoVision][Warning] {arch} missing keys: {missing[:5]}")
    if unexpected:
        print(f"[OsteoVision][Warning] {arch} unexpected keys: {unexpected[:5]}")

    model.to(DEVICE).eval()
    return model, out_features


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def load_image(raw_bytes: bytes) -> Image.Image:
    """Open image, apply EXIF rotation (phone photos), convert to RGB."""
    pil = Image.open(io.BytesIO(raw_bytes))
    pil = ImageOps.exif_transpose(pil)
    return pil.convert("RGB")


def glare_ratio(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float((gray >= GLARE_PIXEL_THRESHOLD + 5).mean())


def suppress_glare(img_rgb: np.ndarray) -> np.ndarray:
    """Inpaint blown-out highlights so they are not read as fracture lines."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray >= GLARE_PIXEL_THRESHOLD).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return cv2.inpaint(img_rgb, mask, 5, cv2.INPAINT_TELEA)


def apply_clahe_rgb(img_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def pad_to_square(pil: Image.Image, fill: int = 0) -> Image.Image:
    w, h = pil.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (fill, fill, fill))
    canvas.paste(pil, ((s - w) // 2, (s - h) // 2))
    return canvas


def numpy_bgr_to_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")


def prob_from_logits(logits: torch.Tensor, num_classes: int) -> float:
    if num_classes == 1:
        return float(torch.sigmoid(logits.view(-1))[0].item())
    probs = torch.softmax(logits, dim=1)
    return float(probs[0, 1].item())


def generate_cam_b64(
    extractor,
    x_tensor: torch.Tensor,
    num_classes: int,
    orig_w: int,
    orig_h: int,
    padded: bool = False,
) -> str:
    target_idx = 0 if num_classes == 1 else 1
    grayscale_cam = extractor(
        input_tensor=x_tensor,
        targets=[ClassifierOutputTarget(target_idx)],
    )[0]

    if padded:
        # CAM was computed on a padded square; resize to the square, then crop the padding off
        s = max(orig_w, orig_h)
        cam_sq = cv2.resize(grayscale_cam, (s, s), interpolation=cv2.INTER_CUBIC)
        x0 = (s - orig_w) // 2
        y0 = (s - orig_h) // 2
        cam_resized = cam_sq[y0:y0 + orig_h, x0:x0 + orig_w]
    else:
        cam_resized = cv2.resize(grayscale_cam, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    return numpy_bgr_to_b64(heatmap_bgr)


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ----------------------------------------------------------------------------
# Load models
# ----------------------------------------------------------------------------
print(f"[OsteoVision] Loading models on {DEVICE}...")
resnet_model, resnet_classes = load_classifier("resnet50", RESNET_WEIGHTS)
effnet_model, effnet_classes = load_classifier("efficientnet_b0", EFFNET_WEIGHTS)
yolo_model = YOLO(str(YOLO_WEIGHTS))


def _resolve_yolo_imgsz() -> int:
    try:
        sz = yolo_model.overrides.get("imgsz", YOLO_IMGSZ_FALLBACK)
        if isinstance(sz, (list, tuple)):
            sz = max(sz)
        return int(sz)
    except Exception:
        return YOLO_IMGSZ_FALLBACK


YOLO_IMGSZ = _resolve_yolo_imgsz()
print(f"[OsteoVision] YOLO task={yolo_model.task} imgsz={YOLO_IMGSZ} names={yolo_model.names}")

CAM_EXTRACTORS = {
    "effnet_gradcam++": GradCAMPlusPlus(model=effnet_model, target_layers=[effnet_model.features[-1]]),
    "effnet_gradcam": GradCAM(model=effnet_model, target_layers=[effnet_model.features[-1]]),
    "resnet_gradcam++": GradCAMPlusPlus(model=resnet_model, target_layers=[resnet_model.layer4[-1]]),
    "resnet_gradcam": GradCAM(model=resnet_model, target_layers=[resnet_model.layer4[-1]]),
}
print("[OsteoVision] All models ready.")


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health():
    return {
        "status": "online",
        "device": str(DEVICE),
        "yolo_imgsz": YOLO_IMGSZ,
        "yolo_classes": {int(k): v for k, v in dict(yolo_model.names).items()},
        "models": {
            "resnet50": RESNET_WEIGHTS.exists(),
            "efficientnet_b0": EFFNET_WEIGHTS.exists(),
            "yolov8": YOLO_WEIGHTS.exists(),
        },
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    region: str = Form("Unspecified"),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    try:
        pil_orig = load_image(raw_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image")

    orig_w, orig_h = pil_orig.size
    img_rgb = np.array(pil_orig)

    # ---- Quality check and glare suppression (before CLAHE) -----------------
    g_ratio = glare_ratio(img_rgb)
    glare_suppressed = g_ratio > GLARE_SUPPRESS_RATIO
    img_proc = suppress_glare(img_rgb) if glare_suppressed else img_rgb

    quality_warning: Optional[str] = None
    if g_ratio > GLARE_WARN_RATIO:
        quality_warning = (
            "Strong glare detected (likely a photo of a screen or film). "
            "Upload the original X-ray file or retake the photo without reflections."
        )

    # ---- Classifier input ----------------------------------------------------
    clahe_rgb = apply_clahe_rgb(img_proc)
    pil_clahe = Image.fromarray(clahe_rgb)
    if USE_PAD_TO_SQUARE:
        pil_clahe = pad_to_square(pil_clahe)

    x_orig = EVAL_TRANSFORM(pil_clahe).unsqueeze(0).to(DEVICE)
    x_flip = EVAL_TRANSFORM(pil_clahe.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        p_resnet = 0.5 * (
            prob_from_logits(resnet_model(x_orig), resnet_classes)
            + prob_from_logits(resnet_model(x_flip), resnet_classes)
        )
        p_effnet = 0.5 * (
            prob_from_logits(effnet_model(x_orig), effnet_classes)
            + prob_from_logits(effnet_model(x_flip), effnet_classes)
        )

    p_ensemble_tta = 0.45 * p_resnet + 0.55 * p_effnet
    disagreement = abs(p_resnet - p_effnet)

    # ---- Grad-CAM heatmaps ----------------------------------------------------
    cam_specs = {
        "effnet_gradcam++": (CAM_EXTRACTORS["effnet_gradcam++"], effnet_classes),
        "effnet_gradcam": (CAM_EXTRACTORS["effnet_gradcam"], effnet_classes),
        "resnet_gradcam++": (CAM_EXTRACTORS["resnet_gradcam++"], resnet_classes),
        "resnet_gradcam": (CAM_EXTRACTORS["resnet_gradcam"], resnet_classes),
    }
    if not COMPUTE_ALL_CAMS:
        cam_specs = {"effnet_gradcam++": cam_specs["effnet_gradcam++"]}

    heatmaps = {
        name: generate_cam_b64(ext, x_orig, n_cls, orig_w, orig_h, padded=USE_PAD_TO_SQUARE)
        for name, (ext, n_cls) in cam_specs.items()
    }

    # ---- YOLO detection -------------------------------------------------------
    # Ultralytics expects numpy arrays in BGR order.
    yolo_bgr = cv2.cvtColor(img_proc, cv2.COLOR_RGB2BGR)
    yolo_results = yolo_model.predict(
        source=yolo_bgr, conf=YOLO_CONF, imgsz=YOLO_IMGSZ, verbose=False
    )[0]

    n_boxes = len(yolo_results.boxes) if yolo_results.boxes is not None else 0
    print(
        f"[YOLO] file={file.filename} region={region} size={orig_w}x{orig_h} "
        f"glare={g_ratio:.4f} boxes={n_boxes} "
        f"confs={[round(c, 3) for c in yolo_results.boxes.conf.tolist()] if n_boxes else []}"
    )

    boxes: List[Dict[str, Any]] = []
    max_yolo_conf = 0.0

    if n_boxes > 0:
        for box in yolo_results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            label = str(yolo_results.names.get(cls_id, "Fracture")).capitalize()
            max_yolo_conf = max(max_yolo_conf, conf)
            boxes.append({
                "x": round(x1 / orig_w, 5),
                "y": round(y1 / orig_h, 5),
                "w": round((x2 - x1) / orig_w, 5),
                "h": round((y2 - y1) / orig_h, 5),
                "conf": round(conf, 4),
                "label": label,
            })

    # ---- Fusion ---------------------------------------------------------------
    # A missing YOLO detection must NOT lower the classifier score.
    if max_yolo_conf > 0:
        fused_score = 0.65 * p_ensemble_tta + 0.35 * max_yolo_conf
    else:
        fused_score = p_ensemble_tta

    # ---- Verdict --------------------------------------------------------------
    reasons: List[str] = []
    if disagreement > MODEL_DISAGREEMENT_LIMIT:
        reasons.append(
            f"ResNet and EfficientNet strongly disagree ({p_resnet:.0%} vs {p_effnet:.0%})."
        )
    if g_ratio > GLARE_WARN_RATIO:
        reasons.append("Image has strong glare/reflections.")

    if reasons:
        verdict = "inconclusive"
    else:
        verdict = "fracture" if fused_score >= DECISION_THRESHOLD else "normal"

    raw_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    return {
        "filename": file.filename or "Uploaded_XRay.png",
        "region": region,
        "width": orig_w,
        "height": orig_h,
        "resolution": f"{orig_w} × {orig_h} px",
        "fracture_detected": bool(fused_score >= DECISION_THRESHOLD),
        "verdict": verdict,                       # "fracture" | "normal" | "inconclusive"
        "verdict_reasons": reasons,
        "quality_warning": quality_warning,
        "quality": {
            "glare_ratio": round(g_ratio, 5),
            "glare_suppressed": glare_suppressed,
            "model_disagreement": round(disagreement, 4),
        },
        "raw_image_b64": numpy_bgr_to_b64(raw_bgr),
        "heatmaps": heatmaps,
        "boxes": boxes,
        "scores": {
            "resnet": round(p_resnet, 4),
            "effnet": round(p_effnet, 4),
            "tta": round(p_ensemble_tta, 4),
            "yolo": round(max_yolo_conf, 4),
            "fused": round(fused_score, 4),
        },
    }