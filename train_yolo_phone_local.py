"""
Fine-tune the fracture YOLO so it survives phone photos (glare, blur, JPEG, color cast)
and learns from normal X-rays as negatives.

LOCAL (Windows / VS Code) version. Run from the fracture_app folder:
    python train_yolo_phone_local.py

Edit the CONFIG block first. A NVIDIA GPU is strongly recommended: on CPU the
script runs but is very slow (see the warning it prints).
Only brightness/quality augmentations are applied offline, so YOLO labels stay valid.
Geometry (scale, small rotation/perspective, flip) is handled by Ultralytics during training.
"""
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

# =============================== CONFIG ======================================
# EDIT THESE PATHS. Your original yaml pointed to /content/... (Colab), so you need the
# YOLO-format dataset (images/ + labels/ folders and a yaml) somewhere on this PC.
DATA_YAML = r"D:\data\yolo_data\data_train.yaml"         # YOLO-format yaml on THIS PC
START_WEIGHTS = r"C:\Users\ASUS\Desktop\fracture_app\models\yolo_best.pt"
NORMAL_IMAGES_DIR = r"D:\data\FracAtlas\images\Non_fractured"   # check the exact folder name
OUT_DIR = r"D:\data\phone_dataset"                       # generated data goes here (needs disk space)
PROJECT_DIR = r"D:\data\runs_phone"

PHONE_COPIES_PER_IMAGE = 2     # phone-style copies per training image
NEG_RATIO = 1.0                # negatives per positive training image (1.0 = equal numbers)
IMGSZ = 960                    # same as your original training size
SEED = 0

import torch  # noqa: E402

HAS_GPU = torch.cuda.is_available()
if HAS_GPU:
    DEVICE = 0
    EPOCHS = 60
    BATCH = 8
else:
    DEVICE = "cpu"
    EPOCHS = 15      # CPU: keep it short; consider Colab instead
    BATCH = 2
    PHONE_COPIES_PER_IMAGE = 1
    NEG_RATIO = 0.5
    print("[WARNING] No CUDA GPU found. Training at imgsz=960 on CPU can take many hours or days.")
    print("          Consider running the Colab version, or lower IMGSZ to 640.")
# =============================================================================

random.seed(SEED)
np.random.seed(SEED)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------- phone-photo simulation ---------------------------
def add_glare(img, rng):
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    # soft round reflections
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        rx, ry = rng.integers(w // 20 + 1, w // 4 + 2), rng.integers(h // 20 + 1, h // 4 + 2)
        yy, xx = np.ogrid[:h, :w]
        blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        out += blob[..., None] * rng.uniform(120, 300)
    # thin bright streaks (screen / film reflections)
    for _ in range(rng.integers(0, 3)):
        streak = np.zeros((h, w), np.float32)
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        ang = rng.uniform(0, np.pi)
        length = int(rng.integers(h // 4 + 1, h))
        p2 = (int(p1[0] + np.cos(ang) * length), int(p1[1] + np.sin(ang) * length))
        cv2.line(streak, p1, p2, 1.0, int(rng.integers(2, max(3, w // 40))))
        streak = cv2.GaussianBlur(streak, (0, 0), rng.uniform(2, 8))
        out += streak[..., None] * rng.uniform(100, 250)
    return np.clip(out, 0, 255).astype(np.uint8)


def phone_style(img_bgr, rng=None):
    """Mimic a phone photo of a monitor / light box. Geometry is not changed."""
    rng = rng or np.random.default_rng()
    img = img_bgr.copy()

    # exposure / contrast / gamma
    alpha = rng.uniform(0.6, 1.3)
    beta = rng.uniform(-30, 30)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    gamma = rng.uniform(0.7, 1.5)
    lut = np.array([(i / 255.0) ** gamma * 255 for i in range(256)], np.uint8)
    img = cv2.LUT(img, lut)

    # color cast (screens are often bluish/warm)
    cast = rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    img = np.clip(img.astype(np.float32) * cast, 0, 255).astype(np.uint8)

    # glare (applied with 85% probability)
    if rng.random() < 0.85:
        img = add_glare(img, rng)

    # vignette
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    vig = 1 - rng.uniform(0.0, 0.35) * np.clip(d, 0, 1.4) ** 2
    img = np.clip(img.astype(np.float32) * vig[..., None], 0, 255).astype(np.uint8)

    # blur (focus / motion)
    if rng.random() < 0.6:
        k = int(rng.choice([3, 5, 7]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.25:
        k = int(rng.choice([5, 9]))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= max(kernel.sum(), 1e-6)
        img = cv2.filter2D(img, -1, kernel)

    # sensor noise
    noise = rng.normal(0, rng.uniform(1, 8), img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # JPEG compression (WhatsApp-style)
    q = int(rng.integers(30, 85))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


# --------------------------------- helpers ------------------------------------
def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def label_path_for(img_path):
    """YOLO convention: .../images/... -> .../labels/....txt"""
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def resolve_dir(base, rel):
    p = Path(rel)
    return p if p.is_absolute() else (Path(base) / p)


def make_split(src_images, src_labels_fn, out_root, split_name, copies, rng, neg_images=None, neg_ratio=0.0):
    img_out = Path(out_root) / "images" / split_name
    lab_out = Path(out_root) / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)

    n_pos = 0
    for p in src_images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        lp = src_labels_fn(p)
        label_text = lp.read_text() if lp.exists() else ""
        for c in range(copies):
            out = phone_style(img, rng)
            name = f"{p.stem}_ph{c}.jpg"
            cv2.imwrite(str(img_out / name), out)
            (lab_out / f"{p.stem}_ph{c}.txt").write_text(label_text)
            n_pos += 1

    n_neg = 0
    if neg_images:
        k = int(round(len(src_images) * neg_ratio))
        chosen = random.sample(list(neg_images), min(k, len(neg_images)))
        for p in chosen:
            img = cv2.imread(str(p))
            if img is None:
                continue
            # one clean negative and one phone-style negative; empty label file = background
            for tag, im in (("clean", img), ("ph", phone_style(img, rng))):
                name = f"neg_{p.stem}_{tag}.jpg"
                cv2.imwrite(str(img_out / name), im)
                (lab_out / f"neg_{p.stem}_{tag}.txt").write_text("")
                n_neg += 1
    print(f"[{split_name}] phone-style positives/copies: {n_pos} | negatives: {n_neg}")
    return img_out


# ---------------------------------- main --------------------------------------
def main():
    from ultralytics import YOLO

    rng = np.random.default_rng(SEED)
    cfg = yaml.safe_load(open(DATA_YAML))
    base = Path(cfg.get("path", Path(DATA_YAML).parent))

    def as_list(v):
        return v if isinstance(v, list) else [v]

    train_dirs = [resolve_dir(base, d) for d in as_list(cfg["train"])]
    val_dirs = [resolve_dir(base, d) for d in as_list(cfg["val"])]
    train_imgs = [p for d in train_dirs for p in list_images(d)]
    val_imgs = [p for d in val_dirs for p in list_images(d)]
    print(f"original train images: {len(train_imgs)} | val images: {len(val_imgs)}")

    normal_all = list_images(NORMAL_IMAGES_DIR) if Path(NORMAL_IMAGES_DIR).exists() else []
    print(f"normal images found: {len(normal_all)}")

    # Keep normal images used for validation separate from those used for training (no leakage).
    random.shuffle(normal_all)
    n_val_neg = int(len(normal_all) * 0.15)
    neg_val, neg_train = normal_all[:n_val_neg], normal_all[n_val_neg:]

    out_root = Path(OUT_DIR)
    if out_root.exists():
        shutil.rmtree(out_root)

    train_phone = make_split(train_imgs, label_path_for, out_root, "train_phone",
                             PHONE_COPIES_PER_IMAGE, rng, neg_train, NEG_RATIO)
    val_phone = make_split(val_imgs, label_path_for, out_root, "val_phone",
                           1, rng, neg_val, NEG_RATIO)

    # Training yaml: original clean data + phone-style data. Validation: clean + phone-style.
    # No "path" key: all entries are absolute, which works on Windows and Linux.
    train_cfg = {
        "train": [str(d) for d in train_dirs] + [str(train_phone)],
        "val": [str(d) for d in val_dirs] + [str(val_phone)],
        "names": cfg["names"],
    }
    phone_yaml = out_root / "data_phone.yaml"
    phone_yaml.write_text(yaml.safe_dump(train_cfg))

    model = YOLO(START_WEIGHTS)
    model.train(
        data=str(phone_yaml),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        patience=20,
        lr0=0.002,            # lower than from-scratch: we are fine-tuning
        optimizer="AdamW",
        seed=SEED,
        device=DEVICE,
        workers=2,            # Windows: keep low to avoid dataloader problems
        project=PROJECT_DIR,
        name="phone_robust",
        exist_ok=True,
        # geometry handled by Ultralytics
        degrees=5, translate=0.1, scale=0.4, shear=2, perspective=0.0005,
        fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10, mixup=0.0,
        # photometric (on top of the offline phone augmentation)
        hsv_h=0.0, hsv_s=0.2, hsv_v=0.4,
    )

    best = Path(PROJECT_DIR) / "phone_robust" / "weights" / "best.pt"
    print("\nTraining done. New weights:", best)
    print(r"Copy it to C:\Users\ASUS\Desktop\fracture_app\models\yolo_best_phone.pt and set YOLO_WEIGHTS in api.py.")

    # Evaluate on clean vs phone-style validation separately
    for name, vdirs in (("clean val", [str(d) for d in val_dirs]), ("phone val", [str(val_phone)])):
        tmp = out_root / f"eval_{name.replace(' ', '_')}.yaml"
        tmp.write_text(yaml.safe_dump({"train": vdirs, "val": vdirs, "names": cfg["names"]}))
        m = YOLO(str(best)).val(data=str(tmp), imgsz=IMGSZ, split="val", device=DEVICE, verbose=False)
        print(f"{name}: mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}  "
              f"precision={m.box.mp:.3f}  recall={m.box.mr:.3f}")


if __name__ == "__main__":
    main()