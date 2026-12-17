"""
Standalone YOLO check.  Run from the fracture_app folder:

    python diag_yolo.py path\to\foot_image.jpeg
    python diag_yolo.py path\to\foot_image.jpeg path\to\image_from_your_training_set.png

Pass a second image from YOUR training/validation set to prove the weights work at all.
"""
import sys
from ultralytics import YOLO

WEIGHTS = "models/yolo_best.pt"

m = YOLO(WEIGHTS)
print("=" * 60)
print("task      :", m.task)
print("class names:", m.names)
ov = m.overrides
print("trained imgsz:", ov.get("imgsz"))
print("trained data :", ov.get("data"))
print("trained model:", ov.get("model"))
print("=" * 60)

if len(sys.argv) < 2:
    sys.exit("Give at least one image path.")

for path in sys.argv[1:]:
    print(f"\nIMAGE: {path}")
    for imgsz in (320, 640, 1024, 1280):
        r = m.predict(source=path, conf=0.001, imgsz=imgsz, verbose=False)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        if n:
            top = sorted(r.boxes.conf.tolist(), reverse=True)[:5]
            print(f"  imgsz={imgsz:<5} boxes@0.001 = {n:<4} top confs = {[round(c, 3) for c in top]}")
        else:
            print(f"  imgsz={imgsz:<5} boxes@0.001 = 0")
    r = m.predict(source=path, conf=0.001, imgsz=640, verbose=False)[0]
    r.save(filename="diag_out_" + path.replace("\\", "_").replace("/", "_").replace(":", "") + ".jpg")
print("\nSaved annotated images as diag_out_*.jpg")