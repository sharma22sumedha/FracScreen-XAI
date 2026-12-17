# FracScreen-XAI

**Bone fracture screening and localization on X-rays** · Python · PyTorch · YOLOv8 · Streamlit · FastAPI

FracScreen-XAI lets you compare three views of the same radiograph. ResNet50 and EfficientNet-B0 score the image, YOLOv8 draws boxes around suspected fractures, and Grad-CAM or Grad-CAM++ highlights regions that influenced each classifier.

A useful case to explore is a high classifier score with no detection box. Switch between the original image and the heatmaps, compare the two classifiers, and inspect how the missing box changes the final score.

> **Research prototype only.** Use de-identified images. Scores are uncalibrated model outputs. Neither a heatmap nor a detection box confirms a fracture.

## Inference pipeline

The diagram follows the FastAPI implementation in [api.py](api.py). The detector receives the original RGB image. Contrast enhancement applies to the classifier branch.

```mermaid
flowchart TD
    A["X-ray"] --> B["CLAHE contrast enhancement"]
    A --> C["YOLOv8"]
    B --> D["224 × 224 image and horizontal flip"]
    D --> E["ResNet50"]
    D --> F["EfficientNet-B0"]
    E --> G["Weighted classifier score"]
    F --> G
    E --> H["Grad-CAM / Grad-CAM++"]
    F --> H
    C --> I["Boxes and peak confidence"]
    G --> J["Score fusion"]
    I --> J
    J --> K["Review screen"]
    H --> K
    I --> K
```

### How the API combines predictions

Each classifier averages its scores for the original and flipped views. The ensemble score **C** gives ResNet50 a weight of 45% and EfficientNet-B0 a weight of 55%. The detector uses a confidence threshold of 0.25.

| Detector output | Final score |
| --- | --- |
| At least one retained box | 0.65 × C + 0.35 × highest box confidence |
| No retained boxes | 0.85 × C |

The API flags scores of **0.50 or higher**. For example, a classifier score of 0.56 falls to 0.476 without a box. With a box confidence of 0.80, the same classifier score produces 0.644. These values illustrate the calculation.

## Run locally

Clone the repository and create a virtual environment. These commands use Windows PowerShell.

```powershell
git clone https://github.com/sharma22sumedha/FracScreen-XAI.git
cd FracScreen-XAI
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements_app.txt
```

Check that the three checkpoints are present in `models/` before launching.

| Checkpoint | Role |
| --- | --- |
| `resnet50_best.pt` | Image classification |
| `efficientnet_b0_best.pt` | Image classification |
| `yolo_best.pt` | Fracture localization |

### Option 1 · Streamlit

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501), select a PNG or JPEG radiograph and use the sidebar to adjust fusion and localization settings. Compare Grad-CAM with Grad-CAM++ on the same image.

### Option 2 · FastAPI and the browser viewer

```powershell
.\venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart
.\venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open the [viewer](http://127.0.0.1:8000/) to review scans side by side. Check [server health](http://127.0.0.1:8000/health) or use the [interactive API docs](http://127.0.0.1:8000/docs) to test `POST /predict` with a required image field named `file` and an optional `region` field.

## Evaluate on FracAtlas

[The evaluation script](evaluate_research.py) groups visually similar images using perceptual hashes and assigns groups to five stratified folds. Each run evaluates one selected fold. The dataset must be supplied separately with `dataset.csv`, the image folders and, for localization analysis, `Annotations/YOLO/` labels.

```powershell
.\venv\Scripts\python.exe -m pip install pandas scipy scikit-learn tqdm
.\venv\Scripts\python.exe evaluate_research.py --data_dir "D:\FracAtlas" --weights_dir models --out_dir paper_results --eval_fold 0
```

Replace the dataset path with your local FracAtlas directory.

| Output in `paper_results/` | What to inspect |
| --- | --- |
| `fracatlas_grouped_5fold_splits.csv` | Group and fold assignments |
| `test_predictions_detailed.csv` | Individual predictions and errors |
| `table1_ablation_metrics.csv` | Differences between classifiers, augmentation and fusion |
| `table2_subgroup_shortcut_analysis.csv` | Performance across image subgroups |

### Interpreting results

The [browser dashboard](static/index.html) includes hardcoded benchmark figures. This README makes no performance claim based on those figures.

Before reporting held-out results, verify that the evaluated images and related groups were excluded when training every checkpoint. Generating folds after training cannot establish that separation. Record the checkpoint versions, preprocessing, threshold and fusion settings alongside each result. The evaluation script defaults to a threshold of 0.27 and a fusion weight of 0.80, so its results cannot be directly attributed to the API configuration above.

## Author

[Sumedha Sharma](https://github.com/sharma22sumedha) · B.Tech, Computer Science and Engineering (AI & Data Science) · Government Hydro Engineering College, Bilaspur, Himachal Pradesh
