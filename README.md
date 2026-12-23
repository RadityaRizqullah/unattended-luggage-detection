# Unattended Luggage Detection System

A modular, configuration-driven computer vision system for detecting **unattended luggage** in airport CCTV images and videos, built with **Ultralytics YOLO / RT-DETR**, **OmegaConf**, and **Streamlit**.

Dataset: [`simuletic/airport-cctv-unattended-luggage-dataset`](https://www.kaggle.com/datasets/simuletic/airport-cctv-unattended-luggage-dataset/data)  
Classes: `person` (0), `luggage` (1), `unattended_luggage` (2)

---

## Project Structure

```text
unattended-luggage-detection/
├── configs/
│   ├── default.yaml                     # Master configuration (paths, model, training, eval, inference, tracking, UI)
│   └── experiments/
│       ├── yolo11n_fast.yaml            # Lightweight preset (tuned for 4GB VRAM GPUs)
│       ├── yolo11s_accurate.yaml        # Higher-capacity YOLO11s preset
│       └── rtdetr_l.yaml                # RT-DETR-L transformer detector preset
├── src/luggage_detector/
│   ├── config.py                        # Config loading, merging, CLI overrides, validation, snapshot saving
│   ├── data/
│   │   ├── download.py                  # Kaggle dataset download via kagglehub
│   │   └── prepare.py                   # YOLO/COCO detection, deterministic split, dataset.yaml generation
│   ├── training/
│   │   └── trainer.py                   # Config-driven Ultralytics trainer + artifact & curve logging
│   ├── evaluation/
│   │   ├── evaluator.py                 # mAP@50, mAP@50-95, Precision, Recall, F1 + per-class metrics
│   │   └── visualizer.py                # Training loss/mAP curves & per-class metric bar charts
│   ├── inference/
│   │   ├── predictor.py                 # Image & video inference with color-coded bounding boxes
│   │   └── tracker.py                   # ByteTrack temporal persistence filter for video alerts
│   └── utils/
│       ├── logging.py                   # Structured console/file logging
│       └── reproducibility.py           # Seed & deterministic flag setup
├── app/
│   └── streamlit_app.py                 # Interactive web UI for image/video testing & experiment visualization
├── scripts/
│   ├── prepare_data.py                  # Download & prepare dataset
│   ├── train.py                         # Train model
│   ├── evaluate.py                      # Evaluate model
│   └── predict.py                       # Run CLI inference on image or video
└── tests/                               # Unit and end-to-end smoke tests
```

---

## 1. Setup

Create and activate the virtual environment (using `uv` or `venv`):

```powershell
# Using uv (recommended)
uv venv .venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[dev]"
```

Or with standard `pip`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Kaggle Credentials

To download the dataset automatically, place your Kaggle API token at:
- Windows: `%USERPROFILE%\.kaggle\kaggle.json`
- Linux/macOS: `~/.kaggle/kaggle.json`

Or set `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.  
Alternatively, manually download and extract the dataset into `data/raw/` and run `prepare_data.py --skip-download`.

---

## 2. Prepare Dataset

```powershell
python scripts/prepare_data.py
```

If you placed files manually in `data/raw/`:

```powershell
python scripts/prepare_data.py --skip-download
```

This creates deterministic `train/`, `val/`, and `test/` splits under `data/processed/`, generates `data/processed/dataset.yaml`, and writes `data/processed/dataset_summary.json`.

---

## 3. Train & Experiment (Zero Code Changes)

Run the default baseline (`configs/default.yaml`):

```powershell
python scripts/train.py
```

Run a preset experiment config:

```powershell
python scripts/train.py --config configs/experiments/yolo11n_fast.yaml
python scripts/train.py --config configs/experiments/yolo11s_accurate.yaml
python scripts/train.py --config configs/experiments/rtdetr_l.yaml
```

Override any hyperparameter from the CLI without editing any files:

```powershell
python scripts/train.py --config configs/experiments/yolo11n_fast.yaml --override training.epochs=40 training.batch_size=8 training.imgsz=640 experiment.name=yolo11n_custom
```

Each run saves under `runs/<experiment.name>/`:
- `weights/best.pt` and `weights/last.pt`
- `config_snapshot.yaml` (exact resolved config for reproducibility)
- `results.csv` and `training_curves.png`
- `train_summary.json`

---

## 4. Evaluate

```powershell
python scripts/evaluate.py --config configs/experiments/yolo11n_fast.yaml
```

Evaluate on the `test` split or specific weights:

```powershell
python scripts/evaluate.py --config configs/experiments/yolo11n_fast.yaml --weights runs/yolo11n_fast/weights/best.pt --override evaluation.split=test
```

Outputs are saved to `runs/<experiment.name>/eval/`:
- `eval_metrics_<split>.json` (mAP@50, mAP@50-95, Precision, Recall, F1, and per-class breakdown)
- `eval_per_class_<split>.png`
- Ultralytics confusion matrix, PR curve, and F1 curve plots

---

## 5. Evaluation Results

Evaluated on the `val` split (30 images, 813 instances):

### Overall Comparison

| Experiment | Config | mAP@50 | mAP@50-95 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `yolo11n_fast` | `configs/experiments/yolo11n_fast.yaml` | 0.8215 | 0.6459 | 0.8868 | 0.8247 | 0.8546 |
| `yolo11s_accurate` | `configs/experiments/yolo11s_accurate.yaml` | 0.8814 | 0.7457 | 0.9169 | 0.8546 | 0.8846 |

### Per-Class Breakdown (`yolo11n_fast`)

| Class | Images | Instances | AP@50 | AP@50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `person` | 29 | 591 | 0.9117 | 0.7076 | 0.9398 | 0.8985 |
| `luggage` | 29 | 202 | 0.6509 | 0.4668 | 0.8634 | 0.6256 |
| `unattended_luggage` | 18 | 20 | 0.9020 | 0.7633 | 0.8572 | 0.9500 |

### Per-Class Breakdown (`yolo11s_accurate`)

| Class | Images | Instances | AP@50 | AP@50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `person` | 29 | 591 | 0.9664 | 0.8008 | 0.9772 | 0.9415 |
| `luggage` | 29 | 202 | 0.6896 | 0.5450 | 0.8830 | 0.6722 |
| `unattended_luggage` | 18 | 20 | 0.9881 | 0.8912 | 0.8906 | 0.9500 |

---

## 6. Run the Frontend (Streamlit)

```powershell
streamlit run app/streamlit_app.py
```

In the web UI you can:
- Switch between experiment configs and trained `.pt` weights
- Adjust **Confidence**, **IoU**, and **Image Size** sliders live
- Upload **images** for side-by-side detection & alert banners
- Upload **videos** with optional **ByteTrack temporal persistence filtering** (`min_persistence_frames` / `min_persistence_seconds`) and download the annotated `.mp4`
- View **training curves**, **evaluation metrics**, and **config snapshots**

### CLI Inference

```powershell
python scripts/predict.py --source path/to/image.jpg --config configs/experiments/yolo11n_fast.yaml
python scripts/predict.py --source path/to/cctv.mp4 --config configs/experiments/yolo11n_fast.yaml --override tracking.enabled=true
```

---

## 7. Run Tests

```powershell
pytest
```
