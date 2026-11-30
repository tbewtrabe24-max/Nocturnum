# Week 3 Part 3 Report — YOLOv8 Dataset Preparation and Training Configuration

**Date:** 2026-11-03  
**Part:** Week 3 Part 3 (YOLOv8 Dataset Preparation and Training Configuration)  
**Status:** Completed — Ready for User Review  

---

## 1. Executive Summary

Week 3 Part 3 prepared and verified two independent, production-grade YOLOv8 dataset configurations and training specifications without altering the underlying raw datasets:
1. **Roboflow CS:GO YOLOv8 Detector** ([`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml))
2. **Kaggle Valorant YOLOv8 Detector** ([`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml))

Both configurations point strictly to the leak-free, cleaned path lists generated in Part 2, completely eliminating cross-split near-duplicate contamination. Dataloader smoke tests were executed using Ultralytics' native `YOLODataset` and `build_dataloader` pipelines, successfully constructing batches of PyTorch tensors and transferring them to the **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`cuda:0`). 

**Zero training epochs were initiated and zero network downloads took place.**

---

## 2. Dataset Configuration Architecture

Both configurations are decoupled from raw source directory quirks and point to our repository-managed path lists under `data/derived/detection/`:

### 1. CS:GO Configuration (`configs/datasets/csgo.yaml`)
```yaml
path: C:/AI Projects/Nocturnum/data/derived/detection
train: csgo_train.txt
val: csgo_val.txt
test: csgo_test.txt
nc: 2
names:
  0: Head
  1: Target
```
- **Splits:** `train` = 330 images, `val` = 85 images, `test` = 53 images (total 468).
- **Leakage Status:** 0 exact duplicates, 0 cross-split near-duplicates ($\text{dHash} \le 2$).

### 2. Valorant Configuration (`configs/datasets/valorant.yaml`)
```yaml
path: C:/AI Projects/Nocturnum/data/derived/detection
train: valorant_train.txt
val: valorant_val.txt
test: valorant_test.txt
nc: 4
names:
  0: crosshair
  1: enemy
  2: enemyhead
  3: teammate
```
- **Splits:** `train` = 511 images, `val` = 52 images, `test` = 56 images (total 619).
- **Leakage Status:** 0 exact duplicates, 0 cross-split near-duplicates ($\text{dHash} \le 2$).

---

## 3. Dataloader Smoke Test Results

The standalone smoke test script ([`scripts/smoke_test_dataloaders.py`](file:///c:/AI%20Projects/Nocturnum/scripts/smoke_test_dataloaders.py)) verified batch creation and GPU transfer:

| Test Dimension | Roboflow CS:GO | Kaggle Valorant | Verification Notes |
|---|---|---|---|
| **Config Loading** | PASS (`check_det_dataset`) | PASS (`check_det_dataset`) | Validated via Ultralytics API |
| **Classes Verified** | `{0: 'Head', 1: 'Target'}` | `{0: 'crosshair', 1: 'enemy', 2: 'enemyhead', 3: 'teammate'}` | Exact match with audited ground truth |
| **Cleaned Train Count** | 330 images | 511 images | Scanned & cached by Ultralytics |
| **Cleaned Val Count** | 85 images | 52 images | Scanned & cached by Ultralytics |
| **Batch Tensor Shape** | `torch.Size([4, 3, 640, 640])` | `torch.Size([4, 3, 640, 640])` | Correct 4-image mini-batch tensor |
| **Batch Bounding Boxes** | `torch.Size([2, 4])` | `torch.Size([7, 4])` | Correctly formatted YOLO bounding box tensors |
| **GPU Tensor Transfer** | **PASS (`cuda:0`)** | **PASS (`cuda:0`)** | Transferred to RTX 3050 6GB VRAM |
| **Batch Load Latency** | 0.150s | 0.103s | Sub-second high-speed I/O |

---

## 4. Hardware Budgeting & Training Hyperparameters

Updated [`configs/detection.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/detection.yaml) with separate training profiles tailored for the **NVIDIA RTX 3050 6GB Laptop GPU** (6,144 MiB VRAM):

| Hyperparameter | CS:GO Profile | Valorant Profile | Rationale |
|---|---|---|---|
| **Model Checkpoint** | `data/derived/models/week3/yolov8n.pt` | `data/derived/models/week3/yolov8n.pt` | Verified local 6.25 MB baseline |
| **Image Size (`imgsz`)** | `640` | `640` *(proposing 960/1280 in D1)* | CS:GO native is 640x640; Valorant native is 1080p |
| **Batch Size (`batch`)** | `8` | `8` *(or 4 if `imgsz` $\ge 960$)* | Conservative start; leaves ~4.5 GB headroom |
| **Worker Threads** | `2` | `2` | Prevents Windows multiprocessing deadlocks |
| **Epochs / Patience** | `50` / `10` | `50` / `10` | Early stopping on validation loss |
| **Precision** | AMP (FP16 mixed) | AMP (FP16 mixed) | Half-precision Tensor Cores |
| **Seed** | `42` | `42` | Deterministic reproducibility |
| **Output Directory** | `data/derived/models/week3/csgo/` | `data/derived/models/week3/valorant/` | Completely separate runs and artifacts |

---

## 5. Files Created or Changed

| File | Status | Description |
|---|---|---|
| `configs/detection.yaml` | Updated | Added game-specific training sections, output directories, and wrapper YAML links |
| `configs/datasets/csgo.yaml` | Verified | YOLOv8 configuration pointing to `csgo_train.txt`, `csgo_val.txt`, `csgo_test.txt` |
| `configs/datasets/valorant.yaml` | Verified | YOLOv8 configuration pointing to `valorant_train.txt`, `valorant_val.txt`, `valorant_test.txt` |
| `scripts/smoke_test_dataloaders.py` | Created | Standalone dataloader and GPU tensor smoke testing script |
| `tests/test_week3_part03.py` | Created | Pytest test suite covering configs, dataloaders, weights hash, and raw data integrity |
| `reports/week3/part03_checklist.md` | Created | Part 3 verification checklist |
| `reports/week3/part03_report.md` | Created | This detailed report |
| `docs/PROGRESS.md` | Updated | Progress log updated |

---

## 6. Decisions Needed From You

| # | Topic | My Recommendation | Alternatives |
|---|---|---|---|
| **D1** | **Initial Training Settings Approval** | **Approve the proposed baseline settings** (`model: yolov8n.pt`, `epochs: 50`, `patience: 10`, `seed: 42`, `workers: 2`, `amp: true`, `batch: 8`). | Modify epochs, patience, or batch size. |
| **D2** | **Valorant Image Resolution (`imgsz`)** | Train CS:GO at `imgsz = 640`, `batch = 8` in Part 4. For Valorant in Part 5, test a 1-epoch smoke test at **`imgsz = 960` with `batch = 4`** to prevent small enemy heads (77.9% sub-8px at 640) from vanishing. If VRAM permits ($< 5\text{ GB}$), train at 960. | Keep Valorant strictly at standard `imgsz = 640` with `batch = 8`. |

---

## 7. Verification Commands

```powershell
# 1. Run the standalone dataloader smoke test
.\venv\Scripts\python.exe scripts/smoke_test_dataloaders.py

# 2. Run Part 3 unit tests
.\venv\Scripts\python.exe -m pytest tests/test_week3_part03.py -v

# 3. Run full project test suite (60 passed)
.\venv\Scripts\python.exe -m pytest -q
```

