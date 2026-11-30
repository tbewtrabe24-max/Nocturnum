# Week 3 Part 0 Report — Readiness, Environment, and Configuration

**Date:** 2026-11-03  
**Part:** Week 3 Part 0 (Readiness, Environment, and Configuration)  
**Status:** Completed — All Approved Setup Steps Executed  

---

## 1. Summary of Execution

Per your approvals and explicit directives for Decisions D1, D2, and D3:

1. **PyTorch + CUDA Installation (D1):**
   - Installed `torch` and `torchvision` first using the official Windows + Python 3.13 CUDA 12.6 wheel index (`--index-url https://download.pytorch.org/whl/cu126`) before installing Ultralytics to prevent pulling any CPU builds.
   - Installed exact versions:
     - `torch==2.14.1+cu126`
     - `torchvision==0.29.1+cu126`
   - Verified GPU acceleration:
     - `torch.cuda.is_available()`: **`True`**
     - Device 0 name: **`NVIDIA GeForce RTX 3050 6GB Laptop GPU`**
     - GPU Tensor allocation and math test: **`18.0`** (passed)
   - Created [`requirements-gpu.txt`](file:///c:/AI%20Projects/Nocturnum/requirements-gpu.txt) with exact pins and wheel index. Maintained CPU pins in [`requirements.txt`](file:///c:/AI%20Projects/Nocturnum/requirements.txt) completely untouched.

2. **Ultralytics Installation & Telemetry (D2):**
   - Installed `ultralytics==8.4.199` after PyTorch.
   - Executed `pip check`: reported `No broken requirements found.`
   - Disabled telemetry: ran `yolo settings sync=False` (confirmed `"sync": false` in settings).
   - Documented the AGPL-3.0 license implications in [`docs/PROJECT_CONTEXT.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROJECT_CONTEXT.md) for academic vs. commercial distribution transparency.

3. **Pretrained Baseline Checkpoint Download (D3):**
   - Downloaded official `yolov8n.pt` from the official Ultralytics GitHub release (`https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt`).
   - Saved under [`data/derived/models/week3/yolov8n.pt`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/yolov8n.pt).
   - Verified file properties:
     - Exact size: **6,549,796 bytes** (6.25 MB)
     - SHA-256: `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`
   - Confirmed git exclusion in [`.gitignore`](file:///c:/AI%20Projects/Nocturnum/.gitignore) (`*.pt`, `venv/`, `data/`).
   - Verified model loading via `YOLO('data/derived/models/week3/yolov8n.pt')`: task `detect`, 80 base COCO classes.

4. **Conservative 6 GB GPU Configuration:**
   - Updated [`configs/detection.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/detection.yaml):
     - `image_size: 640`
     - `batch: 8` (conservative starting batch for 6 GB VRAM; to be adjusted only after a clean 1-epoch smoke test)
     - `workers: 2` (conservative to avoid Windows multiprocessing dataloader deadlocks)
     - `amp: true` (Automatic Mixed Precision enabled)
     - `device: 0` (NVIDIA RTX 3050 GPU)
     - `model: data/derived/models/week3/yolov8n.pt` (explicit local path to prevent silent downloads during AMP check)

5. **Test Suite Verification:**
   - Full test suite ran after all installations: **44 passed in 3.44s**. Zero regressions.

---

## 2. Environment and Hardware Audit

| Component | Status / Version | Notes |
|---|---|---|
| **Python** | 3.13.0 (64-bit AMD64) | Active in `.\venv` |
| **PyTorch (`torch`)** | `2.14.1+cu126` | Official CUDA 12.6 Windows build |
| **TorchVision (`torchvision`)** | `0.29.1+cu126` | Matched CUDA 12.6 Windows build |
| **CUDA Available** | `True` (Device 0: RTX 3050 6GB Laptop GPU) | Verified with live tensor ops |
| **Ultralytics (`ultralytics`)** | `8.4.199` | Telemetry disabled (`sync=False`) |
| **OpenCV** | 4.14.0 | Operational |
| **Pretrained Weights** | `yolov8n.pt` (6.25 MB) | SHA-256: `f59b3d83...` in `data/derived/models/week3/` |
| **Test Suite** | 44/44 passed | Verified post-install |

---

## 3. Dataset Locations Verified on Disk

| Dataset | Disk Location | Classes / Annotation Notes |
|---|---|---|
| **Roboflow CS:GO** | `C:\AI Projects\Nocturnum\CS-Go.v1i.yolov8` | `nc: 2` (`['Head', 'Target']`), distinct `train/`, `valid/`, `test/` splits |
| **Kaggle Valorant** | `C:\AI Projects\Nocturnum\Valorant object detection image dataset` | `nc: 4` (`['crosshair', 'enemy', 'enemyhead', 'teammate']`), unified `labeled data/` folder |
| **Gameplay Videos** | `csgo_competitive_dataset/` & `Valorant_data/` | Cataloged in `data/derived/manifest.csv` (355 CS:GO, 126 Valorant) |

---

## 4. Files Created or Changed

| File | Status | Description |
|---|---|---|
| `requirements-gpu.txt` | Created | Exact CUDA 12.6 wheels for torch, torchvision, and ultralytics |
| `configs/detection.yaml` | Updated | Set batch=8, workers=2, amp=true, local model path |
| `.gitignore` | Updated | Explicitly added `*.pt` and `venv/` |
| `docs/PROJECT_CONTEXT.md` | Updated | Added Week 3 context and Ultralytics AGPL-3.0 licensing note |
| `data/derived/models/week3/yolov8n.pt` | Downloaded | Baseline weights (SHA-256: `f59b3d83...`) |
| `tests/test_week3_part00.py` | Created | Unit tests verifying detection configuration & directory scaffold |
| `reports/week3/part00_report.md` | Updated | This report |
| `reports/week3/part00_checklist.md` | Updated | Verification checklist reflecting completed environment |
| `docs/PROGRESS.md` | Updated | Logged approvals, environment status, and GPU configuration |

---

## 5. Reproduce Commands

```powershell
# 1. Verify PyTorch + CUDA acceleration and device name
.\venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0))"

# 2. Check Ultralytics settings and telemetry
.\venv\Scripts\yolo.exe settings

# 3. Check dependencies integrity
.\venv\Scripts\python.exe -m pip check

# 4. Verify full pytest test suite
.\venv\Scripts\python.exe -m pytest -q
```
