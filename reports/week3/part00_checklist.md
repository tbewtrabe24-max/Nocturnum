# Week 3 Part 0 Checklist — Readiness, Environment, and Configuration

**Part:** Week 3 Part 0  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/week3/part00_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | Week 2 work preserved | `Test-Path data/derived/manifest.csv, data/derived/labels_audit.csv` | Both `True` | Both `True` | PASS | |
| 2 | Existing unit tests pass | `.\venv\Scripts\python.exe -m pytest tests/test_part00_scaffold.py tests/test_part01_probe.py tests/test_part02_labels.py -q` | 41 passed | 41 passed in 1.85s | PASS | |
| 3 | CS:GO detection dataset location identified | `Test-Path "CS-Go.v1i.yolov8\data.yaml"` | `True` | `True` (classes: Head, Target) | PASS | |
| 4 | Valorant detection dataset location identified | `Test-Path "Valorant object detection image dataset\data.yaml"` | `True` | `True` (classes: crosshair, enemy, enemyhead, teammate) | PASS | |
| 5 | Gameplay video sources verified | Filter `data/derived/manifest.csv` for `csgo_competitive` and `valorant` | 355 CS:GO, 126 Valorant | 355 CS:GO, 126 Valorant | PASS | |
| 6 | `configs/detection.yaml` created | `Test-Path "configs/detection.yaml"` | `True` | `True` | PASS | |
| 7 | Detection config contains separate game sections | Inspect `configs/detection.yaml` | `csgo` and `valorant` under `datasets` | Both present with root, yaml, classes | PASS | |
| 8 | Week 3 directory scaffold created | `Test-Path "data/derived/detection", "data/derived/models/week3", "reports/week3", "reports/figs/week3"` | All `True` | All `True` | PASS | |
| 9 | Python environment inspected | Check Python version | Reported | Python 3.13.0 (64-bit AMD64) | PASS | |
| 10 | PyTorch status recorded | Check if `torch` installed in venv | Explicit status | INSTALLED (`torch==2.14.1+cu126`, CUDA available: True, RTX 3050 Laptop GPU) | PASS | |
| 11 | TorchVision status recorded | Check if `torchvision` installed in venv | Explicit status | INSTALLED (`torchvision==0.29.1+cu126`) | PASS | |
| 12 | Ultralytics status recorded | Check if `ultralytics` installed in venv | Explicit status | INSTALLED (`ultralytics==8.4.199`, sync=False) | PASS | |
| 13 | Hardware GPU availability recorded | Run `nvidia-smi` | GPU model and VRAM reported | NVIDIA RTX 3050 6GB Laptop GPU (6,144 MiB VRAM), Driver 610.47, CUDA 13.3 support | PASS | |
| 14 | Pretrained YOLOv8 weights check | Check for `yolov8n.pt` locally | Explicit status | PRESENT (`data/derived/models/week3/yolov8n.pt`, 6,549,796 bytes, SHA-256: `f59b3d83...`) | PASS | |
| 15 | No unauthorized installs or downloads | Check package installs & downloads | Strictly per user approvals (D1, D2, D3) | Installed torch/torchvision/ultralytics; downloaded yolov8n.pt only | PASS | |
| 16 | Week 3 context added to docs | Inspect `docs/PROJECT_CONTEXT.md` | Contains Week 3 section | Week 3 Context & AGPL-3.0 licensing note appended, Week 2 intact | PASS | |
| 17 | Week 3 Part 0 tests pass | `.\venv\Scripts\python.exe -m pytest tests/test_week3_part00.py -v` | All pass | 4 passed in 3.92s (total suite: 45 passed) | PASS | |

---

## Decisions status

| # | Decision | User Direction | Execution Status |
|---|----------|----------------|------------------|
| D1 | **PyTorch & TorchVision installation** | APPROVED with CUDA: install official PyTorch selector build for Win/Py3.13, pin in `requirements-gpu.txt`. | DONE: `torch==2.14.1+cu126` and `torchvision==0.29.1+cu126` installed and verified. CUDA active. |
| D2 | **Ultralytics installation** | APPROVED: install after torch, `pip check`, turn off telemetry `yolo settings sync=False`, note AGPL-3.0 license. | DONE: `ultralytics==8.4.199` installed, `sync=False`, AGPL-3.0 documented in `docs/PROJECT_CONTEXT.md`. |
| D3 | **Pretrained weights download** | APPROVED: download official `yolov8n.pt` from GitHub release, verify ~6MB size & SHA-256, save in `data/derived/models/week3/`, gitignore. | DONE: Downloaded to `data/derived/models/week3/yolov8n.pt` (6.25 MB, SHA-256 recorded), excluded from git. |

---

## GPU Configuration for RTX 3050 6GB

Per approved user direction:
- `imgsz`: 640
- `batch`: 8 (conservative starting batch; raise only after clean 1-epoch smoke test)
- `amp`: true (Automatic Mixed Precision enabled)
- `workers`: 2 (strictly <= 2 to prevent Windows multiprocessing dataloader deadlocks)
- `device`: 0 (GPU)
- Local weights path: `data/derived/models/week3/yolov8n.pt` explicitly set to avoid silent background downloads.

---

## Known limitations of this part

1. **Valorant dataset directory organization:** The Kaggle Valorant dataset contains a single `labeled data/` folder rather than pre-separated `train/`, `val/`, `test/` folders. This will be inventoried in Part 1 and split/configured in Part 3 without altering raw files.
2. **Batch size constraint:** Due to 6GB VRAM, batch size is capped at 8 initially until 1-epoch smoke tests verify memory headroom.

---

## Evidence

| Item | Path |
|------|------|
| Detection Config | [`configs/detection.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/detection.yaml) |
| Week 3 Part 0 Tests | [`tests/test_week3_part00.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week3_part00.py) |
| CS:GO Dataset Root | [`CS-Go.v1i.yolov8/`](file:///c:/AI%20Projects/Nocturnum/CS-Go.v1i.yolov8/) |
| Valorant Dataset Root | [`Valorant object detection image dataset/`](file:///c:/AI%20Projects/Nocturnum/Valorant%20object%20detection%20image%20dataset/) |
| Project Context | [`docs/PROJECT_CONTEXT.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROJECT_CONTEXT.md) |
| Progress Log | [`docs/PROGRESS.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROGRESS.md) |
| Part 0 Report | [`reports/week3/part00_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/week3/part00_report.md) |

