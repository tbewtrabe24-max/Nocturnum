# Week 3 Part 3 Checklist — YOLOv8 Dataset Preparation and Training Configuration

**Part:** Week 3 Part 3  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/week3/part03_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | CS:GO wrapper config created and valid | `Test-Path "configs/datasets/csgo.yaml"` | `True`, resolves via `check_det_dataset` | `True`, points to `csgo_train.txt`, `csgo_val.txt`, `csgo_test.txt` | PASS | |
| 2 | Valorant wrapper config created and valid | `Test-Path "configs/datasets/valorant.yaml"` | `True`, resolves via `check_det_dataset` | `True`, points to `valorant_train.txt`, `valorant_val.txt`, `valorant_test.txt` | PASS | |
| 3 | Class names & IDs match audited datasets | Inspect YAMLs against Part 1/2 manifests | Exact match | CS:GO: `{0: 'Head', 1: 'Target'}`; Valorant: `{0: 'crosshair', 1: 'enemy', 2: 'enemyhead', 3: 'teammate'}` | PASS | |
| 4 | Cleaned split sizes verified | Read line counts of path lists | Expected counts | CS:GO: 330 train / 85 val / 53 test; Valorant: 511 train / 52 val / 56 test | PASS | |
| 5 | Dataloader smoke test executes cleanly | Run `.\venv\Scripts\python.exe scripts/smoke_test_dataloaders.py` | Both batches load | Both datasets construct batches in $< 0.2$s | PASS | |
| 6 | Batch tensor dimensions verified | Inspect batch `img` shape | `[B, 3, 640, 640]` | Both datasets produce `[4, 3, 640, 640]` tensors | PASS | |
| 7 | GPU tensor transfer verified | Inspect `img.to('cuda:0')` device | `cuda:0` | `cuda:0` tensor confirmed on NVIDIA RTX 3050 6GB GPU | PASS | |
| 8 | Pretrained weights verified locally | Check `data/derived/models/week3/yolov8n.pt` | SHA-256: `f59b3d83...` | Present locally (6,549,796 bytes, SHA-256 verified) | PASS | |
| 9 | Separate output directories configured | Inspect `configs/detection.yaml` | Dedicated paths | `data/derived/models/week3/csgo/` and `.../valorant/` | PASS | |
| 10 | Conservative GPU settings configured | Check workers & batch size in config | `workers <= 2`, `batch <= 8` | `workers: 2`, `batch: 8`, `amp: true`, `device: 0` | PASS | |
| 11 | Zero training epochs initiated | Inspect output directories | Empty | No training runs initiated | PASS | |
| 12 | Zero unauthorized network downloads | Check network activity | None | None executed | PASS | |
| 13 | Raw dataset files unmodified | Inspect git status | Zero modifications to raw data | Untouched; read-only access strictly observed | PASS | |
| 14 | Part 3 unit tests pass | `.\venv\Scripts\python.exe -m pytest tests/test_week3_part03.py -v` | All pass | 5 passed in 3.01s | PASS | |
| 15 | Full project test suite passes | `.\venv\Scripts\python.exe -m pytest -q` | All pass | 60 passed in 8.85s (0 regressions) | PASS | |

---

## Decisions needed from you

| # | Topic | My Recommendation | Alternatives |
|---|---|---|---|
| **D1** | **Initial Training Settings Approval** | **Approve the proposed baseline training configuration** (`model: yolov8n.pt`, `epochs: 50`, `patience: 10`, `seed: 42`, `workers: 2`, `amp: true`, `device: 0`, `batch: 8`). | Adjust epochs, patience, or batch size. |
| **D2** | **Valorant Image Resolution (`imgsz`)** | Proceed with CS:GO training in Part 4 at `imgsz = 640`, `batch = 8`. For Valorant in Part 5, test a 1-epoch smoke test at **`imgsz = 960` with `batch = 4`** to prevent small enemy heads (77.9% sub-8px at 640) from vanishing. If VRAM permits ($< 5\text{ GB}$), train at 960. | Keep Valorant strictly at standard `imgsz = 640` with `batch = 8`. |

---

## Known limitations of this part

1. **Resolution vs. Memory trade-off:** At `imgsz = 640`, Valorant `enemyhead` detection will suffer from spatial vanishing, while at `imgsz = 960` or `1280` memory usage increases. A 1-epoch smoke test on the 6 GB GPU will calibrate the optimal batch size and resolution before full training in Part 5.
2. **Dataloader worker constraint on Windows:** `workers` must remain $\le 2$ on Windows to avoid inter-process deadlocks.

---

## Evidence

| Item | Path |
|------|------|
| CS:GO Wrapper YAML | [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml) |
| Valorant Wrapper YAML | [`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml) |
| Detection Config | [`configs/detection.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/detection.yaml) |
| Smoke Test Script | [`scripts/smoke_test_dataloaders.py`](file:///c:/AI%20Projects/Nocturnum/scripts/smoke_test_dataloaders.py) |
| Part 3 Tests | [`tests/test_week3_part03.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week3_part03.py) |
| Pretrained Weights | [`data/derived/models/week3/yolov8n.pt`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/yolov8n.pt) |
| Progress Log | [`docs/PROGRESS.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROGRESS.md) |
| Part 3 Report | [`reports/week3/part03_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/week3/part03_report.md) |

