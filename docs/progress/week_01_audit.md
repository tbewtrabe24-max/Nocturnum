# Nocturnum Week 1 Audit

Audit date: 2026-10-11  
Workspace: `C:\Users\lenovo\OneDrive\Desktop\Nocturnum`  
Auditor posture: evidence-based repository inspection only; no dataset deletion, reset, extraction, or large download performed.

## Executive Summary

Week 1 is **partially complete**. The repository contains the Week 1 project plan PDF, the two target games are explicitly defined there, and multiple datasets are present on disk. The Python environment can import most required ML/CV packages: PyTorch, Ultralytics YOLOv8, OpenCV, scikit-learn, and XGBoost. The CS and Valorant object-detection datasets are present with Roboflow metadata. The CS competitive gameplay videos and labels are present and minimally inspectable. The Valorant/Sunain clip set is present with videos, metadata, free-text annotations, and action CSVs.

However, Week 1 is not complete. There is no README, no dependency manifest, no source architecture, no notebooks, no pipeline entry points, no tests, and no documented data-versioning strategy beyond folders in the repository. The TeaPearce HDF5 files are present but could not be schema-inspected because `h5py` and HDF5 CLI tools are unavailable. The TeaPearce `.npy` metadata is an object-pickle `.npy`; it was inspected only with safe header parsing and `pickletools` disassembly, not executed. Continuous `mouse_x`/`mouse_y` recovery is therefore **not verified**. Literature review coverage is only visible in the project plan as dataset/project references; no standalone literature notes or paper summaries were found.

Week 2 readiness decision: **READY WITH LIMITATIONS**. Frame extraction and optical-flow prototyping can begin on verified videos, but HDF5 calibration work, metadata recovery, reproducible environment setup, and documentation must be closed before treating Week 1 as complete.

## Repository State

- `git status --short --branch`: `## main`; no uncommitted changes before this audit file was created.
- `git ls-files`: 3,531 tracked files. Datasets appear to be tracked in Git, including large media/HDF5/NPY files.
- No source files or notebooks were found by `Get-ChildItem -Recurse -File -Include *.py,*.ipynb,requirements*.txt,pyproject.toml,environment*.yml,*.md`, before this audit file was added.
- Top-level content:
  - `Nocturnum_8Week_Project_Plan.pdf` (24,356 bytes)
  - `CS-Go.v1i.yolov8` (961 files, about 25 MB)
  - `Valorant object detection image dataset` (1,243 files, about 128 MB)
  - `csgo_competitive_dataset` (1,081 files, about 4.82 GB)
  - `Valorant_data` (1,015 files, about 4.08 GB)
  - `dataset_aim_expert` (45 HDF5 files, about 5.78 GB)
  - `dataset_metadata` (61 NPY files, about 5.87 GB)
  - `.git` reported about 9.11 GB, which is a project risk.

## Current Architecture and Entry Points

No runnable architecture was found. There are no Python modules, scripts, notebooks, CLI entry points, configs for model training, tests, or feature extraction code. The current repository is best described as a dataset staging workspace plus a project-plan PDF.

Detected structural issues:

- No `README.md`.
- No `requirements.txt`, `pyproject.toml`, `environment.yml`, or lockfile.
- No `src/`, `notebooks/`, `tests/`, `configs/`, `reports/`, `models/`, `features/`, or documented raw/processed data layout.
- Object-detection YAML paths appear inconsistent with actual folders:
  - `CS-Go.v1i.yolov8/data.yaml` uses `../train/images`, `../valid/images`, `../test/images`, while actual folders are inside `CS-Go.v1i.yolov8/train`, `valid`, `test`.
  - `Valorant object detection image dataset/data.yaml` uses `valorant/train/Images`, etc., while actual files are under `labeled data/images` and `labeled data/labels`.
- Dataset nesting is inconsistent: `csgo_competitive_dataset/data/data` and `csgo_competitive_dataset/labels/labels`.
- Valorant actions CSV has a typo column: `MOSUE_DX` instead of `MOUSE_DX`.

## Verification Results

### Environment

Command result from Python 3.13.0:

| Package | Status | Version / Evidence |
|---|---:|---|
| `torch` | VERIFIED COMPLETE | imports, `2.12.0+cpu` |
| `ultralytics` | VERIFIED COMPLETE | imports, `8.4.60` |
| `cv2` / OpenCV | VERIFIED COMPLETE | imports, `4.13.0` |
| `sklearn` | VERIFIED COMPLETE | imports, `1.8.0` |
| `xgboost` | VERIFIED COMPLETE | imports, `3.2.0` |
| `numpy` | VERIFIED COMPLETE | imports, `2.2.1` |
| `pandas` | VERIFIED COMPLETE | imports, `2.2.3` |
| `PIL` | VERIFIED COMPLETE | imports, `11.3.0` |
| `h5py` | BLOCKED | `ModuleNotFoundError: No module named 'h5py'` |
| `pytest` | BLOCKED | `No module named pytest` |

Defect: required dependencies are importable only because they exist in the active machine environment; the repo does not document or pin them.

Acceptance criterion: add a dependency manifest and verify a fresh environment can import the required stack.

### Project Plan and Target Games

Status: **VERIFIED COMPLETE**

Evidence:

- `Nocturnum_8Week_Project_Plan.pdf` has 10 pages and was text-extractable with `PyPDF2`.
- Extracted text states that Nocturnum reconstructs telemetry from gameplay recordings of `CS:GO and Valorant`.
- Extracted text lists `Target Games: CS:GO and Valorant (cross-game generalization)`.
- Extracted text lists the planned approaches: `Random Forest / XGBoost`, `LSTM / GRU / Transformer`, and one-class anomaly detection (`Autoencoder / Isolation Forest`).

Defect: the plan says `CS:GO`, while the prompt says CS more broadly. Use consistent project language, ideally `Counter-Strike / CS:GO` if CS2 is not included.

Acceptance criterion: README and roadmap explicitly define the target games and game versions.

### CS Roboflow Object-Detection Dataset

Status: **PARTIAL**

Evidence:

- `CS-Go.v1i.yolov8/README.roboflow.txt`: Roboflow export, `CS-Go - v1 2023-03-30 8:55am`, 479 images, YOLOv8 format.
- `CS-Go.v1i.yolov8/data.yaml`: `nc: 2`, `names: ['Head', 'Target']`, Roboflow URL `https://universe.roboflow.com/yolo-ryb9b/cs-go-1zu75/dataset/1`.
- File counts: 479 `.jpg`, 481 `.txt`, 1 `.yaml`.
- Split counts by image folder:
  - `train/images`: 330 images
  - `valid/images`: 92 images
  - `test/images`: 57 images
- Sample image opened as 640x640 RGB.

Defect: `data.yaml` paths do not match the folder location when used from inside the dataset folder.

Acceptance criterion: dataset manifest validates image/label counts, split paths, class names, license, and sample image/label readability.

### Valorant Object-Detection Dataset

Status: **PARTIAL**

Evidence:

- `Valorant object detection image dataset/README.roboflow.txt`: Roboflow export, `Valorant - v2 2025-04-01 7:56pm`, 620 images, YOLOv8 format.
- `Valorant object detection image dataset/data.yaml`: `nc: 4`, `names: ['crosshair', 'enemy', 'enemyhead', 'teammate']`, Roboflow URL `https://universe.roboflow.com/valorant-enemy-enemy-head-detection/valorant-iuuzs/dataset/2`.
- File counts: 620 `.jpg`, 622 `.txt`, 1 `.yaml`.
- Actual data layout: `Valorant object detection image dataset/labeled data/images` and `.../labels`.
- Sample image opened as 1920x1080 RGB.

Defect: `data.yaml` paths point to `valorant/train/Images`, etc., which were not found in the repo.

Acceptance criterion: dataset manifest validates actual folder paths, labels, class names, license, and sample image/label readability.

### Clean CS Gameplay Dataset

Status: **PARTIAL**

Evidence:

- `csgo_competitive_dataset` contains 368 `.mp4` files and 712 `.csv` files.
- `csgo_competitive_dataset/meta.csv` exists and contains 87 rows mapping video paths to label paths.
- The first 20 metadata references resolved when accounting for nested `data/data` and `labels/labels`.
- Sample video `csgo_competitive_dataset/data/data/expert_1654766145.mp4` opened with OpenCV: 1,703 frames, 32 FPS, 800x600.
- Sample label CSV header: `clockTime tick w a s d mouse_x mouse_y is_fire is_scope is_jump is_crouch is_walking is_reload is_e switch`.
- Sample label rows include continuous-looking `mouse_x`/`mouse_y` values such as `179` and `89`.

Defect: no documentation confirms dataset provenance, cleanliness criteria, player skill split, expected FPS, alignment assumptions, or whether `mouse_x`/`mouse_y` are absolute angles, screen coordinates, or input deltas.

Acceptance criterion: inspect representative videos and labels, document schema semantics, and validate video-label alignment.

### Sunain Valorant Gameplay Clips

Status: **PARTIAL**

Evidence:

- `Valorant_data/Dataset/Valorant/Action` contains:
  - 126 `.mp4`
  - 126 `*_actions.csv`
  - 126 `*_metadata.txt`
  - 126 `*_detailed_annotation.txt`
- Sample video `clip_10_1767845234741.mp4` opened with OpenCV: 960 frames, 60 FPS, 1920x1080.
- Sample metadata reports 1920x1080 resolution.
- Sample actions CSV header: `FRAME,W,S,Q,E,D,A,SHIFT,CTRL,SPACE,MOUSE_L,MOUSE_R,MOUSE_X,MOUSE_Y,MOSUE_DX,MOUSE_DY`.
- Sample detailed annotation is free-text narrative describing gameplay/camera behavior.

Defect: no actual yaw/pitch labels were found in the sample. The CSV has action/key/click columns plus `MOUSE_X`, `MOUSE_Y`, `MOSUE_DX`, and `MOUSE_DY`, but their semantics are undocumented and cannot be assumed to be view angles. The column typo `MOSUE_DX` should be normalized.

Acceptance criterion: document Sunain schema semantics from source documentation or empirical validation; explicitly decide whether `MOUSE_X/Y` are usable as camera movement proxies.

### TeaPearce `dataset_aim_expert.tar` and `dataset_metadata.zip`

Status: **PARTIAL**

Evidence:

- No `.tar`, `.tar.gz`, `.tgz`, or `.zip` archives were found in the repository.
- Extracted/staged directories are present:
  - `dataset_aim_expert`: 45 `.hdf5` files, about 5.78 GB.
  - `dataset_metadata`: 61 `.npy` files, about 5.87 GB.
- The PDF claims `dataset_aim_expert.tar` is 5.78 GB and `dataset_metadata.zip` is 5.87 GB, but the archives themselves are not present.

Defect: archive availability and archive internal structure cannot be verified because the original archive files are absent. Extraction status is only inferred from extracted directories.

Acceptance criterion: preserve archive checksums or manifest listings, or document that extracted directories are the canonical local copy.

### Aim-Expert HDF5 Inspection

Status: **BLOCKED**

Evidence:

- 45 files exist under `dataset_aim_expert`, e.g. `hdf5_aim_july2021_expert_1.hdf5`.
- Python import check failed: `ModuleNotFoundError: No module named 'h5py'`.
- `Get-Command h5dump,h5ls` returned no HDF5 CLI tools.

Defect: at least one HDF5 file has not been verified for keys, frame resolution, shapes, dtypes, or action-vector semantics. Required fields such as `frame_i_x` and `frame_i_y`, if present, are unverified.

Acceptance criterion: install/use trusted HDF5 tooling and inspect at least one file, recording root keys, dataset shapes, dtypes, sample frame dimensions, action-vector columns, and any embedded attrs.

### Aim Metadata NPY Safe Inspection

Status: **PARTIAL**

Evidence:

- `dataset_metadata/currvarsv2_aim_july2021_expert_1_to_100.npy` exists, 44,347,302 bytes.
- Safe NumPy header parsing:
  - magic `(1, 0)`
  - shape `()`
  - dtype `object`
  - `dtype.hasobject = True`
  - data offset `128`
- `np.load(..., allow_pickle=False)` failed as expected: `ValueError: Object arrays cannot be loaded when allow_pickle=False`.
- `pickletools` disassembly, without executing the payload, found strings such as `file_num1_frame_0`, `obs_mode`, `gsi_health`, `obs_fov`, `viewangle_vert`, `viewangle_xy`, and `xy_rad`.
- Disassembly found no string keys matching `mouse`, `yaw`, `pitch`, `frame_i`, `dx`, or `dy`.

Defect: continuous `mouse_x`/`mouse_y` values cannot be recovered safely from this file yet. The file is an object pickle and must not be loaded blindly.

Acceptance criterion: build an isolated, trusted-data workflow for this specific pickle payload, document the exact recovered structure, and prove whether `viewangle_xy`/`viewangle_vert` or other fields can serve as ground truth.

### Raw/Frames/Features/Models/Reports Data Strategy

Status: **NOT STARTED**

Evidence:

- No README, docs, manifest, DVC config, `.gitignore` strategy, `data/README`, `reports/`, `models/`, `features/`, or frame extraction directories were found before this audit file.
- Large datasets are tracked by Git, and `.git` is about 9.11 GB.

Defect: no documented data-versioning or artifact lifecycle strategy exists.

Acceptance criterion: define `data/raw`, `data/interim`, `data/processed`, `features`, `models`, `reports`, and dataset manifest/versioning policy; move large data tracking to DVC/Git LFS or an explicit external storage policy.

### Literature Review

Status: **PARTIAL**

Evidence:

- PDF text references motivation, project plan, datasets, and excluded datasets.
- No standalone literature review notes were found for GAN-Aimbots, Pearce & Zhu Counter-Strike Deathmatch, or CSKNOW.
- No bibliography or paper-specific claim summaries were found in repository files.

Defect: paper findings and relevance are not auditable from repo evidence.

Acceptance criterion: add literature notes with citation, problem framing, method, dataset, features, model, evaluation, limitations, and relevance to Nocturnum for GAN-Aimbots, Pearce & Zhu, and CSKNOW.

## Task-by-Task Status Table

| Week 1 task | Status | Evidence | Missing / defect | Next action |
|---|---:|---|---|---|
| Define CS and Valorant targets | VERIFIED COMPLETE | PDF text says `CS:GO and Valorant`; target games section present | README absent; CS version naming should be explicit | Add README target scope |
| Document Python environment | PARTIAL | Current env imports most required packages | No manifest; `h5py` and `pytest` missing | Add env file and install/test missing tools |
| CS Roboflow dataset present | PARTIAL | 479 images, YAML/readme present | YAML paths inconsistent | Fix/record local data YAML |
| Valorant object dataset present | PARTIAL | 620 images, YAML/readme present | YAML paths inconsistent | Fix/record local data YAML |
| Clean CS gameplay available | PARTIAL | 368 videos, 711 label CSVs, sample video opens | Label semantics and alignment not documented | Write schema/provenance note |
| Sunain Valorant clips available | PARTIAL | 126 videos/action CSV/metadata/annotations | Mouse columns not proven as yaw/pitch; typo `MOSUE_DX` | Document/validate schema |
| Check Sunain annotations for view labels | PARTIAL | Sample has `MOUSE_X/Y`, `MOSUE_DX`, `MOUSE_DY`; narrative annotations | No yaw/pitch found; semantics unknown | Verify source documentation |
| TeaPearce archives available | PARTIAL | Extracted folders exist | Original `.tar`/`.zip` not found | Add checksums/manifests or archive location |
| Inspect aim-expert HDF5 | BLOCKED | 45 HDF5 files present | No `h5py`, `h5dump`, or `h5ls` | Install HDF5 reader and inspect sample |
| Inspect aim metadata safely | PARTIAL | Header and pickle disassembly completed without execution | Continuous values not recovered safely | Build isolated trusted loader |
| Data-versioning strategy | NOT STARTED | No docs/config found | Large datasets in Git; no artifact layout | Add storage/versioning policy |
| Literature review | PARTIAL | PDF mentions project motivation/datasets | No auditable paper notes | Add literature review docs |
| Existing unit tests | BLOCKED | `python -m pytest -q` attempted | `pytest` not installed; no tests found | Add pytest and smoke tests |

## Blockers and Risks

- HDF5 schema inspection is blocked by missing `h5py` or HDF5 CLI tools.
- The most relevant metadata `.npy` requires pickle to load; unsafe by default.
- The repo has no reproducible environment manifest.
- Large datasets appear to be tracked in Git, producing a very large `.git` directory.
- YAML dataset paths do not match local layouts.
- No code architecture exists yet, so Week 2 work would begin from scratch.
- Mouse/action semantics are not proven for either CS competitive labels or Valorant action CSVs.
- The Valorant action CSV typo `MOSUE_DX` can silently break downstream code.
- No tests or validation scripts exist.

## Minimum Actions to Close Week 1

1. Add `README.md` with project scope, target games, safety framing, and Week 1 dataset inventory.
2. Add `requirements.txt` or `environment.yml` including `h5py`, `pytest`, and the verified ML/CV stack.
3. Add `docs/data_inventory.md` with dataset source, local path, counts, sizes, license, split layout, and schema notes.
4. Fix or document local YOLO `data.yaml` paths for both object-detection datasets.
5. Inspect one HDF5 file with trusted tooling and record keys, shapes, dtypes, image resolution, and action semantics.
6. Create an isolated metadata inspection workflow for `currvarsv2_aim_july2021_expert_1_to_100.npy` and document whether continuous mouse/view-angle values can be recovered.
7. Add a data-versioning policy for raw videos, extracted frames, features, models, and reports.
8. Add literature notes for GAN-Aimbots, Pearce & Zhu Counter-Strike Deathmatch, and CSKNOW.
9. Add minimal smoke tests for imports, dataset path checks, and sample media readability.

## Reproduction Commands

Run from repository root.

```powershell
git status --short --branch
git ls-files | Measure-Object | Select-Object -ExpandProperty Count
Get-ChildItem -Force | Format-List Name,Mode,Length,LastWriteTime
Get-ChildItem -Force -Recurse -File -Include *.py,*.ipynb,requirements*.txt,pyproject.toml,environment*.yml,*.md |
  Where-Object { $_.FullName -notmatch '\\.git' } |
  Select-Object FullName,Length
Get-Command h5dump,h5ls,ffprobe,magick,python -ErrorAction SilentlyContinue |
  Select-Object Name,Source
python -c "import sys; print(sys.version); import torch, ultralytics, cv2, sklearn, xgboost, numpy, pandas, PIL; print(torch.__version__, ultralytics.__version__, cv2.__version__, sklearn.__version__, xgboost.__version__)"
python -c "import h5py"
python -m pytest -q
```

Dataset/media verification was done with short Python scripts using `pathlib`, `PIL.Image`, `cv2.VideoCapture`, `numpy.lib.format`, `pickletools`, and `PyPDF2`. No HDF5 file was opened because no HDF5 reader was available.

## Final Answer

Genuinely completed as of this audit: project scope exists in the PDF; CS:GO and Valorant are stated as targets; the major datasets have been downloaded or extracted into local folders; the main ML/CV packages except HDF5/test tooling import in the active environment; sample CS and Valorant videos open; object-detection datasets have readable metadata and sample images; Sunain-style Valorant action files exist; and the risky `.npy` metadata was correctly treated as untrusted pickle data.

What must happen next: make the environment reproducible, inspect and document HDF5/metadata schemas safely, repair or document dataset paths, write dataset and literature documentation, add tests/smoke checks, and define a data-versioning strategy before declaring Week 1 complete.
