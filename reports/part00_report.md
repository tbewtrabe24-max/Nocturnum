# Part 0 Report — Scaffold and Project Context

**Date:** 2026-10-13  
**Random seed note:** No random operations in Part 0; seed policy will be applied from Part 3 onward.

---

## What was done

### 1. Folder scaffold

Verified / created the required directories with `.gitkeep` files:

```
configs/
data/raw/
data/derived/
src/nocturnum/
scripts/
notebooks/
reports/
reports/figs/
tests/
docs/
```

All existing directories and files from earlier work (`scripts/check_cs_labels.py`, `scripts/inspect_hdf5.py`, etc.) were kept intact.

### 2. requirements.txt

Checked against the Week 2 master prompt:
- Packages included: `numpy`, `pandas`, `opencv-python`, `matplotlib`, `pyyaml`, `pytest`, `tqdm`, `pyarrow`, `jupyter`.
- `torch`, `ultralytics`, `xgboost`, `scikit-learn` are excluded per Week 2 scope rules.
- `h5py` was present from earlier; per prompt instructions, it was **removed** from `requirements.txt` (only needed in Part 9). It was not uninstalled from the venv.

### 3. configs/paths.yaml

Four keys, all set to `TODO_FILL_ME`:
- `raw_csgo_expert`
- `raw_csgo_competitive`
- `raw_valorant`
- `raw_teapearce_hdf5` (optional)

### 4. src/nocturnum/paths.py

Loads `configs/paths.yaml`:
- `_require(key)` raises `ValueError` if set to `TODO_FILL_ME`.
- `_optional(key)` returns `None` if set to `TODO_FILL_ME`.
- `get_paths()` returns a `Paths` dataclass.
Verified: running `python src/nocturnum/paths.py` aborts with `ValueError: configs/paths.yaml: 'raw_csgo_expert' is still set to TODO_FILL_ME.`

### 5. docs/PROJECT_CONTEXT.md

Restores the master prompt sections verbatim (ROLE AND GOAL, OPERATING PROTOCOL, WORKING RULES, DATASET FACTS) with exact numbers preserved.

### 6. docs/PROGRESS.md

Maintains part status, decisions, config values, and unresolved issues.

### 7. tests/test_part00_scaffold.py

31 test functions covering folders, `.gitkeep`, config keys, `paths.py` error handling, `requirements.txt` exclusions/inclusions, and documentation integrity. All 31 pass.

---

## ffmpeg / ffprobe status

- `where.exe ffmpeg`: Not found on PATH.
- `where.exe ffprobe`: Not found on PATH.
- Searches in `C:\ffmpeg`, `C:\Program Files\ffmpeg`, `C:\Program Files (x86)\ffmpeg`, `C:\ProgramData\chocolatey`, WinGet packages, and Downloads found no `ffprobe.exe`.
- OpenCV build report: `FFMPEG: YES (prebuilt binaries)` (OpenCV internal video decoding via `cv2.VideoCapture` is operational).
- **Action for user:** Please install ffmpeg CLI if possible before Part 1 (`winget install Gyan.FFmpeg` or extract from https://ffmpeg.org and add the `bin` folder to PATH). If you prefer not to install it, let me know and Part 1 can use OpenCV `CAP_PROP_POS_MSEC` fallback.

---

## Library versions (venv)

| Package | Version |
|---------|---------|
| Python | 3.13.0 |
| numpy | 2.5.4 |
| pandas | 2.3.3 |
| opencv-python | 4.14.0 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.3 |
| pytest | 9.1.1 |
| tqdm | 4.70.1 |
| pyarrow | 19.0.1 |
| jupyter (jupyter_core) | 5.9.1 |

---

## Files created or changed

| File | Status / Action |
|------|-----------------|
| `requirements.txt` | Updated (removed `h5py`, ensured no `torch`) |
| `configs/paths.yaml` | Present with 4 `TODO_FILL_ME` keys |
| `src/nocturnum/__init__.py` | Present |
| `src/nocturnum/paths.py` | Present |
| `tests/test_part00_scaffold.py` | Updated & verified (31 passed) |
| `docs/PROJECT_CONTEXT.md` | Present & verified against Master Prompt |
| `docs/PROGRESS.md` | Updated |
| `reports/part00_report.md` | Updated with observed versions & findings |
| `reports/part00_checklist.md` | Updated with actual test & environment values |

---

## Reproduce commands

```powershell
# 1. Run pytest suite
.\venv\Scripts\python.exe -m pytest -q

# 2. Verify paths.py failure on placeholders
.\venv\Scripts\python.exe src/nocturnum/paths.py

# 3. Print installed versions
.\venv\Scripts\python.exe -c "import sys, numpy, pandas, cv2, matplotlib, yaml, pytest, tqdm, pyarrow, jupyter_core; print('python:', sys.version.split()[0]); print('numpy:', numpy.__version__); print('pandas:', pandas.__version__); print('opencv-python:', cv2.__version__); print('matplotlib:', matplotlib.__version__); print('pyyaml:', yaml.__version__); print('pytest:', pytest.__version__); print('tqdm:', tqdm.__version__); print('pyarrow:', pyarrow.__version__); print('jupyter_core:', jupyter_core.__version__)"
```
