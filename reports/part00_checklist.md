# Part 0 Checklist — Scaffold and Project Context

**Part:** 0  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/part00_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | `configs/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\configs"` | `True` | `True` | PASS | |
| 2 | `data/raw/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\data\raw"` | `True` | `True` | PASS | |
| 3 | `data/derived/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\data\derived"` | `True` | `True` | PASS | |
| 4 | `src/nocturnum/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\src\nocturnum"` | `True` | `True` | PASS | |
| 5 | `scripts/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\scripts"` | `True` | `True` | PASS | |
| 6 | `notebooks/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\notebooks"` | `True` | `True` | PASS | |
| 7 | `reports/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\reports"` | `True` | `True` | PASS | |
| 8 | `reports/figs/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\reports\figs"` | `True` | `True` | PASS | |
| 9 | `tests/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\tests"` | `True` | `True` | PASS | |
| 10 | `docs/` folder exists | `Test-Path "c:\AI Projects\Nocturnum\docs"` | `True` | `True` | PASS | |
| 11 | `.gitkeep` in each required dir | Run pytest item `test_gitkeep_exists` | All pass | All pass | PASS | |
| 12 | `configs/paths.yaml` has 4 required keys | `cat configs/paths.yaml` | 4 keys present | 4 keys: raw_csgo_expert, raw_csgo_competitive, raw_valorant, raw_teapearce_hdf5 | PASS | |
| 13 | All paths.yaml values are `TODO_FILL_ME` | `cat configs/paths.yaml` | All 4 = TODO_FILL_ME | All 4 = TODO_FILL_ME | PASS | |
| 14 | `paths.get_paths()` raises ValueError on TODO | `.\venv\Scripts\python src/nocturnum/paths.py` | Exit with ValueError mentioning TODO_FILL_ME | ValueError raised with "TODO_FILL_ME" in message | PASS | |
| 15 | `docs/PROJECT_CONTEXT.md` exists and is non-empty | `(Get-Item docs/PROJECT_CONTEXT.md).Length` | > 500 bytes | 7,952 bytes | PASS | |
| 16 | PROJECT_CONTEXT key numbers: `800×600` | `Select-String "800×600" docs/PROJECT_CONTEXT.md` | Found | Found | PASS | |
| 17 | PROJECT_CONTEXT key numbers: `1,703` and `2,843` | `Select-String "1,703" docs/PROJECT_CONTEXT.md` | Both found | Both found | PASS | |
| 18 | PROJECT_CONTEXT key numbers: `1920×1200` and `60 fps` | `Select-String "1920×1200" docs/PROJECT_CONTEXT.md` | Both found | Both found | PASS | |
| 19 | `docs/PROGRESS.md` exists with 4 headings | `cat docs/PROGRESS.md` | Headings: Completed parts, My decisions, Current config values, Unresolved issues | All 4 headings present | PASS | |
| 20 | `requirements.txt` does NOT contain `torch` | `Select-String torch requirements.txt` | No match | No match | PASS | |
| 21 | `requirements.txt` contains 9 required packages | `cat requirements.txt` | numpy, pandas, opencv-python, matplotlib, pyyaml, pytest, tqdm, pyarrow, jupyter | All 9 present (h5py removed) | PASS | |
| 22 | Virtual environment created | `Test-Path "venv\Scripts\python.exe"` | `True` | `True` | PASS | |
| 23 | `ffmpeg` on PATH | `where.exe ffmpeg` | Found, version printed | NOT FOUND on PATH | FAIL | |
| 24 | `ffprobe` on PATH | `where.exe ffprobe` | Found, version printed | NOT FOUND on PATH | FAIL | |
| 25 | OpenCV includes FFmpeg support | `.\venv\Scripts\python -c "import cv2; print(cv2.getBuildInformation())"` | FFMPEG: YES | FFMPEG: YES (prebuilt binaries) | PASS | |
| 26 | venv packages installed — numpy version | `.\venv\Scripts\python -c "import numpy; print(numpy.__version__)"` | ≥1.26 | 2.5.4 | PASS | |
| 27 | venv packages installed — pandas version | `.\venv\Scripts\python -c "import pandas; print(pandas.__version__)"` | ≥2.2 | 2.3.3 | PASS | |
| 28 | venv packages installed — opencv version | `.\venv\Scripts\python -c "import cv2; print(cv2.__version__)"` | ≥4.9 | 4.14.0 | PASS | |
| 29 | pytest scaffold tests pass | `.\venv\Scripts\python -m pytest -q` | 31 passed | 31 passed in 1.13s | PASS | |

---

## Decisions needed from you

| # | Decision | My recommendation | Alternatives |
|---|----------|------------------|--------------|
| D1 | **Install ffmpeg / ffprobe** before Part 1 | Install via `winget install Gyan.FFmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html) and add `bin` to your system PATH. Part 1 inspects packet-level presentation timestamps (PTS delta); without `ffprobe`, we must fall back to OpenCV `CAP_PROP_POS_MSEC`. | Fall back to OpenCV-only PTS estimation if you do not want to install ffmpeg CLI. |
| D2 | **Fill `configs/paths.yaml`** before approving Part 1 | Fill in the 4 real paths in `configs/paths.yaml` with your absolute paths. (e.g. `raw_csgo_expert`, `raw_csgo_competitive`, `raw_valorant`; `raw_teapearce_hdf5` can remain `TODO_FILL_ME` if skipping Part 9). | Leave teapearce as TODO to skip Part 9. |
| D3 | **Package `h5py` in requirements** | Keep `h5py` out of `requirements.txt` until Part 9. (It is already present in the venv from an earlier install, but has been removed from `requirements.txt`). | Add `h5py` back to `requirements.txt` when Part 9 is reached. |

---

## Known limitations of this part

1. **`ffmpeg` and `ffprobe` missing from PATH.** Searches in PATH, `C:\ffmpeg`, `C:\Program Files`, `C:\ProgramData\chocolatey`, WinGet, and Downloads found no `ffprobe.exe` executable. OpenCV has internal FFmpeg decoding via `cv2.VideoCapture`, but lacks CLI ffprobe.
2. **`h5py` remains in the local venv.** Removed from `requirements.txt` as instructed. It has not been uninstalled from `venv` pending your direction.
3. **Paths remain unpopulated.** `configs/paths.yaml` intentionally has `TODO_FILL_ME` placeholders awaiting real user paths.

---

## Evidence

| Item | Path |
|------|------|
| Scaffold test file | [`tests/test_part00_scaffold.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_part00_scaffold.py) |
| Paths module | [`src/nocturnum/paths.py`](file:///c:/AI%20Projects/Nocturnum/src/nocturnum/paths.py) |
| Paths config | [`configs/paths.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/paths.yaml) |
| Project context | [`docs/PROJECT_CONTEXT.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROJECT_CONTEXT.md) |
| Progress log | [`docs/PROGRESS.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROGRESS.md) |
| Requirements | [`requirements.txt`](file:///c:/AI%20Projects/Nocturnum/requirements.txt) |
| Full report | [`reports/part00_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/part00_report.md) |
