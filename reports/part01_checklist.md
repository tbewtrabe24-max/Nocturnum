# Part 1 Checklist — Video Inventory

**Part:** 1  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/part01_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | `src/nocturnum/probe.py` exists | `Test-Path "src\nocturnum\probe.py"` | `True` | `True` | PASS | |
| 2 | `scripts/probe_videos.py` exists | `Test-Path "scripts\probe_videos.py"` | `True` | `True` | PASS | |
| 3 | `data/derived/manifest.csv` exists | `Test-Path "data\derived\manifest.csv"` | `True` | `True` | PASS | |
| 4 | Total videos probed | `(Import-Csv data\derived\manifest.csv).Count` | 494 | 494 | PASS | |
| 5 | `resolution_group` column present | `(Import-Csv data\derived\manifest.csv)[0].PSObject.Properties.Name -contains 'resolution_group'` | `True` | `True` | PASS | |
| 6 | csgo_expert count & resolution | Filter manifest for `csgo_expert` | 13 clips, 800×600 | 13 clips, resolution_group `800x600` | PASS | |
| 7 | csgo_expert fps | Filter manifest for `csgo_expert` fps | 32.0 fps | 32.0 fps (all 13) | PASS | |
| 8 | csgo_expert sample clips present (1,703 and 2,843 frames) | Query manifest for `expert_1654766145` and `expert_1654766543` | 1,703 and 2,843 frames | expert_1654766145: 1,703; expert_1654766543: 2,843 | PASS | |
| 9 | csgo_expert codec | Filter manifest for `csgo_expert` codec | MPEG-4 Part 2 | FMP4 (MPEG-4 Part 2) | PASS | |
| 10 | csgo_expert audio absent | Filter manifest for `csgo_expert` has_audio | False (all 13) | False (all 13) | PASS | |
| 11 | csgo_competitive count & resolution | Filter manifest for `csgo_competitive` | 355 clips, 800×600 | 355 clips, resolution_group `800x600` | PASS | |
| 12 | csgo_competitive fps | Filter manifest for `csgo_competitive` fps | 32.0 fps | 32.0 fps (all 355) | PASS | |
| 13 | csgo_competitive sample clip present (2,058 frames) | Filter manifest for `csgo_competitive` frame count 2,058 | At least 1 clip | 2 clips found (2,058 frames each) | PASS | |
| 14 | csgo_competitive codec & audio | Filter manifest for `csgo_competitive` codec and audio | H.264, audio present | h264, has_audio=True (all 355) | PASS | |
| 15 | CS:GO competitive label pairing union | Query manifest for competitive `label_pairing_method` | Union of (a), (b), (c) | (a) meta.csv: 70, (b) exact_stem: 38, (c) normalized_name: 226; total: 334 paired | PASS | |
| 16 | CS:GO competitive unlabeled count | Filter manifest for competitive `label_path == 'unlabeled'` | Marked 'unlabeled' | 21 clips marked 'unlabeled' | PASS | |
| 17 | valorant count | Filter manifest for `valorant` | 126 clips | 126 clips | PASS | |
| 18 | valorant resolution groups | Filter manifest for `valorant` resolution_group | Grouped by resolution | 94 clips `1920x1080`, 32 clips `1920x1200` | PASS | |
| 19 | valorant fps | Filter manifest for `valorant` fps | 60.0 fps | 60.0 fps (all 126) | PASS | |
| 20 | valorant sample clip present (1,320 frames) | Filter manifest for `valorant` frame count 1,320 | At least 1 clip | 2 clips found (1,320 frames each) | PASS | |
| 21 | valorant codec & audio | Filter manifest for `valorant` codec and audio | H.264, audio present | h264, has_audio=True (all 126) | PASS | |
| 22 | Frame spacing uniform across PTS sample | Filter manifest for `pts_delta_min_s == pts_delta_max_s` | Uniform via POS_MSEC | CS:GO=0.03125s, Valorant=0.016667s (all 494 clips uniform) | PASS | |
| 23 | Metadata frame count equals decoded frame count | Filter manifest for `nb_frames_metadata == nb_frames_decoded` | 100% equal (0 diffs) | 494 / 494 equal (0 diffs) | PASS | |
| 24 | Pytest test suite passes | `.\venv\Scripts\python.exe -m pytest -q` | All pass | 36 passed in 2.41s | PASS | |

---

## Decisions Recorded

| # | Decision | Approved approach |
|---|----------|-------------------|
| D1 | **Valorant mixed resolutions (1080p vs 1200p)** | APPROVED with change: define each preset's ROI and mask boxes as fractions of the frame rather than fixed pixels; do not force-scale clips; overlay ROI and masks on one frame from each group for visual confirmation before batch processing; add `resolution_group` column in every output file. |
| D2 | **CS:GO Competitive label pairing** | APPROVED with change: keep all competitive clips in motion extraction (Parts 4–5); build pairing as union of (a) `meta.csv`, (b) exact stem, and (c) normalized name on prefix/round. 334 paired, 21 marked `"unlabeled"`. Exclude only unlabeled clips from Part 6. |

---

## Known limitations of this part

1. **Packet-level timestamps unverified:** `ffprobe` CLI is unavailable on PATH. Frame timestamps measured via OpenCV `CAP_PROP_POS_MSEC` report uniform intervals (`0.03125 s` and `0.016667 s`), but packet-level timestamp variation is noted as unverified per user instruction.
2. **Competitive tick alignment unverified:** Resolved pairings link clips to matching demo label files by round and player identity, but demo-tick-to-video-frame alignment remains unverified (deferred to Week 4 calibration).

---

## Evidence

| Item | Path |
|------|------|
| Probe module | [`src/nocturnum/probe.py`](file:///c:/AI%20Projects/Nocturnum/src/nocturnum/probe.py) |
| Probe script | [`scripts/probe_videos.py`](file:///c:/AI%20Projects/Nocturnum/scripts/probe_videos.py) |
| Manifest CSV | [`data/derived/manifest.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/manifest.csv) |
| Probe tests | [`tests/test_part01_probe.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_part01_probe.py) |
| Full report | [`reports/part01_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/part01_report.md) |
