"""
scripts/inspect_hdf5.py
Task 4: Inspect one aim-expert HDF5 file.
Outputs to reports/week1/: hdf5_report.md, frame_0.png, frame_500.png, frame_999.png
Run from repo root:
    python scripts/inspect_hdf5.py
"""
import sys, pathlib, io
import h5py
import numpy as np
import cv2

ROOT       = pathlib.Path(__file__).parent.parent
HDF5_FILE  = ROOT / "dataset_aim_expert" / "hdf5_aim_july2021_expert_1.hdf5"
REPORT_DIR = ROOT / "reports" / "week1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_MD  = REPORT_DIR / "hdf5_report.md"

lines = []
def p(s=""):
    lines.append(s + "\n")
    print(s)

p(f"# HDF5 Inspection Report")
p(f"File: `{HDF5_FILE.name}`\n")

with h5py.File(str(HDF5_FILE), "r") as f:

    # ── 1. Key count and pattern ─────────────────────────────────────────────
    all_keys = list(f.keys())
    total_keys = len(all_keys)
    p(f"## 1. Key Structure\n")
    p(f"- Total keys: **{total_keys}**")

    # Classify by suffix
    suffixes = {}
    for k in all_keys:
        parts = k.rsplit("_", 1)
        suffix = parts[-1] if len(parts) == 2 else k
        suffixes.setdefault(suffix, []).append(k)
    p(f"- Suffix groups: {list(suffixes.keys())}")

    # Max frame index
    frame_indices = []
    for k in all_keys:
        # pattern: frame_<i>_<suffix>
        parts = k.split("_")
        if len(parts) >= 3 and parts[0] == "frame" and parts[1].isdigit():
            frame_indices.append(int(parts[1]))
    if frame_indices:
        p(f"- Frame indices range: 0 – {max(frame_indices)}")
        p(f"- Unique frame indices: {len(set(frame_indices))}")

    p(f"\nPattern: `frame_<i>_x`, `frame_<i>_xaux`, `frame_<i>_y`, `frame_<i>_helperarr`")
    p(f"where i = 0 .. {max(frame_indices) if frame_indices else '?'}\n")

    # ── 2. frame_0 inspection for each type ──────────────────────────────────
    p(f"## 2. frame_0 Details\n")
    p(f"| Key | Shape | Dtype | Attrs |")
    p(f"|---|---|---|---|")
    for suffix in ["x", "xaux", "y", "helperarr"]:
        key = f"frame_0_{suffix}"
        if key in f:
            ds = f[key]
            shape = ds.shape
            dtype = ds.dtype
            attrs = dict(ds.attrs)
            p(f"| {key} | {shape} | {dtype} | {attrs} |")
        else:
            p(f"| {key} | NOT FOUND | – | – |")
    p("")

    # ── 3. Frame resolution and channel order ────────────────────────────────
    p(f"## 3. Frame Content (x key)\n")
    x0 = f["frame_0_x"][()]
    p(f"- Raw shape: {x0.shape}, dtype: {x0.dtype}")

    img_decoded = None
    if x0.ndim == 1:
        # Likely encoded bytes (JPEG/PNG)
        buf = x0.tobytes()
        arr = np.frombuffer(buf, dtype=np.uint8)
        img_decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_decoded is not None:
            p(f"- **Encoded image** (1-D bytes). Decoded shape: {img_decoded.shape} (H×W×C, BGR)")
            p(f"- Resolution: {img_decoded.shape[1]}×{img_decoded.shape[0]} px")
            p(f"- Channel order: BGR (OpenCV default)")
        else:
            p(f"- 1-D array, cv2.imdecode failed → raw byte format unknown")
    elif x0.ndim == 3:
        p(f"- Raw pixel array. Shape = H×W×C = {x0.shape}")
        p(f"- Assumed channel order: BGR (OpenCV standard) or RGB – inspect manually")
        img_decoded = x0
    elif x0.ndim == 2:
        p(f"- Grayscale raw pixel array. Shape = {x0.shape}")
        img_decoded = x0
    else:
        p(f"- Unknown layout: ndim={x0.ndim}")
    p("")

    # ── 4. y vector analysis ─────────────────────────────────────────────────
    p(f"## 4. Label Vector (y key) Analysis\n")
    y0 = f["frame_0_y"][()]
    y_len = len(y0)
    p(f"- frame_0_y length: **{y_len}**")
    p(f"- dtype: {y0.dtype}")
    p(f"- values: {y0[:20]} …\n")

    # Scan many frames to find which indices are ever non-zero
    N_SCAN = min(200, max(frame_indices) + 1 if frame_indices else 0)
    ever_active = np.zeros(y_len, dtype=bool)
    max_per_idx = np.zeros(y_len, dtype=float)
    min_per_idx = np.full(y_len, np.inf)

    for i in range(N_SCAN):
        key = f"frame_{i}_y"
        if key in f:
            yv = f[key][()].astype(float)
            ever_active |= (yv != 0)
            max_per_idx = np.maximum(max_per_idx, yv)
            min_per_idx = np.minimum(min_per_idx, yv)

    active_indices = np.where(ever_active)[0].tolist()
    p(f"Scanned {N_SCAN} frames. Active (ever non-zero) indices: {active_indices[:60]}")
    p(f"Total active indices: {len(active_indices)}\n")

    # Find contiguous runs in active indices
    def find_runs(indices):
        if not indices:
            return []
        runs = []
        start = indices[0]
        end   = indices[0]
        for idx in indices[1:]:
            if idx == end + 1:
                end = idx
            else:
                runs.append((start, end))
                start = idx
                end   = idx
        runs.append((start, end))
        return runs

    runs = find_runs(active_indices)
    p(f"Contiguous active index runs (start, end, length):")
    for (s, e) in runs:
        p(f"  [{s}, {e}] → {e - s + 1} indices")
    p("")

    # Documented layout: keys_pressed_onehot, Lclicks, Rclicks, mouse_x_onehot, mouse_y_onehot
    # Try to infer segment sizes from active runs
    # mouse onehots should be at the end
    p("### Segment inference\n")
    p("Documented segment order: `[keys_pressed_onehot | Lclicks_onehot | Rclicks_onehot | mouse_x_onehot | mouse_y_onehot]`")
    p(f"Total vector length: {y_len}")

    # Report max values per index to infer one-hot vs float
    p(f"\nMax value per index across {N_SCAN} frames (first 30 active):")
    for idx in active_indices[:30]:
        p(f"  idx {idx:4d}: max={max_per_idx[idx]:.3f}, min={min_per_idx[idx]:.3f}")

    # Check if values are binary (0/1 onehot) or graded
    unique_vals = set()
    for i in range(N_SCAN):
        key = f"frame_{i}_y"
        if key in f:
            yv = f[key][()].astype(float)
            unique_vals.update(np.unique(yv).tolist())
            if len(unique_vals) > 20:
                break

    p(f"\nUnique values seen in y vectors (first scan): {sorted(list(unique_vals))[:20]}")
    if set(unique_vals).issubset({0.0, 1.0}):
        p("→ Binary one-hot only")
    else:
        p("→ Contains non-binary values (may be float-encoded)")

    # Attempt to infer mouse bin count from last two runs
    if len(runs) >= 2:
        mx_run_len = runs[-2][1] - runs[-2][0] + 1
        my_run_len = runs[-1][1] - runs[-1][0] + 1
        p(f"\nLast two active runs (candidate mouse_x and mouse_y onehots):")
        p(f"  mouse_x_onehot candidate: indices {runs[-2][0]}–{runs[-2][1]}, length {mx_run_len}")
        p(f"  mouse_y_onehot candidate: indices {runs[-1][0]}–{runs[-1][1]}, length {my_run_len}")
        p(f"\nMouse binning: if the above lengths correspond to equal-spaced bins:")
        p(f"  mouse_x bins = {mx_run_len} → ±180° range → {360/mx_run_len:.2f}°/bin" if mx_run_len > 0 else "")
        p(f"  mouse_y bins = {my_run_len} → ±90° range → {180/my_run_len:.2f}°/bin" if my_run_len > 0 else "")
    else:
        p("\nCould not infer mouse onehot segment from active-index runs.")
        p("Manual inspection required to determine segment boundaries.")

    p("")

    # ── 5. Save sample frames ────────────────────────────────────────────────
    p(f"## 5. Sample Frames\n")
    max_fi = max(frame_indices) if frame_indices else 0
    sample_frames = [0, min(500, max_fi), max_fi]

    for fi in sample_frames:
        key = f"frame_{fi}_x"
        if key not in f:
            p(f"- frame {fi}: key not found")
            continue
        xdata = f[key][()]
        img = None
        if xdata.ndim == 1:
            buf = xdata.tobytes()
            arr = np.frombuffer(buf, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif xdata.ndim == 3:
            img = xdata.copy()
            if img.dtype != np.uint8:
                img = ((img - img.min()) / (img.ptp() + 1e-9) * 255).astype(np.uint8)
        elif xdata.ndim == 2:
            img = xdata.copy()
            if img.dtype != np.uint8:
                img = ((img - img.min()) / (img.ptp() + 1e-9) * 255).astype(np.uint8)

        if img is not None:
            out_path = REPORT_DIR / f"frame_{fi}.png"
            cv2.imwrite(str(out_path), img)
            h, w = (img.shape[:2] if img.ndim >= 2 else ("?", "?"))
            p(f"- frame {fi}: saved → `{out_path.name}` ({w}×{h} px)")
        else:
            p(f"- frame {fi}: could not decode/save image")

    p("")
    p("## 6. Optical Flow Adequacy\n")
    if img_decoded is not None and hasattr(img_decoded, "shape"):
        h = img_decoded.shape[0] if img_decoded.ndim >= 2 else "?"
        w = img_decoded.shape[1] if img_decoded.ndim >= 2 else "?"
        p(f"Frame resolution: **{w}×{h}**")
        if isinstance(w, int) and isinstance(h, int):
            if w >= 320 and h >= 240:
                p("Resolution is adequate for optical-flow estimation (≥ 320×240).")
            else:
                p("Resolution may be too low for robust optical-flow estimation.")
    else:
        p("Could not determine resolution.")

REPORT_MD.write_text("".join(lines), encoding="utf-8")
print(f"\nReport written → {REPORT_MD}")
print("Done.")
