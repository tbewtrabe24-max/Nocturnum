"""scripts/rescore_benchmark_pipeline_filter.py
Re-score controlled benchmark using the pipeline's own low_texture and scene_cut filter.

Pipeline filter definition (from scripts/extract_scalar_flow_features.py):
  lap_var = float(cv2.Laplacian(roi_curr, cv2.CV_64F).var())
  low_texture = bool(lap_var < 30.0)
  mean_diff = abs(float(np.mean(shifted)) - float(np.mean(gray)))
  scene_cut = bool(mean_diff > 25.0)
Filtered population: (~low_texture) & (~scene_cut).

Evaluates:
  - CS:GO: w=25, poly_n=7, poly_sigma=1.5
  - Valorant: w=31, poly_n=5, poly_sigma=1.1
  - TeaPearce: w=25, poly_n=7, poly_sigma=1.5
Shifts: [5, 10, 20, 30, 40, 60] px in +/- X and +/- Y.
Reports mean, median, worst-case relative error, and pre-set criteria check.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import cv2
import h5py
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

SHIFTS = [5.0, 10.0, 20.0, 30.0, 40.0, 60.0]


def rescore_domain(
    frames_data: list[dict],
    shifts: list[float],
    flow_params: dict,
    domain_name: str,
) -> dict:
    """Evaluate shifts and filter using pipeline's own lap_var and scene_cut."""
    clean_shift_errors: dict[float, list[float]] = {s: [] for s in shifts}
    total_frames = len(frames_data)
    valid_frames_count = 0
    excluded_frames = []

    for item in frames_data:
        img = item["frame"]
        y1, y2, x1, x2 = item["roi"]
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

        roi_curr = gray[y1:y2, x1:x2]
        lap_var = float(cv2.Laplacian(roi_curr, cv2.CV_64F).var())
        is_low_texture = bool(lap_var < 30.0)

        if is_low_texture:
            excluded_frames.append({
                "clip_id": item["clip_id"],
                "lap_var": round(lap_var, 2),
                "reason": "low_texture (lap_var < 30.0)",
            })
            continue

        valid_frames_count += 1
        grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1))
        tex_mask = grad > 5.0

        for s in shifts:
            # 1. X shifts: +s, -s
            for sx in [s, -s]:
                M = np.float32([[1, 0, sx], [0, 1, 0]])
                shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                mean_diff = abs(float(np.mean(shifted)) - float(np.mean(gray)))
                if mean_diff > 25.0:
                    continue  # scene_cut filter
                fl = cv2.calcOpticalFlowFarneback(gray, shifted, None, **flow_params)
                u = fl[y1:y2, x1:x2, 0]
                rec_u = float(np.median(u[tex_mask])) if np.sum(tex_mask) > 50 else float(np.median(u))
                clean_shift_errors[s].append(abs(rec_u - sx) / abs(sx))

            # 2. Y shifts: +s, -s
            for sy in [s, -s]:
                M = np.float32([[1, 0, 0], [0, 1, sy]])
                shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                mean_diff = abs(float(np.mean(shifted)) - float(np.mean(gray)))
                if mean_diff > 25.0:
                    continue
                fl = cv2.calcOpticalFlowFarneback(gray, shifted, None, **flow_params)
                v = fl[y1:y2, x1:x2, 1]
                rec_v = float(np.median(v[tex_mask])) if np.sum(tex_mask) > 50 else float(np.median(v))
                clean_shift_errors[s].append(abs(rec_v - sy) / abs(sy))

    summary_per_shift = {}
    for s in shifts:
        errs = np.array(clean_shift_errors[s])
        summary_per_shift[f"shift_{int(s)}"] = {
            "shift_px": s,
            "mean_rel_error": float(np.mean(errs)) if len(errs) > 0 else 0.0,
            "median_rel_error": float(np.median(errs)) if len(errs) > 0 else 0.0,
            "worst_rel_error": float(np.max(errs)) if len(errs) > 0 else 0.0,
            "p95_rel_error": float(np.percentile(errs, 95)) if len(errs) > 0 else 0.0,
            "n_evaluations": len(errs),
        }

    return {
        "domain": domain_name,
        "total_frames_sampled": total_frames,
        "valid_filtered_frames": valid_frames_count,
        "filter_retention_pct": round(valid_frames_count / total_frames * 100, 2),
        "excluded_frames": excluded_frames,
        "shifts_summary": summary_per_shift,
    }


def main() -> None:
    print("=" * 85)
    print("Re-scoring Controlled Benchmark with Pipeline's (~low_texture & ~scene_cut) Filter")
    print("=" * 85)

    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    # 1. Load CS:GO 20 frames
    csgo_exact = manifest[manifest["label_pairing_method"] == "exact_stem"].head(20)
    csgo_frames = []
    roi_csgo = (int(0.20 * 600), int(0.75 * 600), int(0.20 * 800), int(0.80 * 800))
    for _, row in csgo_exact.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        cap = cv2.VideoCapture(str(vid_p))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tf = min(300, tot // 2) if tot > 100 else tot // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, tf)
        ret, frame = cap.read()
        cap.release()
        if ret:
            csgo_frames.append({"clip_id": vid_p.stem, "frame": frame, "roi": roi_csgo})

    # 2. Load Valorant 20 frames (half-res)
    val_rows = manifest[manifest["subset"] == "valorant"].head(20)
    val_frames = []
    roi_val = (int(0.25 * 540), int(0.75 * 540), int(0.25 * 960), int(0.75 * 960))
    for _, row in val_rows.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        cap = cv2.VideoCapture(str(vid_p))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tf = min(300, tot // 2) if tot > 100 else tot // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, tf)
        ret, frame_full = cap.read()
        cap.release()
        if ret:
            fh = cv2.resize(frame_full, (frame_full.shape[1] // 2, frame_full.shape[0] // 2))
            val_frames.append({"clip_id": vid_p.stem, "frame": fh, "roi": roi_val})

    # 3. Load TeaPearce 20 frames
    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))[:20]
    tp_frames = []
    roi_tp = (int(0.25 * 150), int(0.75 * 150), int(0.25 * 280), int(0.75 * 280))
    for hp in tp_files:
        with h5py.File(str(hp), "r") as f:
            frame = f["frame_500_x"][:]
            tp_frames.append({"clip_id": hp.stem, "frame": frame, "roi": roi_tp})

    # Flow params per accepted domain estimator
    params_csgo = {"pyr_scale": 0.5, "levels": 5, "winsize": 25, "iterations": 3, "poly_n": 7, "poly_sigma": 1.5, "flags": 0}
    params_val = {"pyr_scale": 0.5, "levels": 5, "winsize": 31, "iterations": 3, "poly_n": 5, "poly_sigma": 1.1, "flags": 0}
    params_tp = {"pyr_scale": 0.5, "levels": 5, "winsize": 25, "iterations": 3, "poly_n": 7, "poly_sigma": 1.5, "flags": 0}

    print("\nRunning pipeline-filtered re-score...")
    res_csgo = rescore_domain(csgo_frames, SHIFTS, params_csgo, "csgo")
    res_val = rescore_domain(val_frames, SHIFTS, params_val, "valorant")
    res_tp = rescore_domain(tp_frames, SHIFTS, params_tp, "teapearce")

    # Check pre-set criteria:
    # CS:GO <= 2% up to 60 px on filtered population
    # Check mean, median, worst-case
    csgo_s_up_to_60 = [res_csgo["shifts_summary"][f"shift_{int(s)}"] for s in SHIFTS]
    csgo_mean_max_to_60 = max(s["mean_rel_error"] for s in csgo_s_up_to_60)
    csgo_med_max_to_60 = max(s["median_rel_error"] for s in csgo_s_up_to_60)
    csgo_worst_to_60 = max(s["worst_rel_error"] for s in csgo_s_up_to_60)
    csgo_pass_criteria = csgo_mean_max_to_60 <= 0.02

    # Valorant <= 5% up to 35 px (evaluated on shifts 5, 10, 20, 30 px)
    val_s_to_35 = [res_val["shifts_summary"][f"shift_{int(s)}"] for s in [5.0, 10.0, 20.0, 30.0]]
    val_mean_max_to_35 = max(s["mean_rel_error"] for s in val_s_to_35)
    val_med_max_to_35 = max(s["median_rel_error"] for s in val_s_to_35)
    val_worst_to_35 = max(s["worst_rel_error"] for s in val_s_to_35)
    val_pass_criteria = val_mean_max_to_35 <= 0.05

    output_data = {
        "pipeline_filter_definition": {
            "low_texture": "cv2.Laplacian(roi, cv2.CV_64F).var() < 30.0",
            "scene_cut": "abs(mean(shifted) - mean(gray)) > 25.0",
        },
        "results": {
            "csgo": res_csgo,
            "valorant": res_val,
            "teapearce": res_tp,
        },
        "criteria_checks": {
            "csgo_criterion_le_2pct_to_60px": {
                "max_mean_rel_error_to_60px": round(csgo_mean_max_to_60 * 100, 3),
                "max_median_rel_error_to_60px": round(csgo_med_max_to_60 * 100, 3),
                "worst_case_error_to_60px": round(csgo_worst_to_60 * 100, 3),
                "passed_on_filtered_mean": csgo_pass_criteria,
                "passed_on_filtered_median": csgo_med_max_to_60 <= 0.02,
            },
            "valorant_criterion_le_5pct_to_35px": {
                "max_mean_rel_error_to_35px": round(val_mean_max_to_35 * 100, 3),
                "max_median_rel_error_to_35px": round(val_med_max_to_35 * 100, 3),
                "worst_case_error_to_35px": round(val_worst_to_35 * 100, 3),
                "passed_on_filtered_mean": val_pass_criteria,
                "passed_on_filtered_median": val_med_max_to_35 <= 0.05,
            },
        },
    }

    out_p = _REPO_ROOT / "reports" / "week4" / "rescored_pipeline_filter_benchmark.json"
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    print(f"\n[Saved] Re-scored benchmark saved to: {out_p}")

    # Print summary table
    print("\n" + "=" * 115)
    print("PIPELINE-FILTERED BENCHMARK RE-SCORE (Filtered: ~low_texture & ~scene_cut)")
    print("=" * 115)
    for dom_key in ["csgo", "valorant", "teapearce"]:
        dres = output_data["results"][dom_key]
        print(f"\n--- {dom_key.upper()} (Valid Frames: {dres['valid_filtered_frames']} / {dres['total_frames_sampled']}) ---")
        print(f"{'Shift':<8} | {'Mean Error':<12} | {'Median Error':<14} | {'Worst Case Error':<18} | {'P95 Error':<12}")
        print("-" * 75)
        for s in SHIFTS:
            srec = dres["shifts_summary"][f"shift_{int(s)}"]
            print(f"{int(s):<3} px   | {srec['mean_rel_error']*100:<10.2f}% | {srec['median_rel_error']*100:<12.2f}% | {srec['worst_rel_error']*100:<16.2f}% | {srec['p95_rel_error']*100:<10.2f}%")
    print("=" * 115)


if __name__ == "__main__":
    main()
