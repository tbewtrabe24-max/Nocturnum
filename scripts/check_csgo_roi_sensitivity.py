"""scripts/check_csgo_roi_sensitivity.py
Sensitivity check comparing CS:GO ROI Option A (0.20, 0.70, 0.22, 0.78)
vs Option B (0.20, 0.75, 0.20, 0.80) across 3 clean and 3 cheat CS:GO clips.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import cv2
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.extract_scalar_flow_features import FLOW_PARAMS_CSGO, V_FLOOR_NORM

ROI_OPTION_A = (0.20, 0.70, 0.22, 0.78)  # Proposed 16:9 preset
ROI_OPTION_B = (0.20, 0.75, 0.20, 0.80)  # Clean baseline preset

CANONICAL_WIDTH = 800

PRIMARY_TEST_CLIPS = [
    {
        "type": "clean",
        "clip_id": "csgo_exp_expert_1654766145",
        "path": pathlib.Path(r"C:\AI Projects\Nocturnum\csgo_competitive_dataset\data\data\expert_1654766145.mp4"),
    },
    {
        "type": "clean",
        "clip_id": "csgo_comp_dust2_p1",
        "path": pathlib.Path(r"C:\AI Projects\Nocturnum\csgo_competitive_dataset\data\data\g151-c-20220402212855368210429_de_dust2_round10_t_tick_99900_107913_player_76561198146323670.mp4"),
    },
    {
        "type": "clean",
        "clip_id": "csgo_comp_dust2_p2",
        "path": pathlib.Path(r"C:\AI Projects\Nocturnum\csgo_competitive_dataset\data\data\g151-c-20220402212855368210429_de_dust2_round10_t_tick_99900_116602_player_76561198355750091.mp4"),
    },
    {
        "type": "cheat",
        "clip_id": "cheat_csgo_01",
        "path": _REPO_ROOT / "data" / "cheat_clips" / "csgo" / "plt-cl-ev-27f899cddaa8_720.mp4",
    },
    {
        "type": "cheat",
        "clip_id": "cheat_csgo_02",
        "path": _REPO_ROOT / "data" / "cheat_clips" / "csgo" / "plt-cl-ev-bfefd19a8b5a_720.mp4",
    },
    {
        "type": "cheat",
        "clip_id": "cheat_csgo_03",
        "path": _REPO_ROOT / "data" / "cheat_clips" / "csgo" / "Probably-The-Worst-SnapYT.App.mp4",
    },
]

DIAGNOSTIC_CLIPS = [
    {
        "type": "cheat_telecine_raw",
        "clip_id": "cheat_csgo_05_raw",
        "path": _REPO_ROOT / "data" / "cheat_clips" / "csgo" / "flush1.mp4",
    },
]


def evaluate_clip_roi_sensitivity(vpath: pathlib.Path, start_frame: int = 60, max_frames: int = 250) -> dict:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {vpath}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    proc_w = CANONICAL_WIDTH
    proc_h = int(round(orig_h * (proc_w / orig_w)))

    y1_A, y2_A = int(ROI_OPTION_A[0] * proc_h), int(ROI_OPTION_A[1] * proc_h)
    x1_A, x2_A = int(ROI_OPTION_A[2] * proc_w), int(ROI_OPTION_A[3] * proc_w)

    y1_B, y2_B = int(ROI_OPTION_B[0] * proc_h), int(ROI_OPTION_B[1] * proc_h)
    x1_B, x2_B = int(ROI_OPTION_B[2] * proc_w), int(ROI_OPTION_B[3] * proc_w)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Cannot read frame at {start_frame} in {vpath}")

    prev = cv2.resize(prev, (proc_w, proc_h), interpolation=cv2.INTER_AREA if proc_w < orig_w else cv2.INTER_LINEAR)
    prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    vels_A = []
    vels_B = []

    for _ in range(max_frames):
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        curr = cv2.resize(curr, (proc_w, proc_h), interpolation=cv2.INTER_AREA if proc_w < orig_w else cv2.INTER_LINEAR)
        curr_g = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

        fl = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, **FLOW_PARAMS_CSGO)

        # Slice Option A
        roi_fl_A = fl[y1_A:y2_A, x1_A:x2_A]
        roi_curr_A = curr_g[y1_A:y2_A, x1_A:x2_A]
        grad_A = np.abs(cv2.Sobel(roi_curr_A, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr_A, cv2.CV_64F, 0, 1))
        tex_mask_A = grad_A > 5.0
        u_A = -roi_fl_A[..., 0]
        v_A = -roi_fl_A[..., 1]
        eval_u_A = u_A[tex_mask_A] if np.sum(tex_mask_A) > 100 else u_A
        eval_v_A = v_A[tex_mask_A] if np.sum(tex_mask_A) > 100 else v_A
        med_u_A = float(np.median(eval_u_A))
        med_v_A = float(np.median(eval_v_A))
        mag_A = math.sqrt(med_u_A**2 + med_v_A**2) / float(proc_w)

        # Slice Option B
        roi_fl_B = fl[y1_B:y2_B, x1_B:x2_B]
        roi_curr_B = curr_g[y1_B:y2_B, x1_B:x2_B]
        grad_B = np.abs(cv2.Sobel(roi_curr_B, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr_B, cv2.CV_64F, 0, 1))
        tex_mask_B = grad_B > 5.0
        u_B = -roi_fl_B[..., 0]
        v_B = -roi_fl_B[..., 1]
        eval_u_B = u_B[tex_mask_B] if np.sum(tex_mask_B) > 100 else u_B
        eval_v_B = v_B[tex_mask_B] if np.sum(tex_mask_B) > 100 else v_B
        med_u_B = float(np.median(eval_u_B))
        med_v_B = float(np.median(eval_v_B))
        mag_B = math.sqrt(med_u_B**2 + med_v_B**2) / float(proc_w)

        vels_A.append(mag_A)
        vels_B.append(mag_B)

        prev_g = curr_g

    cap.release()

    arr_A = np.array(vels_A)
    arr_B = np.array(vels_B)

    moving_mask = (arr_A > V_FLOOR_NORM) | (arr_B > V_FLOOR_NORM)
    if np.sum(moving_mask) < 20:
        moving_mask = np.ones(len(arr_A), dtype=bool)

    m_A = arr_A[moving_mask]
    m_B = arr_B[moving_mask]

    r_val = float(np.corrcoef(m_A, m_B)[0, 1]) if len(m_A) > 1 and np.std(m_A) > 0 and np.std(m_B) > 0 else 1.0
    mean_A = float(np.mean(m_A))
    mean_B = float(np.mean(m_B))
    mean_ratio = float(mean_A / mean_B) if mean_B > 0 else 1.0
    ratio_diff_pct = abs(mean_ratio - 1.0) * 100.0

    return {
        "frames_evaluated": len(arr_A),
        "moving_frames": int(np.sum(moving_mask)),
        "pearson_r": round(float(r_val), 5),
        "mean_v_option_a": round(mean_A, 6),
        "mean_v_option_b": round(mean_B, 6),
        "mean_ratio_A_over_B": round(mean_ratio, 5),
        "ratio_diff_pct": round(ratio_diff_pct, 2),
        "passes_correlation_gate": bool(r_val >= 0.95),
        "passes_ratio_gate": bool(0.95 <= mean_ratio <= 1.05),
    }


def main():
    print("=" * 85)
    print("CS:GO ROI Option A vs Option B Sensitivity Check")
    print(f"Option A: {ROI_OPTION_A} (16:9 preset)")
    print(f"Option B: {ROI_OPTION_B} (clean baseline preset)")
    print("=" * 85)

    primary_results = {}
    primary_all_passed = True

    for item in PRIMARY_TEST_CLIPS:
        cid = item["clip_id"]
        ctype = item["type"]
        vpath = item["path"]
        metrics = evaluate_clip_roi_sensitivity(vpath, start_frame=60, max_frames=250)
        metrics["type"] = ctype
        metrics["clip_id"] = cid
        metrics["filename"] = vpath.name
        primary_results[cid] = metrics

        passed = metrics["passes_correlation_gate"] and metrics["passes_ratio_gate"]
        if not passed:
            primary_all_passed = False

        status_str = "PASS" if passed else "FAIL"
        print(f"  [{status_str}] {cid:25} ({vpath.name:30}): r = {metrics['pearson_r']:.4f}, ratio = {metrics['mean_ratio_A_over_B']:.4f} (diff = {metrics['ratio_diff_pct']:.2f}%)")

    # Diagnostic clip
    diag_results = {}
    for item in DIAGNOSTIC_CLIPS:
        cid = item["clip_id"]
        vpath = item["path"]
        metrics = evaluate_clip_roi_sensitivity(vpath, start_frame=60, max_frames=250)
        metrics["type"] = item["type"]
        metrics["clip_id"] = cid
        metrics["filename"] = vpath.name
        diag_results[cid] = metrics
        print(f"  [DIAGNOSTIC] {cid:25} ({vpath.name:30}): r = {metrics['pearson_r']:.4f}, ratio = {metrics['mean_ratio_A_over_B']:.4f} (diff = {metrics['ratio_diff_pct']:.2f}%)")

    clean_rs = [m["pearson_r"] for m in primary_results.values() if m["type"] == "clean"]
    clean_ratios = [m["mean_ratio_A_over_B"] for m in primary_results.values() if m["type"] == "clean"]
    cheat_rs = [m["pearson_r"] for m in primary_results.values() if m["type"] == "cheat"]
    cheat_ratios = [m["mean_ratio_A_over_B"] for m in primary_results.values() if m["type"] == "cheat"]

    summary = {
        "timestamp": str(pathlib.Path().stat().st_mtime),
        "primary_all_passed": primary_all_passed,
        "clean_aggregate": {
            "mean_r": round(float(np.mean(clean_rs)), 5),
            "min_r": round(float(np.min(clean_rs)), 5),
            "mean_ratio": round(float(np.mean(clean_ratios)), 5),
            "max_ratio_diff_pct": round(float(max(abs(r - 1.0) * 100 for r in clean_ratios)), 2),
        },
        "cheat_aggregate": {
            "mean_r": round(float(np.mean(cheat_rs)), 5),
            "min_r": round(float(np.min(cheat_rs)), 5),
            "mean_ratio": round(float(np.mean(cheat_ratios)), 5),
            "max_ratio_diff_pct": round(float(max(abs(r - 1.0) * 100 for r in cheat_ratios)), 2),
        },
        "primary_clips": primary_results,
        "diagnostic_clips": diag_results,
    }

    out_json = _REPO_ROOT / "reports" / "week5" / "csgo_roi_sensitivity_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 85)
    print("SENSITIVITY CHECK SUMMARY:")
    print(f"Primary Status: {'PASS (Safe to proceed with Option A)' if primary_all_passed else 'FAIL'}")
    print(f"Clean CS:GO Aggregate: mean r = {summary['clean_aggregate']['mean_r']:.4f}, mean ratio = {summary['clean_aggregate']['mean_ratio']:.4f}")
    print(f"Cheat CS:GO Aggregate: mean r = {summary['cheat_aggregate']['mean_r']:.4f}, mean ratio = {summary['cheat_aggregate']['mean_ratio']:.4f}")
    print(f"Results written to: {out_json}")
    print("=" * 85)


if __name__ == "__main__":
    main()
