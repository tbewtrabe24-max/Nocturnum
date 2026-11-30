"""scripts/benchmark_flow_candidates_controlled.py
Week 4: Controlled Benchmark of Farneback Flow Candidates across 20 Real Frames per Domain.

Benchmark specifications per review directives:
1. 20 diverse real frames sampled per domain:
   - CS:GO (W=800, H=600): 20 clips from exact_stem manifest, masked ROI
   - Valorant half-res (W=960, H=540): 20 clips from valorant combat manifest, central ROI
   - TeaPearce (W=280, H=150): 20 clips from dataset_aim_expert, central ROI
2. Shifts tested: {5, 10, 20, 30, 40, 60} px in BOTH X and Y directions (+s, -s for both).
3. Evaluates mean, worst-case, and P95 relative error per domain per shift.
4. Candidates evaluated:
   - Cand A: unscaled w=25, poly_n=7 (poly_sigma=1.5)
   - Cand B: unscaled w=25, poly_n=5 (poly_sigma=1.1)
   - Cand C: scaled-window poly_n=7 (Cand 3: TP=9, CS=25, Val=31, poly_sigma=1.5)
   - Cand D: scaled-window poly_n=5 (Cand 3: TP=9, CS=25, Val=31, poly_sigma=1.1)
   - Cand E: intermediate scaled poly_n=7 (Cand 5: TP=13, CS=33, Val=41, poly_sigma=1.5)
   - Cand F: intermediate scaled poly_n=5 (Cand 5: TP=13, CS=33, Val=41, poly_sigma=1.1)
5. TeaPearce held-out correlation (files 6..10) and isotropy:
   - Standard evaluation with fx=140, fy=100
   - Free fy/fx ratio fitting for isotropy audit
6. Check pass criteria:
   - CS:GO relative error <= 2% up to 60 px
   - Valorant relative error <= 5% up to 35 px
   - TeaPearce held-out mean r >= 0.58
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import pathlib
import sys
import cv2
import h5py
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

MOUSE_X_POSSIBLES = [
    -1000.0, -500.0, -300.0, -200.0, -100.0, -60.0, -30.0, -20.0, -10.0, -4.0, -2.0,
    -0.0, 2.0, 4.0, 10.0, 20.0, 30.0, 60.0, 100.0, 200.0, 300.0, 500.0, 1000.0,
]
MOUSE_Y_POSSIBLES = [
    -200.0, -100.0, -50.0, -20.0, -10.0, -4.0, -2.0,
    -0.0, 2.0, 4.0, 10.0, 20.0, 50.0, 100.0, 200.0,
]

FX_TP = 140.0
FY_TP = 100.0

SHIFTS = [5.0, 10.0, 20.0, 30.0, 40.0, 60.0]


def load_domain_frames() -> dict[str, list[dict]]:
    """Load 20 real diverse frames per domain."""
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    # 1. CS:GO 20 frames from 20 distinct competitive clips
    csgo_exact = manifest[manifest["label_pairing_method"] == "exact_stem"].head(20)
    csgo_frames = []
    roi_csgo = (int(0.20 * 600), int(0.75 * 600), int(0.20 * 800), int(0.80 * 800))
    for idx, row in csgo_exact.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        cap = cv2.VideoCapture(str(vid_p))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_f = min(300, total_f // 2) if total_f > 100 else total_f // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ret, frame = cap.read()
        cap.release()
        if ret:
            csgo_frames.append({
                "clip_id": vid_p.stem,
                "frame_idx": target_f,
                "frame": frame,
                "roi": roi_csgo,
            })

    # 2. Valorant 20 frames from 20 distinct combat clips (half-resolution 960x540)
    val_rows = manifest[manifest["subset"] == "valorant"].head(20)
    val_frames = []
    roi_val = (int(0.25 * 540), int(0.75 * 540), int(0.25 * 960), int(0.75 * 960))
    for idx, row in val_rows.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        cap = cv2.VideoCapture(str(vid_p))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_f = min(300, total_f // 2) if total_f > 100 else total_f // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ret, frame_full = cap.read()
        cap.release()
        if ret:
            frame_half = cv2.resize(frame_full, (frame_full.shape[1] // 2, frame_full.shape[0] // 2))
            val_frames.append({
                "clip_id": vid_p.stem,
                "frame_idx": target_f,
                "frame": frame_half,
                "roi": roi_val,
            })

    # 3. TeaPearce 20 frames from 20 distinct HDF5 files
    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))
    tp_frames = []
    roi_tp = (int(0.25 * 150), int(0.75 * 150), int(0.25 * 280), int(0.75 * 280))
    for hp in tp_files[:20]:
        with h5py.File(str(hp), "r") as f:
            frame = f["frame_500_x"][:]
            tp_frames.append({
                "clip_id": hp.stem,
                "frame_idx": 500,
                "frame": frame,
                "roi": roi_tp,
            })

    return {
        "csgo": csgo_frames,
        "valorant": val_frames,
        "teapearce": tp_frames,
    }


def evaluate_shifts_on_frames(
    frames_list: list[dict],
    shifts: list[float],
    flow_params: dict,
) -> dict:
    """Evaluate synthetic shifts across 20 frames in both X and Y directions."""
    shift_errors: dict[float, list[float]] = {s: [] for s in shifts}

    for item in frames_list:
        img = item["frame"]
        y1, y2, x1, x2 = item["roi"]
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

        roi_gray = gray[y1:y2, x1:x2]
        grad = np.abs(cv2.Sobel(roi_gray, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_gray, cv2.CV_64F, 0, 1))
        tex_mask = grad > 5.0

        for s in shifts:
            # 1. X shifts: +s, -s
            for sx in [s, -s]:
                M = np.float32([[1, 0, sx], [0, 1, 0]])
                shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                fl = cv2.calcOpticalFlowFarneback(gray, shifted, None, **flow_params)
                u = fl[y1:y2, x1:x2, 0]
                rec_u = float(np.median(u[tex_mask])) if np.sum(tex_mask) > 50 else float(np.median(u))
                rel_err_x = abs(rec_u - sx) / abs(sx)
                shift_errors[s].append(rel_err_x)

            # 2. Y shifts: +s, -s
            for sy in [s, -s]:
                M = np.float32([[1, 0, 0], [0, 1, sy]])
                shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                fl = cv2.calcOpticalFlowFarneback(gray, shifted, None, **flow_params)
                v = fl[y1:y2, x1:x2, 1]
                rec_v = float(np.median(v[tex_mask])) if np.sum(tex_mask) > 50 else float(np.median(v))
                rel_err_y = abs(rec_v - sy) / abs(sy)
                shift_errors[s].append(rel_err_y)

    summary_per_shift = {}
    for s in shifts:
        errs = np.array(shift_errors[s])
        summary_per_shift[f"shift_{int(s)}"] = {
            "shift_px": s,
            "mean_rel_error": float(np.mean(errs)),
            "worst_rel_error": float(np.max(errs)),
            "p95_rel_error": float(np.percentile(errs, 95)),
            "n_evaluations": len(errs),
        }

    return summary_per_shift


def _eval_single_tp_file(task_args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hp_str, flow_params, lag = task_args
    y1, y2 = int(0.25 * 150), int(0.75 * 150)
    x1, x2 = int(0.25 * 280), int(0.75 * 280)

    fx_l, fy_l, cx_l, cy_l = [], [], [], []
    with h5py.File(hp_str, "r") as f:
        for i in range(1, 1000):
            prev_g = cv2.cvtColor(f[f"frame_{i-1}_x"][:], cv2.COLOR_BGR2GRAY)
            curr_g = cv2.cvtColor(f[f"frame_{i}_x"][:], cv2.COLOR_BGR2GRAY)

            fl = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, **flow_params)
            roi_u = -fl[y1:y2, x1:x2, 0]
            roi_v = -fl[y1:y2, x1:x2, 1]

            roi_curr = curr_g[y1:y2, x1:x2]
            grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1))
            tex_mask = grad > 5.0
            if np.sum(tex_mask) > 50:
                med_u = float(np.median(roi_u[tex_mask]))
                med_v = float(np.median(roi_v[tex_mask]))
            else:
                med_u = float(np.median(roi_u))
                med_v = float(np.median(roi_v))

            act_idx = i - 1 if lag == -1 else i
            if 0 <= act_idx < 1000:
                y_vec = f[f"frame_{act_idx}_y"][:]
                cx = MOUSE_X_POSSIBLES[int(np.argmax(y_vec[13:36]))]
                cy = MOUSE_Y_POSSIBLES[int(np.argmax(y_vec[36:51]))]

                fx_l.append(med_u)
                fy_l.append(med_v)
                cx_l.append(cx)
                cy_l.append(cy)

    return np.array(fx_l), np.array(fy_l), np.array(cx_l), np.array(cy_l)


def eval_teapearce_parallel(
    hdf5_paths: list[pathlib.Path],
    flow_params: dict,
    lag: int = -1,
    max_workers: int = 5,
) -> dict:
    """Evaluate TeaPearce held-out correlation, gains, nominal isotropy, and free fy/fx ratio in parallel."""
    tasks = [(str(hp), flow_params, lag) for hp in hdf5_paths]
    all_fx, all_fy, all_cx, all_cy = [], [], [], []

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for fx_arr, fy_arr, cx_arr, cy_arr in executor.map(_eval_single_tp_file, tasks):
            all_fx.append(fx_arr)
            all_fy.append(fy_arr)
            all_cx.append(cx_arr)
            all_cy.append(cy_arr)

    fx_arr = np.concatenate(all_fx)
    fy_arr = np.concatenate(all_fy)
    cx_arr = np.concatenate(all_cx)
    cy_arr = np.concatenate(all_cy)

    rx = float(np.corrcoef(fx_arr, cx_arr)[0, 1])
    ry = float(np.corrcoef(fy_arr, cy_arr)[0, 1])

    # Small count linear regime (|cx| <= 30, |cy| <= 20)
    m_sm_x = np.abs(cx_arr) <= 30
    m_sm_y = np.abs(cy_arr) <= 20
    sm_gx = float(np.sum(fx_arr[m_sm_x] * cx_arr[m_sm_x]) / np.sum(cx_arr[m_sm_x]**2))
    sm_gy = float(np.sum(fy_arr[m_sm_y] * cy_arr[m_sm_y]) / np.sum(cy_arr[m_sm_y]**2))

    # Nominal FOV angles: fx=140, fy=100
    sm_dpc_x_nom = math.degrees(math.atan(sm_gx / FX_TP))
    sm_dpc_y_nom = math.degrees(math.atan(sm_gy / FY_TP))
    nominal_isotropy = sm_dpc_x_nom / sm_dpc_y_nom if sm_dpc_y_nom != 0 else 0.0

    # Free fy/fx ratio fitting:
    fitted_fy_over_fx = sm_gy / sm_gx if sm_gx != 0 else 1.0
    fitted_fy = FX_TP * fitted_fy_over_fx

    # If square pixels are assumed (fx = fy = 140 px):
    sm_dpc_y_sq = math.degrees(math.atan(sm_gy / FX_TP))
    square_pixel_isotropy = sm_dpc_x_nom / sm_dpc_y_sq if sm_dpc_y_sq != 0 else 0.0

    return {
        "corr_x": round(rx, 4),
        "corr_y": round(ry, 4),
        "mean_corr": round((rx + ry) / 2.0, 4),
        "gain_px_per_count_x": round(sm_gx, 6),
        "gain_px_per_count_y": round(sm_gy, 6),
        "raw_gain_ratio_gx_over_gy": round(sm_gx / sm_gy, 4) if sm_gy != 0 else 0.0,
        "deg_per_count_x_nom": round(sm_dpc_x_nom, 5),
        "deg_per_count_y_nom": round(sm_dpc_y_nom, 5),
        "nominal_isotropy_ratio": round(nominal_isotropy, 4),
        "fitted_fy_over_fx": round(fitted_fy_over_fx, 4),
        "fitted_fy_px": round(fitted_fy, 2),
        "square_pixel_isotropy_ratio": round(square_pixel_isotropy, 4),
    }


def main() -> None:
    print("=" * 85)
    print("Controlled Benchmark: 20 Real Frames per Domain x Shifts {5..60} px in X & Y")
    print("=" * 85)

    print("\n[Step 1] Loading 20 real frames per domain...")
    domain_frames = load_domain_frames()
    for dname, flist in domain_frames.items():
        print(f"  Loaded {len(flist)} frames for {dname}")

    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))
    held_out_tp = tp_files[5:10]

    candidates = [
        {
            "id": "unscaled_w25_p7",
            "name": "Unscaled w=25 (p7, s1.5)",
            "w_tp": 25, "w_cs": 25, "w_val": 25,
            "pn": 7, "ps": 1.5,
        },
        {
            "id": "unscaled_w25_p5",
            "name": "Unscaled w=25 (p5, s1.1)",
            "w_tp": 25, "w_cs": 25, "w_val": 25,
            "pn": 5, "ps": 1.1,
        },
        {
            "id": "scaled_cand3_p7",
            "name": "Scaled Cand 3 (TP=9, CS=25, Val=31, p7)",
            "w_tp": 9, "w_cs": 25, "w_val": 31,
            "pn": 7, "ps": 1.5,
        },
        {
            "id": "scaled_cand3_p5",
            "name": "Scaled Cand 3 (TP=9, CS=25, Val=31, p5)",
            "w_tp": 9, "w_cs": 25, "w_val": 31,
            "pn": 5, "ps": 1.1,
        },
        {
            "id": "intermediate_cand5_p7",
            "name": "Intermediate Cand 5 (TP=13, CS=33, Val=41, p7)",
            "w_tp": 13, "w_cs": 33, "w_val": 41,
            "pn": 7, "ps": 1.5,
        },
        {
            "id": "intermediate_cand5_p5",
            "name": "Intermediate Cand 5 (TP=13, CS=33, Val=41, p5)",
            "w_tp": 13, "w_cs": 33, "w_val": 41,
            "pn": 5, "ps": 1.1,
        },
    ]

    benchmark_results = []

    print("\n[Step 2] Evaluating candidates across domains and shifts...")
    for cand in candidates:
        cid = cand["id"]
        cname = cand["name"]
        pn = cand["pn"]
        ps = cand["ps"]
        print(f"\n--- Running Candidate: {cname} ---")

        params_tp = {"pyr_scale": 0.5, "levels": 5, "winsize": cand["w_tp"], "iterations": 3, "poly_n": pn, "poly_sigma": ps, "flags": 0}
        params_csgo = {"pyr_scale": 0.5, "levels": 5, "winsize": cand["w_cs"], "iterations": 3, "poly_n": pn, "poly_sigma": ps, "flags": 0}
        params_val = {"pyr_scale": 0.5, "levels": 5, "winsize": cand["w_val"], "iterations": 3, "poly_n": pn, "poly_sigma": ps, "flags": 0}

        print("  Evaluating TeaPearce held-out calibration & isotropy (parallel)...")
        tp_calib = eval_teapearce_parallel(held_out_tp, params_tp, lag=-1, max_workers=5)
        print(f"    Held-out: rx={tp_calib['corr_x']}, ry={tp_calib['corr_y']}, mean_r={tp_calib['mean_corr']}, nom_isotropy={tp_calib['nominal_isotropy_ratio']}")
        print(f"    Raw gain ratio gx/gy = {tp_calib['raw_gain_ratio_gx_over_gy']}, Fitted fy/fx = {tp_calib['fitted_fy_over_fx']} (fy = {tp_calib['fitted_fy_px']} px)")

        print("  Evaluating 20 frames CS:GO shifts...")
        shift_eval_csgo = evaluate_shifts_on_frames(domain_frames["csgo"], SHIFTS, params_csgo)

        print("  Evaluating 20 frames Valorant shifts...")
        shift_eval_val = evaluate_shifts_on_frames(domain_frames["valorant"], SHIFTS, params_val)

        print("  Evaluating 20 frames TeaPearce shifts...")
        shift_eval_tp = evaluate_shifts_on_frames(domain_frames["teapearce"], SHIFTS, params_tp)

        # Pass criteria:
        # CS:GO error <= 2% up to 60 px
        csgo_pass = all(shift_eval_csgo[f"shift_{int(s)}"]["mean_rel_error"] <= 0.02 for s in SHIFTS)
        # Valorant error <= 5% up to 35 px (evaluated on shifts 5, 10, 20, 30)
        val_pass = all(shift_eval_val[f"shift_{int(s)}"]["mean_rel_error"] <= 0.05 for s in [5.0, 10.0, 20.0, 30.0])
        # TeaPearce held-out mean r >= 0.58
        tp_pass = tp_calib["mean_corr"] >= 0.58

        all_pass = csgo_pass and val_pass and tp_pass

        cand_record = {
            "candidate_id": cid,
            "candidate_name": cname,
            "winsize_tp": cand["w_tp"],
            "winsize_csgo": cand["w_cs"],
            "winsize_val": cand["w_val"],
            "poly_n": pn,
            "poly_sigma": ps,
            "teapearce_calibration": tp_calib,
            "shift_errors_csgo": shift_eval_csgo,
            "shift_errors_valorant": shift_eval_val,
            "shift_errors_teapearce": shift_eval_tp,
            "pass_criteria": {
                "csgo_pass_le_2pct_to_60px": csgo_pass,
                "valorant_pass_le_5pct_to_35px": val_pass,
                "teapearce_pass_r_ge_058": tp_pass,
                "all_pass": all_pass,
            },
        }
        benchmark_results.append(cand_record)

    out_json = _REPO_ROOT / "reports" / "week4" / "controlled_flow_benchmark_audit.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"benchmark_results": benchmark_results}, f, indent=2)
    print(f"\n[Saved] Controlled benchmark results written to: {out_json}")

    print("\n" + "=" * 125)
    print("CONTROLLED BENCHMARK SUMMARY TABLE (20 Real Frames per Domain)")
    print("=" * 125)
    print(f"{'Candidate':<32} | {'TP r':<6} | {'Isot':<6} | {'CSGO Mean Err (5/30/60px)':<26} | {'Val Mean Err (5/20/30px)':<25} | {'Pass?':<6}")
    print("-" * 125)
    for res in benchmark_results:
        cname = res["candidate_name"]
        tp_r = res["teapearce_calibration"]["mean_corr"]
        isot = res["teapearce_calibration"]["nominal_isotropy_ratio"]
        cs = res["shift_errors_csgo"]
        val = res["shift_errors_valorant"]
        cs_str = f"{cs['shift_5']['mean_rel_error']*100:.2f}% / {cs['shift_30']['mean_rel_error']*100:.2f}% / {cs['shift_60']['mean_rel_error']*100:.2f}%"
        val_str = f"{val['shift_5']['mean_rel_error']*100:.2f}% / {val['shift_20']['mean_rel_error']*100:.2f}% / {val['shift_30']['mean_rel_error']*100:.2f}%"
        p_str = "PASS" if res["pass_criteria"]["all_pass"] else "FAIL"
        print(f"{cname:<32} | {tp_r:<6.4f} | {isot:<6.4f} | {cs_str:<26} | {val_str:<25} | {p_str:<6}")
    print("=" * 125)


if __name__ == "__main__":
    main()
