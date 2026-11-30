"""scripts/audit_scaled_flow_candidates.py
Evaluate frame-size-scaled Farneback optical flow settings across TeaPearce and synthetic shifts.

Candidates scale winsize proportionally with frame width W:
  winsize(W) = round_odd(k * W)
All candidates use pyr_scale=0.5, levels=5, iterations=3, flags=0.
Metrics evaluated:
  - TeaPearce held-out correlation (files 6..10): rx, ry, mean(rx, ry)
  - TeaPearce X/Y isotropy: ratio gx / gy for small-count regime (|cx| <= 30, |cy| <= 20)
  - Synthetic large-shift recovery across all 3 domains at each domain's scaled setting:
      TeaPearce (W=280), CS:GO (W=800), Valorant (W=960).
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


def round_odd(val: float) -> int:
    i = int(round(val))
    return i if i % 2 == 1 else i + 1


def eval_teapearce_calibration(
    hdf5_paths: list[pathlib.Path],
    flow_params: dict,
    lag: int = -1,
) -> dict:
    """Evaluate TeaPearce correlation and isotropy for given flow parameters.
    
    Computes Farneback on full frame (280x150) so pyramid downsampling has complete spatial
    context, then samples within the central 50% ROI.
    """
    flows_x, flows_y = [], []
    counts_x, counts_y = [], []

    y1, y2 = int(0.25 * 150), int(0.75 * 150)
    x1, x2 = int(0.25 * 280), int(0.75 * 280)

    for hp in hdf5_paths:
        with h5py.File(str(hp), "r") as f:
            for i in range(1, 1000):
                prev_g = cv2.cvtColor(f[f"frame_{i-1}_x"][:], cv2.COLOR_BGR2GRAY)
                curr_g = cv2.cvtColor(f[f"frame_{i}_x"][:], cv2.COLOR_BGR2GRAY)

                # Full-frame flow with central ROI extraction
                fl = cv2.calcOpticalFlowFarneback(
                    prev_g,
                    curr_g,
                    None,
                    **flow_params,
                )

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

                    flows_x.append(med_u)
                    flows_y.append(med_v)
                    counts_x.append(cx)
                    counts_y.append(cy)

    fx_arr = np.array(flows_x)
    fy_arr = np.array(flows_y)
    cx_arr = np.array(counts_x)
    cy_arr = np.array(counts_y)

    rx = float(np.corrcoef(fx_arr, cx_arr)[0, 1])
    ry = float(np.corrcoef(fy_arr, cy_arr)[0, 1])

    # Small count linear regime (|cx| <= 30, |cy| <= 20)
    m_sm_x = np.abs(cx_arr) <= 30
    m_sm_y = np.abs(cy_arr) <= 20
    sm_gx = float(np.sum(fx_arr[m_sm_x] * cx_arr[m_sm_x]) / np.sum(cx_arr[m_sm_x]**2))
    sm_gy = float(np.sum(fy_arr[m_sm_y] * cy_arr[m_sm_y]) / np.sum(cy_arr[m_sm_y]**2))
    sm_dpc_x = math.degrees(math.atan(sm_gx / FX_TP))
    sm_dpc_y = math.degrees(math.atan(sm_gy / FY_TP))
    isotropy_ratio = sm_dpc_x / sm_dpc_y if sm_dpc_y != 0 else 0.0

    return {
        "corr_x": round(rx, 4),
        "corr_y": round(ry, 4),
        "mean_corr": round((rx + ry) / 2.0, 4),
        "deg_per_count_x": round(sm_dpc_x, 5),
        "deg_per_count_y": round(sm_dpc_y, 5),
        "isotropy_ratio": round(isotropy_ratio, 4),
        "isotropy_err": round(abs(1.0 - isotropy_ratio), 4),
    }


def eval_synthetic_shifts(
    image: np.ndarray,
    roi: tuple[int, int, int, int],
    shifts: list[float],
    flow_params: dict,
) -> dict:
    """Evaluate synthetic shifts on full domain image with given flow parameters, sampled in ROI."""
    h, w = image.shape[:2]
    y1, y2, x1, x2 = roi
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    roi_gray = gray[y1:y2, x1:x2]
    grad = np.abs(cv2.Sobel(roi_gray, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_gray, cv2.CV_64F, 0, 1))
    tex_mask = grad > 5.0

    shift_results = {}
    max_accurate = 0.0

    for s in shifts:
        M = np.float32([[1, 0, s], [0, 1, 0]])
        shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Full-frame flow, sampled in ROI
        fl = cv2.calcOpticalFlowFarneback(
            gray,
            shifted,
            None,
            **flow_params,
        )
        u_roi = fl[y1:y2, x1:x2, 0]
        tex_u = u_roi[tex_mask] if np.sum(tex_mask) > 50 else u_roi
        med_u = float(np.median(tex_u))
        err = abs(med_u - s)
        rel_err = err / abs(s) if abs(s) > 0 else 0.0

        shift_results[f"shift_{int(s) if s == int(s) else s}"] = {
            "recovered": round(med_u, 3),
            "abs_error": round(err, 3),
            "rel_error": round(rel_err, 4),
        }
        if rel_err < 0.05:
            max_accurate = max(max_accurate, s)

    return {
        "max_accurate_shift": max_accurate,
        "details": shift_results,
    }


def main() -> None:
    print("=" * 80)
    print("Evaluating Frame-Size-Scaled Flow Settings Across Domains")
    print("=" * 80)

    # Load representative domain frames
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))
    with h5py.File(str(tp_files[0]), "r") as f:
        tp_frame = f["frame_500_x"][:]

    csgo_exact = manifest[manifest["label_pairing_method"] == "exact_stem"]
    csgo_vid_p = pathlib.Path(csgo_exact.iloc[0]["video_path"])
    cap_c = cv2.VideoCapture(str(csgo_vid_p))
    cap_c.set(cv2.CAP_PROP_POS_FRAMES, 500)
    ret_c, csgo_frame = cap_c.read()
    cap_c.release()

    val_rows = manifest[manifest["subset"] == "valorant"]
    val_vid_p = pathlib.Path(val_rows.iloc[0]["video_path"])
    cap_v = cv2.VideoCapture(str(val_vid_p))
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, 500)
    ret_v, val_full = cap_v.read()
    cap_v.release()
    val_half = cv2.resize(val_full, (val_full.shape[1] // 2, val_full.shape[0] // 2))

    roi_tp = (int(0.25 * 150), int(0.75 * 150), int(0.25 * 280), int(0.75 * 280))
    roi_csgo = (int(0.20 * 600), int(0.75 * 600), int(0.20 * 800), int(0.80 * 800))
    vh, vw = val_half.shape[:2]
    roi_val = (int(0.25 * vh), int(0.75 * vh), int(0.25 * vw), int(0.75 * vw))

    shifts_tp = [1.0, 5.0, 10.0, 20.0, 30.0, 40.0]
    shifts_csgo = [1.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    shifts_val = [1.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

    # Pre-load held-out TeaPearce files 6..10
    held_out_files = tp_files[5:10]
    train_files = tp_files[:5]

    # Candidate configurations
    # base rule: winsize at W=800 -> proportional at W=280 and W=960
    candidates = [
        # Candidate 1: baseline-like window (W800=15 -> 280=5, 960=19)
        {"id": "cand_w15_p5_s11", "w800": 15, "poly_n": 5, "poly_sigma": 1.1},
        {"id": "cand_w15_p7_s15", "w800": 15, "poly_n": 7, "poly_sigma": 1.5},
        # Candidate 2: W800=21 -> 280=7, 960=25
        {"id": "cand_w21_p5_s11", "w800": 21, "poly_n": 5, "poly_sigma": 1.1},
        {"id": "cand_w21_p7_s15", "w800": 21, "poly_n": 7, "poly_sigma": 1.5},
        # Candidate 3: W800=25 (user example) -> 280=9, 960=31
        {"id": "cand_w25_p5_s11", "w800": 25, "poly_n": 5, "poly_sigma": 1.1},
        {"id": "cand_w25_p7_s15", "w800": 25, "poly_n": 7, "poly_sigma": 1.5},
        # Candidate 4: W800=29 -> 280=11, 960=35
        {"id": "cand_w29_p5_s11", "w800": 29, "poly_n": 5, "poly_sigma": 1.1},
        {"id": "cand_w29_p7_s15", "w800": 29, "poly_n": 7, "poly_sigma": 1.5},
        # Candidate 5: W800=33 -> 280=11 (or 13), 960=39
        {"id": "cand_w33_p5_s11", "w800": 33, "poly_n": 5, "poly_sigma": 1.1},
        {"id": "cand_w33_p7_s15", "w800": 33, "poly_n": 7, "poly_sigma": 1.5},
        # Fixed winsize=25 reference (the unscaled tuned setting)
        {"id": "ref_unscaled_w25_p7_s15", "w800": 25, "poly_n": 7, "poly_sigma": 1.5, "force_fixed_w": 25},
    ]

    results = []

    print(f"\nTesting {len(candidates)} candidates on TeaPearce held-out (files 6..10) and synthetic shifts...")
    for cand in candidates:
        w800 = cand["w800"]
        pn = cand["poly_n"]
        ps = cand["poly_sigma"]
        cid = cand["id"]

        if "force_fixed_w" in cand:
            w_tp = cand["force_fixed_w"]
            w_csgo = cand["force_fixed_w"]
            w_val = cand["force_fixed_w"]
        else:
            w_tp = round_odd(280.0 * (w800 / 800.0))
            w_csgo = round_odd(800.0 * (w800 / 800.0))
            w_val = round_odd(960.0 * (w800 / 800.0))

        params_tp = {
            "pyr_scale": 0.5,
            "levels": 5,
            "winsize": w_tp,
            "iterations": 3,
            "poly_n": pn,
            "poly_sigma": ps,
            "flags": 0,
        }
        params_csgo = {
            "pyr_scale": 0.5,
            "levels": 5,
            "winsize": w_csgo,
            "iterations": 3,
            "poly_n": pn,
            "poly_sigma": ps,
            "flags": 0,
        }
        params_val = {
            "pyr_scale": 0.5,
            "levels": 5,
            "winsize": w_val,
            "iterations": 3,
            "poly_n": pn,
            "poly_sigma": ps,
            "flags": 0,
        }

        print(f"\n--- Candidate: {cid} (winsize: TP={w_tp}, CSGO={w_csgo}, Val={w_val}; poly_n={pn}, sigma={ps}) ---")
        tp_calib = eval_teapearce_calibration(held_out_files, params_tp, lag=-1)
        print(f"  TeaPearce Held-out: rx={tp_calib['corr_x']}, ry={tp_calib['corr_y']}, mean={tp_calib['mean_corr']}, isotropy={tp_calib['isotropy_ratio']} (err={tp_calib['isotropy_err']})")

        syn_tp = eval_synthetic_shifts(tp_frame, roi_tp, shifts_tp, params_tp)
        syn_csgo = eval_synthetic_shifts(csgo_frame, roi_csgo, shifts_csgo, params_csgo)
        syn_val = eval_synthetic_shifts(val_half, roi_val, shifts_val, params_val)

        print(f"  Synthetic max accurate: TP={syn_tp['max_accurate_shift']} px, CSGO={syn_csgo['max_accurate_shift']} px, Val={syn_val['max_accurate_shift']} px")

        rec = {
            "candidate_id": cid,
            "base_w800": w800,
            "poly_n": pn,
            "poly_sigma": ps,
            "winsize_tp_280": w_tp,
            "winsize_csgo_800": w_csgo,
            "winsize_val_960": w_val,
            "teapearce_heldout": tp_calib,
            "synthetic_max_shift_tp": syn_tp["max_accurate_shift"],
            "synthetic_max_shift_csgo": syn_csgo["max_accurate_shift"],
            "synthetic_max_shift_val": syn_val["max_accurate_shift"],
            "synthetic_details": {
                "tp": syn_tp["details"],
                "csgo": syn_csgo["details"],
                "val": syn_val["details"],
            },
        }
        results.append(rec)

    # Save artifact
    out_json = _REPO_ROOT / "reports" / "week4" / "scaled_flow_candidates_audit.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"candidates": results}, f, indent=2)
    print(f"\n[Saved] Scaled flow candidate audit saved to: {out_json}")

    # Print summary table
    print("\n" + "=" * 105)
    print(f"{'Candidate ID':<25} | {'TP_w':<4} | {'CS_w':<4} | {'Val_w':<5} | {'Pn':<2} | {'r_mean':<6} | {'rx':<6} | {'ry':<6} | {'Isotropy':<8} | {'Syn TP':<6} | {'Syn CS':<6} | {'Syn Val':<7}")
    print("-" * 105)
    for r in results:
        cid = r["candidate_id"]
        tp_w = r["winsize_tp_280"]
        cs_w = r["winsize_csgo_800"]
        val_w = r["winsize_val_960"]
        pn = r["poly_n"]
        tp = r["teapearce_heldout"]
        print(f"{cid:<25} | {tp_w:<4} | {cs_w:<4} | {val_w:<5} | {pn:<2} | {tp['mean_corr']:<6.4f} | {tp['corr_x']:<6.4f} | {tp['corr_y']:<6.4f} | {tp['isotropy_ratio']:<8.4f} | {r['synthetic_max_shift_tp']:<6.1f} | {r['synthetic_max_shift_csgo']:<6.1f} | {r['synthetic_max_shift_val']:<7.1f}")
    print("=" * 105)


if __name__ == "__main__":
    main()
