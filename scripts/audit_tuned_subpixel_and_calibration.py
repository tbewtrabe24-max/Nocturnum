"""scripts/test_tuned_subpixel_and_calibration.py
1. Tests small and sub-pixel shifts [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0] px
   using the SAME tuned settings (levels=5, winsize=25, poly_n=7, poly_sigma=1.5)
   across all 3 domains (TeaPearce 280x150, CS:GO 800x600 masked ROI, Valorant 960x540 central ROI).
2. Re-runs TeaPearce binned curve and calibration with tuned settings on files 1..5 and 6..10.
3. Reports whether the 0.032 - 0.035 deg/count figure changes.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

TUNED_SETTINGS = {
    "pyr_scale": 0.5,
    "levels": 5,
    "winsize": 25,
    "iterations": 3,
    "poly_n": 7,
    "poly_sigma": 1.5,
    "flags": 0,
}


def audit_subpixel_shifts_domain(image: np.ndarray, roi: tuple[int, int, int, int], shifts: list[float]) -> list[dict]:
    """Test subpixel and integer shifts on a domain image using tuned flow settings."""
    h, w = image.shape[:2]
    y1, y2, x1, x2 = roi
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    roi_gray = gray[y1:y2, x1:x2]
    grad = np.abs(cv2.Sobel(roi_gray, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_gray, cv2.CV_64F, 0, 1))
    tex_mask = grad > 5.0

    results = []
    for s in shifts:
        M = np.float32([[1, 0, s], [0, 1, 0]])
        # Use bilinear interpolation for smooth subpixel translation
        shifted = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        fl = cv2.calcOpticalFlowFarneback(gray, shifted, None, **TUNED_SETTINGS)
        u_roi = fl[y1:y2, x1:x2, 0]

        tex_u = u_roi[tex_mask] if np.sum(tex_mask) > 50 else u_roi
        med_u = float(np.median(tex_u))
        err = abs(med_u - s)
        rel_err = err / abs(s) if abs(s) > 0 else 0.0

        results.append({
            "true_shift_px": s,
            "recovered_shift_px": round(med_u, 4),
            "abs_error_px": round(err, 4),
            "rel_error": round(rel_err, 4),
        })
    return results


def calibrate_teapearce_tuned(hdf5_paths: list[pathlib.Path], lag: int = -1) -> dict:
    """Calibrate TeaPearce HDF5 optical flow vs mouse counts using the tuned settings."""
    flows_x, flows_y = [], []
    counts_x, counts_y = [], []
    bin_flows = {val: [] for val in MOUSE_X_POSSIBLES}

    y1, y2 = int(0.25 * 150), int(0.75 * 150)
    x1, x2 = int(0.25 * 280), int(0.75 * 280)

    for hp in hdf5_paths:
        with h5py.File(str(hp), "r") as f:
            for i in range(1, 1000):
                prev_g = cv2.cvtColor(f[f"frame_{i-1}_x"][:], cv2.COLOR_BGR2GRAY)
                curr_g = cv2.cvtColor(f[f"frame_{i}_x"][:], cv2.COLOR_BGR2GRAY)

                roi_curr = curr_g[y1:y2, x1:x2]
                fl = cv2.calcOpticalFlowFarneback(
                    prev_g,
                    curr_g,
                    None,
                    **TUNED_SETTINGS,
                )
                roi_fl = fl[y1:y2, x1:x2]
                u = -roi_fl[..., 0]
                v = -roi_fl[..., 1]

                grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1))
                tex_mask = grad > 5.0
                if np.sum(tex_mask) > 50:
                    med_u = float(np.median(u[tex_mask]))
                    med_v = float(np.median(v[tex_mask]))
                else:
                    med_u = float(np.median(u))
                    med_v = float(np.median(v))

                act_idx = i - 1 if lag == -1 else i
                if 0 <= act_idx < 1000:
                    y_vec = f[f"frame_{act_idx}_y"][:]
                    cx = MOUSE_X_POSSIBLES[int(np.argmax(y_vec[13:36]))]
                    cy = MOUSE_Y_POSSIBLES[int(np.argmax(y_vec[36:51]))]

                    flows_x.append(med_u)
                    flows_y.append(med_v)
                    counts_x.append(cx)
                    counts_y.append(cy)
                    bin_flows[cx].append(med_u)

    fx_arr = np.array(flows_x)
    fy_arr = np.array(flows_y)
    cx_arr = np.array(counts_x)
    cy_arr = np.array(counts_y)

    rx = float(np.corrcoef(fx_arr, cx_arr)[0, 1])
    ry = float(np.corrcoef(fy_arr, cy_arr)[0, 1])

    # Global unweighted regression
    gx = float(np.sum(fx_arr * cx_arr) / np.sum(cx_arr**2))
    gy = float(np.sum(fy_arr * cy_arr) / np.sum(cy_arr**2))
    dpc_x = math.degrees(math.atan(gx / FX_TP))
    dpc_y = math.degrees(math.atan(gy / FY_TP))

    # Small count linear regime (|cx| <= 30, |cy| <= 20)
    m_sm_x = np.abs(cx_arr) <= 30
    m_sm_y = np.abs(cy_arr) <= 20
    sm_gx = float(np.sum(fx_arr[m_sm_x] * cx_arr[m_sm_x]) / np.sum(cx_arr[m_sm_x]**2))
    sm_gy = float(np.sum(fy_arr[m_sm_y] * cy_arr[m_sm_y]) / np.sum(cy_arr[m_sm_y]**2))
    sm_dpc_x = math.degrees(math.atan(sm_gx / FX_TP))
    sm_dpc_y = math.degrees(math.atan(sm_gy / FY_TP))

    binned_curve = []
    for c_val in sorted(MOUSE_X_POSSIBLES):
        fl_list = bin_flows[c_val]
        binned_curve.append({
            "mouse_count": c_val,
            "n_frames": len(fl_list),
            "mean_flow_px": round(float(np.mean(fl_list)), 3) if fl_list else 0.0,
            "median_flow_px": round(float(np.median(fl_list)), 3) if fl_list else 0.0,
            "std_flow_px": round(float(np.std(fl_list)), 3) if fl_list else 0.0,
        })

    return {
        "corr_x": round(rx, 4),
        "corr_y": round(ry, 4),
        "global_gain_x_px_count": round(gx, 6),
        "global_gain_y_px_count": round(gy, 6),
        "global_deg_per_count_x": round(dpc_x, 6),
        "global_deg_per_count_y": round(dpc_y, 6),
        "small_count_regime": {
            "gain_x_px_count": round(sm_gx, 6),
            "gain_y_px_count": round(sm_gy, 6),
            "deg_per_count_x": round(sm_dpc_x, 6),
            "deg_per_count_y": round(sm_dpc_y, 6),
            "ratio_x_over_y": round(sm_dpc_x / sm_dpc_y, 4) if sm_dpc_y > 0 else 0.0,
        },
        "binned_curve": binned_curve,
    }


def main() -> None:
    print("=" * 75)
    print("Evaluating Tuned Settings: Sub-Pixel Shifts & TeaPearce Calibration")
    print("=" * 75)

    shifts = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0]

    # Load real frames
    tp_file = _REPO_ROOT / "dataset_aim_expert" / "hdf5_aim_july2021_expert_1.hdf5"
    with h5py.File(str(tp_file), "r") as f:
        tp_frame = f["frame_100_x"][:]

    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)
    csgo_exact = manifest[manifest["label_pairing_method"] == "exact_stem"]
    csgo_vid_p = pathlib.Path(csgo_exact.iloc[0]["video_path"])
    cap_c = cv2.VideoCapture(str(csgo_vid_p))
    cap_c.set(cv2.CAP_PROP_POS_FRAMES, 500)  # Use active mid-clip frame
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

    print("\n[Step 1] Testing sub-pixel shifts with tuned settings across all 3 domains...")
    subpixel_eval = {
        "teapearce_280x150": audit_subpixel_shifts_domain(tp_frame, roi_tp, shifts),
        "csgo_800x600_masked_roi": audit_subpixel_shifts_domain(csgo_frame, roi_csgo, shifts),
        "valorant_960x540_central_roi": audit_subpixel_shifts_domain(val_half, roi_val, shifts),
    }

    for dom, res in subpixel_eval.items():
        print(f"\n  Domain: {dom}")
        for r in res:
            print(f"    Shift {r['true_shift_px']:4.1f} px -> Recovered: {r['recovered_shift_px']:6.3f} px (rel err: {r['rel_error']*100:5.2f}%)")

    # Step 2: TeaPearce Calibration with Tuned Settings
    print("\n[Step 2] Calibrating TeaPearce with Tuned Settings on Train (files 1..5) & Val (files 6..10)...")
    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))
    train_calib = calibrate_teapearce_tuned(tp_files[:5], lag=-1)
    val_calib = calibrate_teapearce_tuned(tp_files[5:10], lag=-1)

    print("\n  Train (files 1..5) Tuned Calibration:")
    print(f"    Corr X = {train_calib['corr_x']}, Corr Y = {train_calib['corr_y']}")
    sm_tr = train_calib["small_count_regime"]
    print(f"    Small-count Deg/count X = {sm_tr['deg_per_count_x']}°, Y = {sm_tr['deg_per_count_y']}° (ratio X/Y = {sm_tr['ratio_x_over_y']})")

    print("\n  Held-Out (files 6..10) Tuned Calibration:")
    print(f"    Corr X = {val_calib['corr_x']}, Corr Y = {val_calib['corr_y']}")
    sm_val = val_calib["small_count_regime"]
    print(f"    Small-count Deg/count X = {sm_val['deg_per_count_x']}°, Y = {sm_val['deg_per_count_y']}° (ratio X/Y = {sm_val['ratio_x_over_y']})")

    # Plot updated binned curve
    plot_p = _REPO_ROOT / "reports" / "figs" / "week4" / "teapearce_binned_flow_vs_count_tuned.png"
    counts = [b["mouse_count"] for b in train_calib["binned_curve"] if b["n_frames"] > 5]
    mean_flows = [b["mean_flow_px"] for b in train_calib["binned_curve"] if b["n_frames"] > 5]
    stds = [b["std_flow_px"] for b in train_calib["binned_curve"] if b["n_frames"] > 5]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.errorbar(counts, mean_flows, yerr=stds, fmt="o-", color="#1f77b4", ecolor="#aec7e8", elinewidth=1.5, capsize=3, label="Tuned Optical Flow (Mean ± 1 SD)")
    x_line = np.linspace(-60, 60, 100)
    y_line = x_line * sm_tr["gain_x_px_count"]
    ax.plot(x_line, y_line, "--", color="#d62728", label=f"Linear Fit ({sm_tr['deg_per_count_x']:.4f}°/count)")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(0, color="gray", linestyle=":", alpha=0.6)
    ax.set_title("TeaPearce Expert Aim: Tuned Farneback Flow vs Mouse Count", fontsize=12)
    ax.set_xlabel("True Mouse Count", fontsize=10)
    ax.set_ylabel("Tuned Farneback Flow (px)", fontsize=10)
    ax.set_xscale("symlog", linthresh=10.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(str(plot_p))
    plt.close()
    print(f"\n[Plot Saved] {plot_p}")

    out_data = {
        "tuned_settings": TUNED_SETTINGS,
        "subpixel_evaluation": subpixel_eval,
        "train_calibration_files_1_to_5": train_calib,
        "held_out_calibration_files_6_to_10": val_calib,
    }
    out_json = _REPO_ROOT / "reports" / "week4" / "tuned_subpixel_and_calibration_audit.json"
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[Saved] Audit saved to: {out_json}")


if __name__ == "__main__":
    main()
