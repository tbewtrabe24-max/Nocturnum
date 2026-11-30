"""scripts/test_synthetic_shift_and_saturation.py
Synthetic known-shift test per domain, Farneback saturation audit,
flick displacement comparison (100-300 deg/s at 16, 32, 60 fps),
TeaPearce binned flow vs mouse count plot, and TeaPearce ROI vs full-frame correlation comparison.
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


def compute_flick_displacements() -> dict:
    """Compute per-frame angular and pixel displacements for 100-300 deg/s flicks at 16, 32, 60 fps."""
    domains = {
        "csgo_full_800x600": {"W": 800, "f_x": 400.0, "hfov": 90.0},
        "teapearce_280x150": {"W": 280, "f_x": 140.0, "hfov": 90.0},
        "valorant_half_960x540": {"W": 960, "f_x": 381.82, "hfov": 103.0},
    }
    speeds_deg_s = [100.0, 200.0, 300.0]
    frame_rates = [16.0, 32.0, 60.0]

    out = {}
    for d_name, d_info in domains.items():
        fx = d_info["f_x"]
        out[d_name] = {"f_x_px": round(fx, 2), "speeds": {}}
        for sp in speeds_deg_s:
            out[d_name]["speeds"][f"{int(sp)}_deg_s"] = {}
            for fps in frame_rates:
                delta_theta_deg = sp / fps
                delta_x_px = fx * math.tan(math.radians(delta_theta_deg))
                out[d_name]["speeds"][f"{int(sp)}_deg_s"][f"{int(fps)}_fps"] = {
                    "delta_theta_deg": round(delta_theta_deg, 3),
                    "displacement_px": round(delta_x_px, 2),
                }
    return out


def run_synthetic_shift_test(
    image: np.ndarray,
    shifts: list[float],
    roi_coords: tuple[int, int, int, int],  # y1, y2, x1, x2
    settings_dict: dict,
) -> list[dict]:
    """Warp image by known horizontal shift S and measure Farneback recovered displacement in ROI."""
    h, w = image.shape[:2]
    y1, y2, x1, x2 = roi_coords
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    roi_base = gray[y1:y2, x1:x2]
    grad = np.abs(cv2.Sobel(roi_base, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_base, cv2.CV_64F, 0, 1))
    mask_tex = grad > 5.0

    results = []
    for s in shifts:
        M = np.float32([[1, 0, s], [0, 1, 0]])
        shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        flow = cv2.calcOpticalFlowFarneback(
            gray,
            shifted,
            None,
            pyr_scale=settings_dict["pyr_scale"],
            levels=settings_dict["levels"],
            winsize=settings_dict["winsize"],
            iterations=settings_dict["iterations"],
            poly_n=settings_dict["poly_n"],
            poly_sigma=settings_dict["poly_sigma"],
            flags=settings_dict.get("flags", 0),
        )

        roi_flow_u = flow[y1:y2, x1:x2, 0]
        raw_med = float(np.median(roi_flow_u))
        raw_mean = float(np.mean(roi_flow_u))

        tex_flow = roi_flow_u[mask_tex] if np.sum(mask_tex) > 50 else roi_flow_u
        tex_med = float(np.median(tex_flow))
        tex_mean = float(np.mean(tex_flow))

        rel_err = abs(tex_med - s) / abs(s) if abs(s) > 0 else 0.0

        results.append({
            "true_shift_px": s,
            "recovered_shift_raw_median": round(raw_med, 3),
            "recovered_shift_raw_mean": round(raw_mean, 3),
            "recovered_shift_textured_median": round(tex_med, 3),
            "recovered_shift_textured_mean": round(tex_mean, 3),
            "abs_error_px": round(abs(tex_med - s), 3),
            "rel_error": round(rel_err, 4),
        })

    return results


def audit_teapearce_binned_flow(hdf5_paths: list[pathlib.Path], lag: int = -1) -> dict:
    """Compute mean optical flow for each discrete mouse_x bin on TeaPearce files."""
    bin_flows = {val: [] for val in MOUSE_X_POSSIBLES}

    for hp in hdf5_paths:
        with h5py.File(str(hp), "r") as f:
            for i in range(1, 1000):
                prev_g = cv2.cvtColor(f[f"frame_{i-1}_x"][:], cv2.COLOR_BGR2GRAY)
                curr_g = cv2.cvtColor(f[f"frame_{i}_x"][:], cv2.COLOR_BGR2GRAY)
                flow = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                u = -float(np.mean(flow[..., 0]))

                act_idx = i - 1 if lag == -1 else i
                if 0 <= act_idx < 1000:
                    y_vec = f[f"frame_{act_idx}_y"][:]
                    cx = MOUSE_X_POSSIBLES[int(np.argmax(y_vec[13:36]))]
                    bin_flows[cx].append(u)

    binned_summary = []
    for count_val in sorted(MOUSE_X_POSSIBLES):
        fl_list = bin_flows[count_val]
        if fl_list:
            binned_summary.append({
                "mouse_count": count_val,
                "n_frames": len(fl_list),
                "mean_flow_px": round(float(np.mean(fl_list)), 3),
                "median_flow_px": round(float(np.median(fl_list)), 3),
                "std_flow_px": round(float(np.std(fl_list)), 3),
            })
        else:
            binned_summary.append({
                "mouse_count": count_val,
                "n_frames": 0,
                "mean_flow_px": 0.0,
                "median_flow_px": 0.0,
                "std_flow_px": 0.0,
            })

    return {"binned_flow_vs_count": binned_summary}


def plot_teapearce_binned_flow(binned_data: list[dict], out_path: pathlib.Path) -> None:
    """Generate publication plot of TeaPearce mean optical flow vs binned mouse counts."""
    counts = [b["mouse_count"] for b in binned_data if b["n_frames"] > 5]
    mean_flows = [b["mean_flow_px"] for b in binned_data if b["n_frames"] > 5]
    stds = [b["std_flow_px"] for b in binned_data if b["n_frames"] > 5]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.errorbar(counts, mean_flows, yerr=stds, fmt="o-", color="#1f77b4", ecolor="#aec7e8", elinewidth=1.5, capsize=3, label="Empirical Optical Flow (Mean ± 1 SD)")

    # Plot linear small-count extrapolation line
    x_line = np.linspace(-60, 60, 100)
    # small count gain ~ 0.0776 px/count
    y_line = x_line * 0.0776
    ax.plot(x_line, y_line, "--", color="#d62728", label="Small-Count Linear Model (0.0776 px/count)")

    ax.axhline(0, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(0, color="gray", linestyle=":", alpha=0.6)

    # Highlight saturation zones
    ax.axvspan(100, 1000, alpha=0.12, color="orange", label="Flick Saturation Regime (|count| > 100)")
    ax.axvspan(-1000, -100, alpha=0.12, color="orange")

    ax.set_title("TeaPearce Expert Aim: Farneback Optical Flow vs Mouse Count Delta", fontsize=12, pad=10)
    ax.set_xlabel("True Mouse Count (mouse_x_possibles codebook)", fontsize=10)
    ax.set_ylabel("Farneback Horizontal Displacement (px)", fontsize=10)
    ax.set_xscale("symlog", linthresh=10.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path))
    plt.close()
    print(f"[Plot Saved] {out_path}")


def compare_teapearce_roi_vs_full(hdf5_paths: list[pathlib.Path], lag: int = -1) -> dict:
    """Compare correlation with mouse counts for Central ROI vs Full Frame on TeaPearce."""
    full_corrs_x, full_corrs_y = [], []
    roi_corrs_x, roi_corrs_y = [], []

    for hp in hdf5_paths:
        with h5py.File(str(hp), "r") as f:
            f_u_full, f_v_full = [], []
            f_u_roi, f_v_roi = [], []
            counts_x, counts_y = [], []

            for i in range(1, 1000):
                prev_g = cv2.cvtColor(f[f"frame_{i-1}_x"][:], cv2.COLOR_BGR2GRAY)
                curr_g = cv2.cvtColor(f[f"frame_{i}_x"][:], cv2.COLOR_BGR2GRAY)
                flow = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, 0.5, 3, 15, 3, 5, 1.2, 0)

                u_full = -float(np.mean(flow[..., 0]))
                v_full = -float(np.mean(flow[..., 1]))

                h, w = flow.shape[:2]
                roi = flow[int(0.25 * h) : int(0.75 * h), int(0.25 * w) : int(0.75 * w)]
                u_roi = -float(np.mean(roi[..., 0]))
                v_roi = -float(np.mean(roi[..., 1]))

                act_idx = i - 1 if lag == -1 else i
                if 0 <= act_idx < 1000:
                    y_vec = f[f"frame_{act_idx}_y"][:]
                    cx = MOUSE_X_POSSIBLES[int(np.argmax(y_vec[13:36]))]
                    cy = MOUSE_Y_POSSIBLES[int(np.argmax(y_vec[36:51]))]

                    f_u_full.append(u_full)
                    f_v_full.append(v_full)
                    f_u_roi.append(u_roi)
                    f_v_roi.append(v_roi)
                    counts_x.append(cx)
                    counts_y.append(cy)

            rx_full = float(np.corrcoef(f_u_full, counts_x)[0, 1])
            ry_full = float(np.corrcoef(f_v_full, counts_y)[0, 1])
            rx_roi = float(np.corrcoef(f_u_roi, counts_x)[0, 1])
            ry_roi = float(np.corrcoef(f_v_roi, counts_y)[0, 1])

            full_corrs_x.append(rx_full)
            full_corrs_y.append(ry_full)
            roi_corrs_x.append(rx_roi)
            roi_corrs_y.append(ry_roi)

    return {
        "mean_corr_x_full_frame": round(float(np.mean(full_corrs_x)), 4),
        "mean_corr_y_full_frame": round(float(np.mean(full_corrs_y)), 4),
        "mean_corr_x_central_roi": round(float(np.mean(roi_corrs_x)), 4),
        "mean_corr_y_central_roi": round(float(np.mean(roi_corrs_y)), 4),
        "delta_corr_x": round(float(np.mean(roi_corrs_x) - np.mean(full_corrs_x)), 4),
        "delta_corr_y": round(float(np.mean(roi_corrs_y) - np.mean(full_corrs_y)), 4),
    }


def main() -> None:
    print("=" * 75)
    print("Synthetic Known-Shift Test & Farneback Saturation Analysis (Redo)")
    print("=" * 75)

    flick_disp = compute_flick_displacements()

    # Load real frames
    tp_file = _REPO_ROOT / "dataset_aim_expert" / "hdf5_aim_july2021_expert_1.hdf5"
    with h5py.File(str(tp_file), "r") as f:
        tp_frame = f["frame_100_x"][:]

    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)
    csgo_exact = manifest[manifest["label_pairing_method"] == "exact_stem"]
    csgo_vid_p = pathlib.Path(csgo_exact.iloc[0]["video_path"])
    cap_c = cv2.VideoCapture(str(csgo_vid_p))
    cap_c.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ret_c, csgo_frame = cap_c.read()
    cap_c.release()

    val_rows = manifest[manifest["subset"] == "valorant"]
    val_vid_p = pathlib.Path(val_rows.iloc[0]["video_path"])
    cap_v = cv2.VideoCapture(str(val_vid_p))
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ret_v, val_full = cap_v.read()
    cap_v.release()
    val_half = cv2.resize(val_full, (val_full.shape[1] // 2, val_full.shape[0] // 2))

    roi_tp = (int(0.25 * 150), int(0.75 * 150), int(0.25 * 280), int(0.75 * 280))
    roi_csgo = (int(0.20 * 600), int(0.75 * 600), int(0.20 * 800), int(0.80 * 800))
    vh, vw = val_half.shape[:2]
    roi_val = (int(0.25 * vh), int(0.75 * vh), int(0.25 * vw), int(0.75 * vw))

    shifts = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0]

    baseline_settings = {
        "name": "baseline_default",
        "pyr_scale": 0.5,
        "levels": 3,
        "winsize": 15,
        "iterations": 3,
        "poly_n": 5,
        "poly_sigma": 1.2,
    }
    tuned_settings = {
        "name": "tuned_large_displacement",
        "pyr_scale": 0.5,
        "levels": 5,
        "winsize": 25,
        "iterations": 3,
        "poly_n": 7,
        "poly_sigma": 1.5,
    }

    domains_eval = {
        "teapearce_280x150": (tp_frame, roi_tp),
        "csgo_masked_roi_800x600": (csgo_frame, roi_csgo),
        "valorant_central_roi_960x540": (val_half, roi_val),
    }

    shift_audit_results = {}
    for dom_name, (img, roi) in domains_eval.items():
        res_base = run_synthetic_shift_test(img, shifts, roi, baseline_settings)
        res_tuned = run_synthetic_shift_test(img, shifts, roi, tuned_settings)

        sat_base = next((r["true_shift_px"] for r in res_base if r["rel_error"] > 0.25 and r["true_shift_px"] >= 4.0), None)
        sat_tuned = next((r["true_shift_px"] for r in res_tuned if r["rel_error"] > 0.25 and r["true_shift_px"] >= 4.0), None)

        shift_audit_results[dom_name] = {
            "roi_coordinates_y1_y2_x1_x2": roi,
            "baseline_settings": baseline_settings,
            "tuned_settings": tuned_settings,
            "saturation_point_baseline_px": sat_base if sat_base is not None else ">60.0",
            "saturation_point_tuned_px": sat_tuned if sat_tuned is not None else ">60.0",
            "baseline_eval": res_base,
            "tuned_eval": res_tuned,
        }

    # Binned Flow Curve
    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))[:5]
    binned_curve = audit_teapearce_binned_flow(tp_files, lag=-1)

    plot_path = _REPO_ROOT / "reports" / "figs" / "week4" / "teapearce_binned_flow_vs_count.png"
    plot_teapearce_binned_flow(binned_curve["binned_flow_vs_count"], plot_path)

    # TeaPearce ROI Comparison
    roi_comp = compare_teapearce_roi_vs_full(tp_files, lag=-1)

    full_output = {
        "calibration_finding": {
            "value": "0.032 - 0.035 deg/count",
            "status": "EMPIRICAL",
            "cause": "UNVERIFIED (Farneback optical flow spatial damping vs lower effective in-game mouse sensitivity)",
        },
        "flick_displacement_calculations": flick_disp,
        "synthetic_shift_audit": shift_audit_results,
        "teapearce_binned_flow_curve": binned_curve,
        "teapearce_roi_vs_full_frame": roi_comp,
    }

    out_json = _REPO_ROOT / "reports" / "week4" / "synthetic_shift_and_saturation_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(full_output, indent=2), encoding="utf-8")
    print(f"[Saved] Synthetic shift audit written to: {out_json}")


if __name__ == "__main__":
    main()
