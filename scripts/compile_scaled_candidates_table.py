"""scripts/compile_scaled_candidates_table.py
Compile clean candidate comparison table for frame-size-scaled Farneback flow settings.
"""

from __future__ import annotations

import json
import math
import pathlib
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


def eval_teapearce(hdf5_paths: list[pathlib.Path], flow_params: dict, lag: int = -1) -> dict:
    flows_x, flows_y = [], []
    counts_x, counts_y = [], []

    y1, y2 = int(0.25 * 150), int(0.75 * 150)
    x1, x2 = int(0.25 * 280), int(0.75 * 280)

    for hp in hdf5_paths:
        with h5py.File(str(hp), "r") as f:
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

    m_sm_x = np.abs(cx_arr) <= 30
    m_sm_y = np.abs(cy_arr) <= 20
    sm_gx = float(np.sum(fx_arr[m_sm_x] * cx_arr[m_sm_x]) / np.sum(cx_arr[m_sm_x]**2))
    sm_gy = float(np.sum(fy_arr[m_sm_y] * cy_arr[m_sm_y]) / np.sum(cy_arr[m_sm_y]**2))
    sm_dpc_x = math.degrees(math.atan(sm_gx / FX_TP))
    sm_dpc_y = math.degrees(math.atan(sm_gy / FY_TP))
    isotropy = sm_dpc_x / sm_dpc_y if sm_dpc_y != 0 else 0.0

    return {
        "rx": round(rx, 4),
        "ry": round(ry, 4),
        "r_mean": round((rx + ry) / 2.0, 4),
        "deg_x": round(sm_dpc_x, 5),
        "deg_y": round(sm_dpc_y, 5),
        "isotropy": round(isotropy, 4),
    }


def eval_shift(img: np.ndarray, roi: tuple[int, int, int, int], s: float, params: dict) -> float:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    M = np.float32([[1, 0, s], [0, 1, 0]])
    shifted = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    fl = cv2.calcOpticalFlowFarneback(gray, shifted, None, **params)
    y1, y2, x1, x2 = roi
    u = fl[y1:y2, x1:x2, 0]
    grad = np.abs(cv2.Sobel(gray[y1:y2, x1:x2], cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(gray[y1:y2, x1:x2], cv2.CV_64F, 0, 1))
    tex = grad > 5.0
    return float(np.median(u[tex])) if np.sum(tex) > 50 else float(np.median(u))


def main() -> None:
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))
    held_out_files = tp_files[5:10]

    with h5py.File(str(tp_files[0]), "r") as f:
        tp_frame = f["frame_100_x"][:]

    csgo_vid = pathlib.Path(manifest[manifest["label_pairing_method"] == "exact_stem"].iloc[0]["video_path"])
    cap_c = cv2.VideoCapture(str(csgo_vid))
    cap_c.set(cv2.CAP_PROP_POS_FRAMES, 100)
    _, cs_frame = cap_c.read()
    cap_c.release()

    val_vid = pathlib.Path(manifest[manifest["subset"] == "valorant"].iloc[0]["video_path"])
    cap_v = cv2.VideoCapture(str(val_vid))
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, 100)
    _, val_full = cap_v.read()
    cap_v.release()
    val_half = cv2.resize(val_full, (val_full.shape[1] // 2, val_full.shape[0] // 2))

    roi_tp = (37, 112, 70, 210)
    roi_cs = (120, 450, 160, 640)
    roi_val = (int(0.25 * 540), int(0.75 * 540), int(0.25 * 960), int(0.75 * 960))

    # Candidate definitions: proportional scaling of winsize = round_odd(W * k)
    # Testing:
    # Cand 1: k = 15/800 = 0.0188 -> TP=5, CS=15, Val=19
    # Cand 2: k = 21/800 = 0.0263 -> TP=7, CS=21, Val=25
    # Cand 3: k = 25/800 = 0.0313 -> TP=9, CS=25, Val=31 (User's reference example)
    # Cand 4: k = 29/800 = 0.0363 -> TP=11, CS=29, Val=35
    # Cand 5: k = 33/800 = 0.0413 -> TP=13, CS=33, Val=41
    # Cand 6: k = 43/800 = 0.0538 -> TP=15, CS=43, Val=51
    # Cand 7: Unscaled reference -> winsize=25 everywhere

    configs = [
        {"name": "Cand 1 (k=1.9%)", "w_tp": 5, "w_cs": 15, "w_val": 19, "pn": 5, "ps": 1.1},
        {"name": "Cand 1 (k=1.9%, p7)", "w_tp": 5, "w_cs": 15, "w_val": 19, "pn": 7, "ps": 1.5},
        {"name": "Cand 2 (k=2.6%)", "w_tp": 7, "w_cs": 21, "w_val": 25, "pn": 5, "ps": 1.1},
        {"name": "Cand 2 (k=2.6%, p7)", "w_tp": 7, "w_cs": 21, "w_val": 25, "pn": 7, "ps": 1.5},
        {"name": "Cand 3 (k=3.1%, User Ex)", "w_tp": 9, "w_cs": 25, "w_val": 31, "pn": 5, "ps": 1.1},
        {"name": "Cand 3 (k=3.1%, p7)", "w_tp": 9, "w_cs": 25, "w_val": 31, "pn": 7, "ps": 1.5},
        {"name": "Cand 4 (k=3.6%)", "w_tp": 11, "w_cs": 29, "w_val": 35, "pn": 5, "ps": 1.1},
        {"name": "Cand 4 (k=3.6%, p7)", "w_tp": 11, "w_cs": 29, "w_val": 35, "pn": 7, "ps": 1.5},
        {"name": "Cand 5 (k=4.1%)", "w_tp": 13, "w_cs": 33, "w_val": 41, "pn": 5, "ps": 1.1},
        {"name": "Cand 5 (k=4.1%, p7)", "w_tp": 13, "w_cs": 33, "w_val": 41, "pn": 7, "ps": 1.5},
        {"name": "Cand 6 (k=5.4%, p7)", "w_tp": 15, "w_cs": 43, "w_val": 51, "pn": 7, "ps": 1.5},
        {"name": "Unscaled w=25 (p7)", "w_tp": 25, "w_cs": 25, "w_val": 25, "pn": 7, "ps": 1.5},
    ]

    table_rows = []
    print(f"Evaluating {len(configs)} candidate configurations...")

    for c in configs:
        p_tp = {"pyr_scale": 0.5, "levels": 5, "winsize": c["w_tp"], "iterations": 3, "poly_n": c["pn"], "poly_sigma": c["ps"], "flags": 0}
        p_cs = {"pyr_scale": 0.5, "levels": 5, "winsize": c["w_cs"], "iterations": 3, "poly_n": c["pn"], "poly_sigma": c["ps"], "flags": 0}
        p_val = {"pyr_scale": 0.5, "levels": 5, "winsize": c["w_val"], "iterations": 3, "poly_n": c["pn"], "poly_sigma": c["ps"], "flags": 0}

        # TeaPearce Held-out
        tp_res = eval_teapearce(held_out_files, p_tp, lag=-1)

        # Synthetic shifts
        tp_s10 = eval_shift(tp_frame, roi_tp, 10.0, p_tp)
        tp_s20 = eval_shift(tp_frame, roi_tp, 20.0, p_tp)
        cs_s40 = eval_shift(cs_frame, roi_cs, 40.0, p_cs)
        cs_s60 = eval_shift(cs_frame, roi_cs, 60.0, p_cs)
        val_s30 = eval_shift(val_half, roi_val, 30.0, p_val)

        row = {
            "name": c["name"],
            "winsize_tp": c["w_tp"],
            "winsize_cs": c["w_cs"],
            "winsize_val": c["w_val"],
            "poly_n": c["pn"],
            "poly_sigma": c["ps"],
            "r_mean": tp_res["r_mean"],
            "rx": tp_res["rx"],
            "ry": tp_res["ry"],
            "deg_x": tp_res["deg_x"],
            "deg_y": tp_res["deg_y"],
            "isotropy": tp_res["isotropy"],
            "tp_shift_10": round(tp_s10, 2),
            "tp_shift_20": round(tp_s20, 2),
            "cs_shift_40": round(cs_s40, 2),
            "cs_shift_60": round(cs_s60, 2),
            "val_shift_30": round(val_s30, 2),
        }
        table_rows.append(row)
        print(f"  {c['name']:<24} -> r_mean={row['r_mean']:.4f}, rx={row['rx']:.4f}, ry={row['ry']:.4f}, iso={row['isotropy']:.4f} | CS 60px: {row['cs_shift_60']:.1f}")

    # Save to JSON
    out_p = _REPO_ROOT / "reports" / "week4" / "scaled_flow_candidates_table.json"
    with out_p.open("w", encoding="utf-8") as f:
        json.dump({"candidates": table_rows}, f, indent=2)

    print("\n" + "=" * 120)
    print(f"{'Candidate Name':<24} | {'TP':<2} {'CS':<2} {'Val':<3} | {'Pn':<2} | {'r_mean':<6} | {'rx':<6} | {'ry':<6} | {'Isotropy':<8} | {'TP 10p':<6} {'TP 20p':<6} | {'CS 40p':<6} {'CS 60p':<6} | {'Val 30p':<7}")
    print("-" * 120)
    for r in table_rows:
        print(f"{r['name']:<24} | {r['winsize_tp']:<2} {r['winsize_cs']:<2} {r['winsize_val']:<3} | {r['poly_n']:<2} | {r['r_mean']:<6.4f} | {r['rx']:<6.4f} | {r['ry']:<6.4f} | {r['isotropy']:<8.4f} | {r['tp_shift_10']:<6.2f} {r['tp_shift_20']:<6.2f} | {r['cs_shift_40']:<6.2f} {r['cs_shift_60']:<6.2f} | {r['val_shift_30']:<7.2f}")
    print("=" * 120)


if __name__ == "__main__":
    main()
