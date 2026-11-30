"""scripts/inspect_outlier_frames.py
Inspect frames of the worst outlier clips per flag type (top 3 per flag)
to ground or relabel hypotheses based on actual visual/pixel data.
"""

from __future__ import annotations

import json
import pathlib
import sys
import cv2
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"
FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "outlier_frames_inspection.json"


def inspect_clip_frames(
    clip_id: str,
    video_path: pathlib.Path,
    parquet_path: pathlib.Path,
    target_flag: str,
    top_n: int = 5,
) -> dict:
    if not parquet_path.is_file():
        return {"error": f"Missing parquet: {parquet_path}"}
    if not video_path.is_file():
        return {"error": f"Missing video: {video_path}"}

    df = pd.read_parquet(parquet_path)
    total_frames = len(df)
    flag_indices = df[df[target_flag] == True]["frame_index"].tolist()
    flag_share = len(flag_indices) / max(total_frames, 1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Could not open video: {video_path}"}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    nb_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Sample up to top_n frame indices evenly from flagged frames
    sample_indices = []
    if flag_indices:
        step = max(1, len(flag_indices) // top_n)
        sample_indices = flag_indices[::step][:top_n]

    samples_info = []
    for f_idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray))
        p5 = float(np.percentile(gray, 5))
        p95 = float(np.percentile(gray, 95))

        # Check central ROI
        h, w = gray.shape
        cy1, cy2, cx1, cx2 = int(0.20 * h), int(0.80 * h), int(0.20 * w), int(0.80 * w)
        roi_gray = gray[cy1:cy2, cx1:cx2]
        roi_lap = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
        roi_mean = float(np.mean(roi_gray))
        roi_std = float(np.std(roi_gray))

        samples_info.append({
            "frame_index": f_idx,
            "timestamp_s": round(f_idx / max(fps, 1.0), 3),
            "laplacian_var_full": round(lap_var, 2),
            "laplacian_var_roi": round(roi_lap, 2),
            "mean_brightness": round(mean_val, 2),
            "std_brightness": round(std_val, 2),
            "roi_mean": round(roi_mean, 2),
            "roi_std": round(roi_std, 2),
            "p5_brightness": round(p5, 2),
            "p95_brightness": round(p95, 2),
        })

    cap.release()

    # Determine diagnosis hypothesis based on pixel statistics
    diagnosis = ""
    evidence = []

    if target_flag == "low_texture":
        # Check if brightness is very high (flashbang) or very low (darkness/smoke) or uniform (wall)
        means = [s["mean_brightness"] for s in samples_info]
        stds = [s["std_brightness"] for s in samples_info]
        roi_stds = [s["roi_std"] for s in samples_info]
        avg_mean = np.mean(means) if means else 0
        avg_roi_std = np.mean(roi_stds) if roi_stds else 0

        if avg_mean > 200.0:
            diagnosis = "Flashbang bloom (high uniform brightness > 200, extremely low texture gradient)"
        elif avg_mean < 40.0:
            diagnosis = "Dark scene / dark shadow corridor / fade-to-black transition"
        elif avg_roi_std < 12.0:
            diagnosis = "Solid surface staring (untextured wall / floor / sky or full smoke volume)"
        else:
            diagnosis = "Low-contrast volumetric occlusion (smoke grenade or fog volume in central view)"
        evidence = [f"mean_brightness={round(avg_mean, 1)}", f"avg_roi_std={round(avg_roi_std, 1)}"]

    elif target_flag == "scene_cut":
        # Check frame diff or whether scene cut clusters at round ends / spectator cuts
        indices = flag_indices
        if len(indices) <= 3:
            diagnosis = "Discrete spectator camera snap / player perspective switch"
        elif len(indices) > total_frames * 0.05:
            diagnosis = "Post-death spectating jitter / rapid multi-perspective death cam"
        else:
            diagnosis = "Round transition cut / sudden death camera repositioning"
        evidence = [f"flag_count={len(indices)}", f"total_frames={total_frames}", f"cut_share={round(flag_share*100, 2)}%"]

    elif target_flag == "static_period":
        # Check where static period occurs: beginning (buy time / spawn freeze) or throughout (AFK)
        frac_in_first_200 = sum(1 for idx in flag_indices if idx < 200) / max(len(flag_indices), 1)
        if flag_share > 0.85:
            diagnosis = "Player AFK or spectating frozen dead body / prolonged pre-round warmup freeze"
        elif frac_in_first_200 > 0.60:
            diagnosis = "Standard pre-round buy freeze period before movement begins"
        else:
            diagnosis = "Defensive angle hold / passive camping posture with zero crosshair movement"
        evidence = [f"static_share={round(flag_share*100, 2)}%", f"early_share={round(frac_in_first_200*100, 1)}%"]

    return {
        "clip_id": clip_id,
        "video_path": str(video_path),
        "target_flag": target_flag,
        "total_frames": total_frames,
        "flagged_frames_count": len(flag_indices),
        "flag_share_pct": round(flag_share * 100.0, 2),
        "diagnosis_hypothesis": diagnosis,
        "evidence": evidence,
        "frame_samples": samples_info,
    }


def main():
    manifest = pd.read_csv(MANIFEST_PATH)
    path_map = {}
    for _, row in manifest.iterrows():
        vp = pathlib.Path(row["video_path"])
        path_map[vp.stem] = (vp, row["subset"])

    # Target outlier clips
    targets = {
        "low_texture": [
            ("g151-n-20220402174753329929803_de_dust2_round15_t_tick_105929_111151_player_76561199050197969", "csgo_competitive"),
            ("g151-c-20220402212855368210429_de_dust2_round4_ct_tick_32569_39638_player_76561198346885297", "csgo_competitive"),
            ("g151-c-20220408101229287323360_de_dust2_round7_t_tick_54494_62820_player_76561198325928293", "csgo_competitive"),
            ("clip_44_1768095394771", "valorant"),  # Valorant top outlier
        ],
        "scene_cut": [
            ("g151-c-20220402212855368210429_de_dust2_round5_ct_tick_39646_45139_player_76561198346885297", "csgo_competitive"),
            ("g151-c-20220408101229287323360_de_dust2_round23_t_tick_215628_218782_player_76561198271595372", "csgo_competitive"),
            ("g151-c-20220408101229287323360_de_dust2_round19_ct_tick_167238_172555_player_76561198325928293", "csgo_competitive"),
            ("clip_11_1768093066145", "valorant"),  # Valorant top outlier
        ],
        "static_period": [
            ("clip_9_1767991923243", "valorant"),
            ("g151-c-20220402212855368210429_de_dust2_round5_ct_tick_39646_45139_player_76561198346885297", "csgo_competitive"),
            ("clip_37_1768094934337", "valorant"),
            ("g151-c-20220402212855368210429_de_dust2_round14_t_tick_151104_153207_player_76561198398574836", "csgo_competitive"),
        ],
    }

    results = {}
    for flag_type, clips_list in targets.items():
        results[flag_type] = []
        for stem, dom in clips_list:
            if stem not in path_map:
                print(f"Stem {stem} not in manifest")
                continue
            vid_p, _ = path_map[stem]
            pq_p = FEATURES_DIR / dom / f"{stem}_features.parquet"
            print(f"Inspecting {flag_type} -> {stem} ({dom})...")
            info = inspect_clip_frames(stem, vid_p, pq_p, flag_type)
            results[flag_type].append(info)

    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nInspection complete. Results written to {OUT_REPORT}")


if __name__ == "__main__":
    main()
