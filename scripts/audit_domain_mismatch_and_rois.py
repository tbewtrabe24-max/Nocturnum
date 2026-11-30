"""scripts/audit_domain_mismatch_and_rois.py
Audits domain mismatches between clean baseline clips and cheat clips.
Designs fractional ROI presets for new aspect ratios (16:9 720p / 1080p)
and renders mask overlay verification images.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import cv2
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

# Output paths
OUT_DIR = _REPO_ROOT / "reports" / "week5"
ROI_MASKS_DIR = OUT_DIR / "roi_masks"
ROI_MASKS_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_JSON_PATH = OUT_DIR / "domain_mismatch_audit.json"

# ROI Presets
# Format: (y1_frac, y2_frac, x1_frac, x2_frac)
ROI_PRESETS = {
    "csgo_4x3_clean": {
        "aspect_ratio": "4:3",
        "description": "CS:GO Clean 4:3 baseline (800x600)",
        "roi_fracs": (0.20, 0.75, 0.20, 0.80),
        "excluded": "Top timer/score (0-0.20), bottom viewmodel/HUD (0.75-1.0), left radar (0-0.20), right killfeed (0.80-1.0)",
    },
    "csgo_16x9_cheat": {
        "aspect_ratio": "16:9",
        "description": "CS:GO Cheat 16:9 proposed (1280x720, 1920x1080)",
        "roi_fracs": (0.20, 0.70, 0.22, 0.78),
        "excluded": "Top timer/round stats (0-0.20), bottom viewmodel & ammo/health (0.70-1.0), left radar (0-0.22), right killfeed (0.78-1.0)",
    },
    "valorant_clean": {
        "aspect_ratio": "16:9 & 16:10",
        "description": "Valorant Clean baseline (1080p, 1200p)",
        "roi_fracs": (0.25, 0.75, 0.25, 0.75),
        "excluded": "Top scoreboard/minimap (0-0.25), bottom abilities/health (0.75-1.0), lateral borders (0-0.25, 0.75-1.0)",
    },
    "valorant_16x9_cheat": {
        "aspect_ratio": "16:9",
        "description": "Valorant Cheat 16:9 proposed (1080p, 720p)",
        "roi_fracs": (0.25, 0.72, 0.25, 0.75),
        "excluded": "Top scoreboard/minimap (0-0.25), bottom weapon recoil/abilities (0.72-1.0), side killfeeds/watermarks (0-0.25, 0.75-1.0)",
    },
}


def create_roi_overlay(
    image: np.ndarray,
    roi_fracs: tuple[float, float, float, float],
    title: str,
    preset_name: str,
    excluded_info: str,
) -> np.ndarray:
    """Renders semi-transparent mask outside ROI and draws green bounding box and HUD text."""
    h, w = image.shape[:2]
    y1_f, y2_f, x1_f, x2_f = roi_fracs
    y1, y2 = int(y1_f * h), int(y2_f * h)
    x1, x2 = int(x1_f * w), int(x2_f * w)

    overlay = image.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255

    # Darken / tint the excluded regions
    darkened = (image * 0.35).astype(np.uint8)
    # Add a slight red tint to excluded regions
    darkened[:, :, 2] = np.clip(darkened[:, :, 2] + 40, 0, 255)

    composite = np.where(mask[:, :, None] == 255, image, darkened)

    # Draw bright green rectangle around ROI
    cv2.rectangle(composite, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw corner crosshairs / reticle markers
    arm = min(w, h) // 40
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        cv2.drawMarker(composite, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, arm, 2)

    # Center crosshair of ROI
    mid_x, mid_y = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.drawMarker(composite, (mid_x, mid_y), (0, 255, 0), cv2.MARKER_CROSS, arm // 2, 1)

    # Top banner with metadata
    banner_h = 75
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = (20, 20, 20)

    cv2.putText(banner, f"NOCTURNUM ROI AUDIT: {title}", (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    roi_info = f"Preset: {preset_name} | Bounds: [{x1}:{x2}, {y1}:{y2}] ({(x2-x1)}x{(y2-y1)} px) | Coverage: {((x2-x1)*(y2-y1))/(w*h)*100:.1f}%"
    cv2.putText(banner, roi_info, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    cv2.putText(banner, f"Excluded: {excluded_info}", (15, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

    final_img = np.vstack([banner, composite])
    return final_img


def run_domain_mismatch_audit():
    print("=" * 80)
    print("Week 5: Auditing Domain Mismatches and Generating ROI Overlays")
    print("=" * 80)

    # 1. Load clean manifest
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p) if manifest_p.exists() else None

    # 2. Load cheat provenance
    prov_p = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
    prov_df = pd.read_csv(prov_p)

    audit_summary = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "clean_baseline": {},
        "cheat_clips": {},
        "mismatches": {},
        "roi_presets": ROI_PRESETS,
    }

    # Clean stats
    if manifest is not None:
        csgo_comp = manifest[manifest["subset"] == "csgo_competitive"]
        csgo_exp = manifest[manifest["subset"] == "csgo_expert"]
        val_clean = manifest[manifest["subset"] == "valorant"]

        audit_summary["clean_baseline"] = {
            "csgo_competitive": {
                "clips_count": len(csgo_comp),
                "total_frames": int(csgo_comp["nb_frames_decoded"].sum()),
                "total_duration_s": round(float(csgo_comp["nb_frames_decoded"].sum()) / 32.0, 1),
                "resolutions": csgo_comp["resolution_group"].value_counts().to_dict(),
                "fps": 32.0,
                "aspect_ratio": "4:3 (800x600)",
                "nominal_hfov_deg": 90.0,
                "players_count": 27,
                "matches_count": 5,
            },
            "csgo_expert": {
                "clips_count": len(csgo_exp),
                "total_frames": int(csgo_exp["nb_frames_decoded"].sum()),
                "resolutions": csgo_exp["resolution_group"].value_counts().to_dict(),
                "fps": 32.0,
                "aspect_ratio": "4:3 (800x600)",
            },
            "valorant": {
                "clips_count": len(val_clean),
                "total_frames": int(val_clean["nb_frames_decoded"].sum()),
                "total_duration_s": round(float(val_clean["nb_frames_decoded"].sum()) / 60.0, 1),
                "resolutions": val_clean["resolution_group"].value_counts().to_dict(),
                "fps": 60.0,
                "aspect_ratio": "16:9 (1080p: 120 clips), 16:10 (1200p: 6 clips)",
                "nominal_hfov_deg": 103.0,
                "sessions_count": 8,
                "players_count": 1,
            },
        }

    # Cheat stats
    csgo_cheat = prov_df[prov_df["game"] == "csgo"]
    val_cheat = prov_df[prov_df["game"] == "valorant"]

    audit_summary["cheat_clips"] = {
        "csgo": {
            "clips_count": len(csgo_cheat),
            "total_duration_s": round(float(csgo_cheat["duration_s"].sum()), 2),
            "resolutions": csgo_cheat["resolution"].value_counts().to_dict(),
            "fps_distribution": csgo_cheat["fps"].value_counts().to_dict(),
            "duration_s_stats": {
                "min": float(csgo_cheat["duration_s"].min()),
                "median": float(csgo_cheat["duration_s"].median()),
                "max": float(csgo_cheat["duration_s"].max()),
            },
            "aspect_ratio": "16:9 exclusively (720p & 1080p)",
            "nominal_hfov_deg": 106.26,  # 16:9 CS:GO Hor+ FOV corresponding to 90 deg 4:3
        },
        "valorant": {
            "clips_count": len(val_cheat),
            "total_duration_s": round(float(val_cheat["duration_s"].sum()), 2),
            "resolutions": val_cheat["resolution"].value_counts().to_dict(),
            "fps_distribution": val_cheat["fps"].value_counts().to_dict(),
            "duration_s_stats": {
                "min": float(val_cheat["duration_s"].min()),
                "median": float(val_cheat["duration_s"].median()),
                "max": float(val_cheat["duration_s"].max()),
            },
            "aspect_ratio": "16:9 exclusively (1080p: 9 clips, 720p: 1 clip)",
            "nominal_hfov_deg": 103.0,
        },
    }

    # Confounder Mismatches Analysis
    audit_summary["mismatches"] = {
        "csgo": [
            {
                "confounder": "Resolution & Aspect Ratio",
                "clean": "800x600 (4:3, ratio 1.333)",
                "cheat": "1280x720 / 1920x1080 (16:9, ratio 1.778)",
                "severity": "CRITICAL",
                "risk": "Any raw pixel displacement, bounding box size, or screen coordinate leaks ground truth 100%.",
                "mitigation": "Normalize all displacements by frame width W on both axes; use fractional bounding box coordinates.",
            },
            {
                "confounder": "Framerate (FPS)",
                "clean": "32.0 fps fixed (demos)",
                "cheat": "60.0 fps (3 clips) and 30.0 fps (1 clip)",
                "severity": "CRITICAL",
                "risk": "Frame-to-frame displacement dt differs by 1.875x. Raw frame-step acceleration or jerk trivially separates domains.",
                "mitigation": "All kinematics MUST be converted to physical seconds (dt = 1/fps; acc = dv * fps; reversal rate in reversals/sec).",
            },
            {
                "confounder": "Field of View (FOV) Geometry",
                "clean": "Horizontal FOV = 90.0° (native 4:3 CS:GO)",
                "cheat": "Horizontal FOV = 106.26° (native 16:9 CS:GO Hor+ expansion maintaining 73.74° vertical FOV)",
                "severity": "HIGH",
                "risk": "Focal length formula fx = (W/2)/tan(HFOV/2) will miscalculate angular speeds if 90° is assumed on 16:9.",
                "mitigation": "Use aspect-ratio aware focal length: HFOV = 2*atan((W/H)*tan(deg2rad(73.74/2))), fx = (W/2)/tan(deg2rad(HFOV/2)).",
            },
            {
                "confounder": "Duration & Round Structure",
                "clean": "Round clips (~45s median, structured competitive 5v5 defusal)",
                "cheat": "Montages / continuous sessions up to 374.9s with edits and spectator transitions",
                "severity": "MEDIUM",
                "risk": "Duration features or window coverage differences.",
                "mitigation": "Use fixed-length 2.0s and 4.0s sliding windows with strict moving-frame minimums.",
            },
        ],
        "valorant": [
            {
                "confounder": "Player Homogeneity (Clean)",
                "clean": "1 single player POV across all 8 sessions (Sunain)",
                "cheat": "Multiple distinct anonymous web creators / cheaters across YouTube",
                "severity": "HIGH",
                "risk": "Model may learn Sunain's individual mouse-holding habits vs everyone else, rather than cheat behavior.",
                "mitigation": "All evaluation is provisional until same-source clean clips (from same creators) are added.",
            },
            {
                "confounder": "Watermarks and Cheat UI Overlays",
                "clean": "Clean HUD only, no streamer watermarks, no bounding boxes",
                "cheat": "Visible ESP boxes, snaplines, FOV circles, ImGui cheat menus, YouTube channel logos",
                "severity": "CRITICAL",
                "risk": "Optical flow tracking cheat UI elements or stationary watermarks instead of player aim movement.",
                "mitigation": "Strict central ROI cropping + human annotation of overlays + exclusion of menu segments.",
            },
        ],
    }

    with AUDIT_JSON_PATH.open("w", encoding="utf-8") as fp:
        json.dump(audit_summary, fp, indent=2)
    print(f"Audit JSON written to: {AUDIT_JSON_PATH}")

    # 3. Generate ROI Mask Overlays
    # Let's render overlays for:
    # - Representative CS:GO clean (800x600)
    # - CS:GO cheat 720p
    # - CS:GO cheat 1080p
    # - Representative Valorant clean 1080p
    # - Valorant cheat 1080p
    # - Valorant cheat 720p
    # Also render overlays for ALL 14 cheat clips to guarantee thorough visual inspection!

    print("\nGenerating ROI verification overlay images...")

    # A. Clean Baselines
    clean_samples = [
        ("csgo", "csgo_4x3_clean", pathlib.Path(r"C:\AI Projects\Nocturnum\csgo_competitive_dataset\data\data\expert_1654766145.mp4")),
        ("valorant", "valorant_clean", pathlib.Path(r"C:\AI Projects\Nocturnum\Valorant_data\Dataset\Valorant\Action\clip_10_1767845234741.mp4")),
    ]

    for game, preset_key, vpath in clean_samples:
        if vpath.exists():
            cap = cv2.VideoCapture(str(vpath))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                preset = ROI_PRESETS[preset_key]
                overlay = create_roi_overlay(
                    frame,
                    preset["roi_fracs"],
                    f"Clean Baseline ({game.upper()})",
                    preset_key,
                    preset["excluded"],
                )
                out_img = ROI_MASKS_DIR / f"clean_baseline_{game}_roi.jpg"
                cv2.imwrite(str(out_img), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print(f"  [SAVED] {out_img.name} ({overlay.shape[1]}x{overlay.shape[0]})")

    # B. All 14 Cheat Clips
    for _, row in prov_df.iterrows():
        cid = row["clip_id"]
        game = row["game"]
        fname = row["local_filename"]
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname

        if not vpath.exists():
            continue

        cap = cv2.VideoCapture(str(vpath))
        # Seek to 25% of clip to catch in-game combat rather than intro
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_f = max(10, int(total_f * 0.25))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            continue

        preset_key = f"{game}_16x9_cheat"
        preset = ROI_PRESETS[preset_key]

        overlay = create_roi_overlay(
            frame,
            preset["roi_fracs"],
            f"Cheat Clip: {cid} ({game.upper()})",
            preset_key,
            preset["excluded"],
        )
        out_img = ROI_MASKS_DIR / f"{cid}_roi_mask.jpg"
        cv2.imwrite(str(out_img), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"  [SAVED] {out_img.name} ({overlay.shape[1]}x{overlay.shape[0]})")

    print("\nAll ROI mask overlays generated successfully!")


if __name__ == "__main__":
    run_domain_mismatch_audit()
