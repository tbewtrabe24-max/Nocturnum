"""
Audit expert pipeline artifacts vs competitive clean clips.
Compares:
- Duplicate-frame fraction (consecutive frame diff < threshold)
- Static-frame noise floor & optical flow magnitude on static frames
- Bitrate, codec, resolution, container metadata
- Frame-to-frame dt distribution
"""
import os
import glob
import json
import cv2
import numpy as np
import pandas as pd

def analyze_clip(clip_path, max_frames=600):
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    file_size_bytes = os.path.getsize(clip_path)
    duration_s = total_frames / fps if fps > 0 else 0
    bitrate_kbps = (file_size_bytes * 8 / 1000.0) / duration_s if duration_s > 0 else 0
    
    # Analyze frame differences & flow
    prev_gray = None
    frame_diffs = []
    flow_mags = []
    timestamps = []
    
    frame_count = 0
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get frame timestamp in ms if available
        msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        timestamps.append(msec)
        
        # Canonical resize width 800 for CSGO
        scale = 800.0 / width if width > 0 else 1.0
        new_h = int(height * scale)
        frame_resized = cv2.resize(frame, (800, new_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        
        # Central ROI to avoid HUD
        h, w = gray.shape
        roi = gray[int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)]
        
        if prev_gray is not None:
            # Absolute difference
            diff = np.mean(np.abs(roi.astype(float) - prev_gray.astype(float)))
            frame_diffs.append(diff)
            
            # If static or near-static frame (diff < 1.0), compute Farneback flow to measure noise floor
            # To be efficient, compute flow on sample of pairs
            if frame_count % 5 == 0:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, roi, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                flow_mags.append(np.mean(mag))
        
        prev_gray = roi
        frame_count += 1
        
    cap.release()
    
    frame_diffs = np.array(frame_diffs)
    # Duplicate frame: diff < 0.5 or 0.1
    dup_frac_05 = float(np.mean(frame_diffs < 0.5)) if len(frame_diffs) > 0 else 0.0
    dup_frac_01 = float(np.mean(frame_diffs < 0.1)) if len(frame_diffs) > 0 else 0.0
    mean_diff = float(np.mean(frame_diffs)) if len(frame_diffs) > 0 else 0.0
    
    # dt distribution
    timestamps = np.array(timestamps)
    if len(timestamps) > 1:
        dts = np.diff(timestamps) # in ms
        dt_mean = float(np.mean(dts))
        dt_std = float(np.std(dts))
    else:
        dt_mean, dt_std = 0.0, 0.0
        
    mean_flow_mag = float(np.mean(flow_mags)) if len(flow_mags) > 0 else 0.0
    
    return {
        "clip_name": os.path.basename(clip_path),
        "file_size_kb": file_size_bytes / 1024.0,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration_s,
        "bitrate_kbps": bitrate_kbps,
        "dup_frac_05": dup_frac_05,
        "dup_frac_01": dup_frac_01,
        "mean_frame_diff": mean_diff,
        "mean_flow_mag": mean_flow_mag,
        "dt_mean_ms": dt_mean,
        "dt_std_ms": dt_std
    }

def main():
    expert_paths = sorted(glob.glob('csgo_competitive_dataset/data/data/expert_*.mp4'))
    print(f"Analyzing {len(expert_paths)} expert clips...")
    expert_results = []
    for p in expert_paths:
        res = analyze_clip(p)
        if res:
            res["group"] = "csgo_expert"
            expert_results.append(res)
            
    # Sample 20 competitive clips
    all_comp_paths = sorted([p for p in glob.glob('csgo_competitive_dataset/data/data/*.mp4') if not os.path.basename(p).startswith('expert_')])
    print(f"Analyzing sample of 20 clean competitive clips from {len(all_comp_paths)} total...")
    np.random.seed(42)
    sample_comp = np.random.choice(all_comp_paths, size=min(20, len(all_comp_paths)), replace=False)
    comp_results = []
    for p in sample_comp:
        res = analyze_clip(p)
        if res:
            res["group"] = "csgo_competitive"
            comp_results.append(res)
            
    df_expert = pd.DataFrame(expert_results)
    df_comp = pd.DataFrame(comp_results)
    
    summary = {
        "expert": {
            "count": len(df_expert),
            "width": [int(x) for x in df_expert["width"].unique()],
            "height": [int(x) for x in df_expert["height"].unique()],
            "fps_mean": float(df_expert["fps"].mean()),
            "bitrate_kbps_mean": float(df_expert["bitrate_kbps"].mean()),
            "bitrate_kbps_std": float(df_expert["bitrate_kbps"].std()),
            "dup_frac_05_mean": float(df_expert["dup_frac_05"].mean()),
            "dup_frac_01_mean": float(df_expert["dup_frac_01"].mean()),
            "mean_frame_diff_mean": float(df_expert["mean_frame_diff"].mean()),
            "mean_flow_mag_mean": float(df_expert["mean_flow_mag"].mean()),
            "dt_std_ms_mean": float(df_expert["dt_std_ms"].mean())
        },
        "competitive": {
            "count": len(df_comp),
            "width": [int(x) for x in df_comp["width"].unique()],
            "height": [int(x) for x in df_comp["height"].unique()],
            "fps_mean": float(df_comp["fps"].mean()),
            "bitrate_kbps_mean": float(df_comp["bitrate_kbps"].mean()),
            "bitrate_kbps_std": float(df_comp["bitrate_kbps"].std()),
            "dup_frac_05_mean": float(df_comp["dup_frac_05"].mean()),
            "dup_frac_01_mean": float(df_comp["dup_frac_01"].mean()),
            "mean_frame_diff_mean": float(df_comp["mean_frame_diff"].mean()),
            "mean_flow_mag_mean": float(df_comp["mean_flow_mag"].mean()),
            "dt_std_ms_mean": float(df_comp["dt_std_ms"].mean())
        }
    }
    
    out_path = 'reports/week6/expert_pipeline_artifacts_audit.json'
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved artifact audit summary to {out_path}")
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
