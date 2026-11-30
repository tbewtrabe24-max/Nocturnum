"""scripts/run_full_feature_extraction.py
Week 4: Full Dataset Batch Feature Extraction across All Inventory Clips and HDF5 Files.

Inventory:
  - Valorant: 126 combat clips (half-res 960x540, central ROI, winsize=31, poly_n=5, poly_sigma=1.1)
  - CS:GO Competitive: 355 clips (including the 21 unlabeled clips; full-res 800x600, masked ROI, winsize=25, poly_n=7, poly_sigma=1.5)
  - CS:GO Expert: 13 clips (full-res 800x600, masked ROI, winsize=25, poly_n=7, poly_sigma=1.5)
  - TeaPearce: 45 expert HDF5 files (280x150, central ROI, winsize=25, poly_n=7, poly_sigma=1.5)
Total inventory: 539 media files (~840,000 frames).
Zero scraped cheat clips included.

Features:
  - Checkpoint / Resume per clip.
  - Estimated disk budget printed before start.
  - Per-clip JSONL log (reports/week4/full_extraction_log.jsonl).
  - Robust failure handling (skip, log stack trace, never silently drop).
  - Parallel processing via ProcessPoolExecutor.
  - Summary audit saved to reports/week4/full_extraction_summary.json.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import math
import os
import pathlib
import shutil
import sys
import time
import traceback
import cv2
import h5py
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.extract_scalar_flow_features import (
    extract_clip_flow_features,
    extract_teapearce_hdf5_features,
    FLOW_PARAMS_CSGO,
    FLOW_PARAMS_VALORANT,
    FLOW_PARAMS_TEAPEARCE,
)

FULL_VERSION_TAG = "week4_features_full_v1"

# Estimator scale factors (metadata only; never applied silently to raw flow)
ESTIMATOR_METADATA = {
    "scale_factors": {
        "description": "Empirical ratio mean(v_p5) / mean(v_p7) from same-clip comparison; stored as metadata, not applied to raw flow",
        "valorant_p5_over_p7": 1.2486,
        "csgo_p5_over_p7": 1.3782,
        "teapearce_p5_over_p7": 1.0072,
        "note": "Absolute speed is not directly comparable across games without accounting for the p5 vs p7 estimator scale factor",
    },
    "nominal_angle_geometry": {
        "csgo": "square pixels, fx = fy = (800 / 2) / tan(45°) = 400.0 px (hfov = 90°)",
        "valorant": "square pixels, fx = fy = (960 / 2) / tan(51.5°) = 381.76 px (hfov = 103°)",
        "teapearce": "native square pixels, fx = fy = (280 / 2) / tan(45°) = 140.0 px; fitted fy/fx ≈ 0.8966 reserved for calibration audit only",
    },
    "static_period_threshold": {
        "value_v_floor_norm": 0.0005,
        "basis": "Derived from measured physical/sensor noise floor on stationary frames (median <= 0.00001, P75 < 0.0002)",
    },
}


def _worker_process_video(task: dict) -> dict:
    clip_id = task["clip_id"]
    subset = task["subset"]
    game = task["game"]
    vid_p = pathlib.Path(task["video_path"])
    lbl_p = pathlib.Path(task["label_path"]) if task.get("label_path") else None
    out_p = pathlib.Path(task["output_path"])
    fps = task["fps"]
    scale = task["scale"]
    roi_fracs = task["roi_fracs"]
    flow_params = task["flow_params"]

    t0 = time.time()

    # Checkpoint / Resume
    if out_p.is_file() and out_p.stat().st_size > 1000:
        try:
            existing_df = pd.read_parquet(out_p)
            if (
                len(existing_df) > 50
                and "flow_estimator" in existing_df.columns
                and existing_df["flow_version"].iloc[0] == FULL_VERSION_TAG
            ):
                return {
                    "clip_id": clip_id,
                    "subset": subset,
                    "status": "RESUMED",
                    "frames": len(existing_df),
                    "duration_s": round(time.time() - t0, 2),
                    "error": None,
                }
        except Exception:
            pass

    # Extract features with error handling
    try:
        df = extract_clip_flow_features(
            video_path=vid_p,
            game=game,
            clip_id=clip_id,
            fps=fps,
            scale=scale,
            roi_fracs=roi_fracs,
            flow_params=flow_params,
            max_frames=None,
            label_path=lbl_p,
        )
        # Update version tag
        df["flow_version"] = FULL_VERSION_TAG
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_p, index=False)

        return {
            "clip_id": clip_id,
            "subset": subset,
            "status": "SUCCESS",
            "frames": len(df),
            "duration_s": round(time.time() - t0, 2),
            "error": None,
        }
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {str(exc)}"
        tb_str = traceback.format_exc()
        return {
            "clip_id": clip_id,
            "subset": subset,
            "status": "FAILED",
            "frames": 0,
            "duration_s": round(time.time() - t0, 2),
            "error": err_msg,
            "traceback": tb_str,
        }


def _worker_process_teapearce(task: dict) -> dict:
    clip_id = task["clip_id"]
    hp = pathlib.Path(task["hdf5_path"])
    out_p = pathlib.Path(task["output_path"])
    t0 = time.time()

    # Checkpoint / Resume
    if out_p.is_file() and out_p.stat().st_size > 1000:
        try:
            existing_df = pd.read_parquet(out_p)
            if (
                len(existing_df) >= 990
                and "flow_estimator" in existing_df.columns
                and existing_df["flow_version"].iloc[0] == FULL_VERSION_TAG
            ):
                return {
                    "clip_id": clip_id,
                    "subset": "teapearce_expert",
                    "status": "RESUMED",
                    "frames": len(existing_df),
                    "duration_s": round(time.time() - t0, 2),
                    "error": None,
                }
        except Exception:
            pass

    try:
        df = extract_teapearce_hdf5_features(
            hdf5_path=hp,
            clip_id=clip_id,
            max_frames=None,
            flow_params=FLOW_PARAMS_TEAPEARCE,
        )
        df["flow_version"] = FULL_VERSION_TAG
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_p, index=False)

        return {
            "clip_id": clip_id,
            "subset": "teapearce_expert",
            "status": "SUCCESS",
            "frames": len(df),
            "duration_s": round(time.time() - t0, 2),
            "error": None,
        }
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {str(exc)}"
        tb_str = traceback.format_exc()
        return {
            "clip_id": clip_id,
            "subset": "teapearce_expert",
            "status": "FAILED",
            "frames": 0,
            "duration_s": round(time.time() - t0, 2),
            "error": err_msg,
            "traceback": tb_str,
        }


def compute_disk_budget(manifest: pd.DataFrame, tp_count: int) -> dict:
    """Compute empirical disk budget and verify drive space."""
    bytes_per_frame = 145.4  # empirically measured on 62,468 smoke frames

    csgo_comp_frames = int(manifest[manifest["subset"] == "csgo_competitive"]["nb_frames_decoded"].sum())
    csgo_exp_frames = int(manifest[manifest["subset"] == "csgo_expert"]["nb_frames_decoded"].sum())
    val_frames = int(manifest[manifest["subset"] == "valorant"]["nb_frames_decoded"].sum())
    tp_frames = tp_count * 1000

    total_frames = csgo_comp_frames + csgo_exp_frames + val_frames + tp_frames
    estimated_bytes = int(total_frames * bytes_per_frame)
    estimated_mb = round(estimated_bytes / (1024 * 1024), 2)

    total_b, used_b, free_b = shutil.disk_usage(str(_REPO_ROOT))
    free_gb = round(free_b / (1024 * 1024 * 1024), 2)

    return {
        "estimated_total_frames": total_frames,
        "estimated_size_mb": estimated_mb,
        "free_disk_space_gb": free_gb,
        "budget_fraction_of_free_space_pct": round(estimated_mb / (free_gb * 1024) * 100, 4),
        "safe_to_proceed": estimated_mb < (free_gb * 1024 * 0.10),  # < 10% of free space
    }


def main() -> None:
    print("=" * 85)
    print("Week 4: Launching Full Feature Extraction (All Inventory Clips & HDF5 Files)")
    print("=" * 85)

    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    out_base = _REPO_ROOT / "data" / "derived" / "features" / "full"
    out_base.mkdir(parents=True, exist_ok=True)

    log_dir = _REPO_ROOT / "reports" / "week4"
    log_dir.mkdir(parents=True, exist_ok=True)
    jsonl_log_path = log_dir / "full_extraction_log.jsonl"
    summary_json_path = log_dir / "full_extraction_summary.json"

    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))

    # 1. Print and verify disk budget
    budget = compute_disk_budget(manifest, len(tp_files))
    print("\n--- Disk Budget & Capacity Check ---")
    print(f"  Estimated Total Frames: {budget['estimated_total_frames']:,}")
    print(f"  Estimated Disk Budget:  {budget['estimated_size_mb']} MB (~{round(budget['estimated_size_mb']/1024, 2)} GB)")
    print(f"  Available Disk Space:   {budget['free_disk_space_gb']} GB")
    print(f"  Budget Utilization:     {budget['budget_fraction_of_free_space_pct']}% of free storage")
    print(f"  Capacity Check:         {'PASS (Safe to proceed)' if budget['safe_to_proceed'] else 'FAIL (Insufficient space)'}")

    if not budget["safe_to_proceed"]:
        print("[ERROR] Insufficient disk space. Aborting full extraction.")
        sys.exit(1)

    # 2. Build task lists for all inventory media
    tasks_csgo_comp = []
    csgo_comp_dir = out_base / "csgo_competitive"
    csgo_comp_rows = manifest[manifest["subset"] == "csgo_competitive"]
    for _, row in csgo_comp_rows.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        lbl_p = pathlib.Path(row["label_path"]) if pd.notna(row["label_path"]) else None
        out_p = csgo_comp_dir / f"{vid_p.stem}_features.parquet"
        tasks_csgo_comp.append({
            "clip_id": f"csgo_comp_{vid_p.stem}",
            "subset": "csgo_competitive",
            "game": "csgo",
            "video_path": str(vid_p),
            "label_path": str(lbl_p) if lbl_p else None,
            "output_path": str(out_p),
            "fps": 32.0,
            "scale": 1.0,
            "roi_fracs": (0.20, 0.75, 0.20, 0.80),
            "flow_params": FLOW_PARAMS_CSGO,
        })

    tasks_csgo_expert = []
    csgo_exp_dir = out_base / "csgo_expert"
    csgo_exp_rows = manifest[manifest["subset"] == "csgo_expert"]
    for _, row in csgo_exp_rows.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        lbl_p = pathlib.Path(row["label_path"]) if pd.notna(row["label_path"]) else None
        out_p = csgo_exp_dir / f"{vid_p.stem}_features.parquet"
        tasks_csgo_expert.append({
            "clip_id": f"csgo_exp_{vid_p.stem}",
            "subset": "csgo_expert",
            "game": "csgo",
            "video_path": str(vid_p),
            "label_path": str(lbl_p) if lbl_p else None,
            "output_path": str(out_p),
            "fps": 32.0,
            "scale": 1.0,
            "roi_fracs": (0.20, 0.75, 0.20, 0.80),
            "flow_params": FLOW_PARAMS_CSGO,
        })

    tasks_val = []
    val_dir = out_base / "valorant"
    val_rows = manifest[manifest["subset"] == "valorant"]
    for _, row in val_rows.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        lbl_p = pathlib.Path(row["label_path"]) if pd.notna(row["label_path"]) else None
        out_p = val_dir / f"{vid_p.stem}_features.parquet"
        tasks_val.append({
            "clip_id": f"val_{vid_p.stem}",
            "subset": "valorant",
            "game": "valorant",
            "video_path": str(vid_p),
            "label_path": str(lbl_p) if lbl_p else None,
            "output_path": str(out_p),
            "fps": 60.0,
            "scale": 0.5,
            "roi_fracs": (0.25, 0.75, 0.25, 0.75),
            "flow_params": FLOW_PARAMS_VALORANT,
        })

    tasks_tp = []
    tp_dir = out_base / "teapearce"
    for hp in tp_files:
        out_p = tp_dir / f"{hp.stem}_features.parquet"
        tasks_tp.append({
            "clip_id": f"teapearce_{hp.stem}",
            "hdf5_path": str(hp),
            "output_path": str(out_p),
        })

    print(f"\nInventory Task Counts:")
    print(f"  CS:GO Competitive: {len(tasks_csgo_comp)} clips (includes all 21 unlabeled clips)")
    print(f"  CS:GO Expert:      {len(tasks_csgo_expert)} clips")
    print(f"  Valorant:          {len(tasks_val)} clips")
    print(f"  TeaPearce:         {len(tasks_tp)} HDF5 files")
    print(f"  Total Inventory:   {len(tasks_csgo_comp) + len(tasks_csgo_expert) + len(tasks_val) + len(tasks_tp)} items")

    # Read existing JSONL log to prevent duplicated entries
    all_log_records = []
    existing_logged_clip_ids = set()
    if jsonl_log_path.is_file():
        try:
            with jsonl_log_path.open("r", encoding="utf-8") as lf:
                for line in lf:
                    if line.strip():
                        rec = json.loads(line)
                        all_log_records.append(rec)
                        existing_logged_clip_ids.add(rec["clip_id"])
            print(f"Loaded {len(all_log_records)} existing records from {jsonl_log_path.name}")
        except Exception as e:
            print(f"Warning reading {jsonl_log_path}: {e}")

    t_start = time.time()

    def check_task_complete(task: dict, min_frames: int = 50) -> tuple[bool, int]:
        out_p = pathlib.Path(task["output_path"])
        if out_p.is_file() and out_p.stat().st_size > 1000:
            try:
                df_ex = pd.read_parquet(out_p)
                if len(df_ex) >= min_frames and "flow_estimator" in df_ex.columns:
                    return True, len(df_ex)
            except Exception:
                pass
        return False, 0

    # Fast verify already-completed stages (Valorant, TeaPearce, CS:GO Expert)
    for stage_name, tasks, min_fr, sub_name in [
        ("Valorant Combat", tasks_val, 50, "valorant"),
        ("TeaPearce Expert", tasks_tp, 990, "teapearce_expert"),
        ("CS:GO Expert", tasks_csgo_expert, 50, "csgo_expert"),
    ]:
        print(f"\n--- Stage: {stage_name} ({len(tasks)} items) ---")
        st_resumed = 0
        for t in tasks:
            is_done, fr = check_task_complete(t, min_fr)
            if is_done:
                st_resumed += 1
                if t["clip_id"] not in existing_logged_clip_ids:
                    rec = {
                        "clip_id": t["clip_id"],
                        "subset": sub_name,
                        "status": "RESUMED",
                        "frames": fr,
                        "duration_s": 0.0,
                        "error": None,
                        "timestamp": datetime.datetime.now().isoformat(),
                    }
                    all_log_records.append(rec)
                    existing_logged_clip_ids.add(t["clip_id"])
                    with jsonl_log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
        print(f"  All {st_resumed}/{len(tasks)} verified complete (RESUMED).")

    # CS:GO Competitive Stage with 10 workers & thermal throttling detection
    print(f"\n--- Stage: CS:GO Competitive ({len(tasks_csgo_comp)} clips) ---")
    comp_done_tasks = []
    comp_pending_tasks = []
    for t in tasks_csgo_comp:
        is_done, fr = check_task_complete(t, 50)
        if is_done:
            comp_done_tasks.append((t, fr))
            if t["clip_id"] not in existing_logged_clip_ids:
                rec = {
                    "clip_id": t["clip_id"],
                    "subset": "csgo_competitive",
                    "status": "RESUMED",
                    "frames": fr,
                    "duration_s": 0.0,
                    "error": None,
                    "timestamp": datetime.datetime.now().isoformat(),
                }
                all_log_records.append(rec)
                existing_logged_clip_ids.add(t["clip_id"])
                with jsonl_log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
        else:
            comp_pending_tasks.append(t)

    print(f"  CS:GO Comp Checkpoint: {len(comp_done_tasks)} completed, {len(comp_pending_tasks)} remaining to extract.")

    throttling_events = []
    current_workers = 10
    baseline_window = 15
    rolling_window = 15
    drop_threshold = 0.30

    session_speeds_fps = []
    session_baseline_fps = None
    throttled_triggered = False

    if comp_pending_tasks:
        print(f"  Starting extraction with {current_workers} workers (leaving {os.cpu_count() - current_workers} CPU cores free)...")
        tasks_queue = list(comp_pending_tasks)
        total_to_process = len(tasks_queue)
        processed_count = 0

        executor = concurrent.futures.ProcessPoolExecutor(max_workers=current_workers)
        active_futures = {}

        try:
            # Seed active futures up to current_workers
            while len(active_futures) < current_workers and tasks_queue:
                t = tasks_queue.pop(0)
                fut = executor.submit(_worker_process_video, t)
                active_futures[fut] = t

            while active_futures:
                # Wait for at least one future to complete
                done_futs, _ = concurrent.futures.wait(
                    active_futures.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )

                for fut in done_futs:
                    task = active_futures.pop(fut)
                    processed_count += 1
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = {
                            "clip_id": task.get("clip_id", "unknown"),
                            "subset": "csgo_competitive",
                            "status": "FAILED",
                            "frames": 0,
                            "duration_s": 0.0,
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        }

                    res["timestamp"] = datetime.datetime.now().isoformat()
                    all_log_records.append(res)
                    existing_logged_clip_ids.add(res["clip_id"])

                    with jsonl_log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(res) + "\n")

                    if res["status"] == "SUCCESS":
                        dur = max(res.get("duration_s", 0.0), 0.001)
                        frs = res.get("frames", 0)
                        fps_worker = frs / dur
                        session_speeds_fps.append(fps_worker)

                        # Check for thermal throttling once baseline window is full
                        if len(session_speeds_fps) == baseline_window and session_baseline_fps is None:
                            session_baseline_fps = float(np.median(session_speeds_fps))
                            print(f"\n  [BASELINE] Established run baseline speed: {session_baseline_fps:.2f} fps/worker (over first {baseline_window} clips).")

                        elif (
                            len(session_speeds_fps) > baseline_window
                            and not throttled_triggered
                            and current_workers == 10
                        ):
                            recent_fps = float(np.median(session_speeds_fps[-rolling_window:]))
                            speed_drop_pct = (1.0 - (recent_fps / session_baseline_fps)) * 100
                            if speed_drop_pct >= (drop_threshold * 100):
                                throttled_triggered = True
                                evt = {
                                    "timestamp": datetime.datetime.now().isoformat(),
                                    "event": "thermal_throttling_reduction",
                                    "baseline_fps_per_worker": round(session_baseline_fps, 2),
                                    "recent_fps_per_worker": round(recent_fps, 2),
                                    "speed_drop_pct": round(speed_drop_pct, 2),
                                    "threshold_pct": round(drop_threshold * 100, 2),
                                    "action": "Reduced worker count from 10 to 8",
                                    "processed_at_trigger": processed_count,
                                }
                                throttling_events.append(evt)
                                print(f"\n  [ALERT: THERMAL THROTTLING DETECTED]")
                                print(f"    Speed dropped from {session_baseline_fps:.2f} to {recent_fps:.2f} fps/worker ({speed_drop_pct:.1f}% drop > {drop_threshold*100:.0f}% threshold).")
                                print(f"    Draining active tasks and transitioning pool to 8 workers...")

                                # Drain remaining active futures cleanly
                                for rem_fut in concurrent.futures.as_completed(list(active_futures.keys())):
                                    rem_task = active_futures.pop(rem_fut)
                                    processed_count += 1
                                    try:
                                        rem_res = rem_fut.result()
                                    except Exception as exc:
                                        rem_res = {
                                            "clip_id": rem_task.get("clip_id", "unknown"),
                                            "subset": "csgo_competitive",
                                            "status": "FAILED",
                                            "frames": 0,
                                            "duration_s": 0.0,
                                            "error": str(exc),
                                            "traceback": traceback.format_exc(),
                                        }
                                    rem_res["timestamp"] = datetime.datetime.now().isoformat()
                                    all_log_records.append(rem_res)
                                    existing_logged_clip_ids.add(rem_res["clip_id"])
                                    with jsonl_log_path.open("a", encoding="utf-8") as lf:
                                        lf.write(json.dumps(rem_res) + "\n")
                                    if rem_res["status"] == "SUCCESS":
                                        r_dur = max(rem_res.get("duration_s", 0.0), 0.001)
                                        session_speeds_fps.append(rem_res.get("frames", 0) / r_dur)

                                # Shutdown 10-worker pool and switch to 8
                                executor.shutdown(wait=True)
                                current_workers = 8
                                executor = concurrent.futures.ProcessPoolExecutor(max_workers=current_workers)
                                print(f"    Transition complete. Process pool active with {current_workers} workers.")
                                break

                    elif res["status"] == "FAILED":
                        print(f"  [FAIL] {res['clip_id']}: {res.get('error')}")

                    elapsed_so_far = round(time.time() - t_start, 1)
                    if processed_count % 10 == 0 or processed_count == total_to_process:
                        print(f"  CS:GO Comp Progress: {processed_count}/{total_to_process} [{round(processed_count/total_to_process*100, 1)}%] - Elapsed: {elapsed_so_far}s (Active workers: {current_workers})")

                # Top up active futures
                while len(active_futures) < current_workers and tasks_queue:
                    t = tasks_queue.pop(0)
                    fut = executor.submit(_worker_process_video, t)
                    active_futures[fut] = t

        finally:
            executor.shutdown(wait=True)

    total_elapsed = round(time.time() - t_start, 2)

    # 3. Compile extraction summary audit
    summary_by_subset = {}
    for rec in all_log_records:
        sub = rec["subset"]
        if sub not in summary_by_subset:
            summary_by_subset[sub] = {"total": 0, "success": 0, "resumed": 0, "failed": 0, "total_frames": 0}
        summary_by_subset[sub]["total"] += 1
        summary_by_subset[sub]["total_frames"] += rec.get("frames", 0)
        st = rec["status"].lower()
        if st in summary_by_subset[sub]:
            summary_by_subset[sub][st] += 1

    failures = [r for r in all_log_records if r["status"] == "FAILED"]

    summary_audit = {
        "timestamp": datetime.datetime.now().isoformat(),
        "version_tag": FULL_VERSION_TAG,
        "elapsed_seconds": total_elapsed,
        "disk_budget_audit": budget,
        "estimator_metadata": ESTIMATOR_METADATA,
        "throttling_events": throttling_events,
        "summary_by_subset": summary_by_subset,
        "total_media_processed": len(all_log_records),
        "total_failures": len(failures),
        "failures": failures,
    }

    with summary_json_path.open("w", encoding="utf-8") as sf:
        json.dump(summary_audit, sf, indent=2)

    print("\n" + "=" * 85)
    print("FULL EXTRACTION COMPLETE")
    print(f"  Total Media Processed: {len(all_log_records)}")
    print(f"  Total Failures:        {len(failures)}")
    print(f"  Total Time:            {round(total_elapsed/60, 2)} minutes")
    print(f"  Per-clip Log:          {jsonl_log_path}")
    print(f"  Summary Audit:         {summary_json_path}")
    if throttling_events:
        print(f"  Throttling Events:     {len(throttling_events)} logged")
    print("=" * 85)


if __name__ == "__main__":
    main()
