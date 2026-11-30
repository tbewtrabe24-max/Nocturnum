"""src/nocturnum/train_detector.py
Reusable YOLOv8 detector training and artifact logging module.
Handles configuration resolution, GPU memory profiling, training invocation, and training metadata recording.
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
import sys
import time
from typing import Any, Dict, Optional, Union

import torch
import yaml
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def assert_no_d3_frames_in_training(
    data_yaml_path: Union[pathlib.Path, str],
    d3_list_path: Optional[Union[pathlib.Path, str]] = None,
) -> None:
    """Guard to ensure that no frames reserved for the D3 or D3b held-out test sets ever appear in training.

    Raises RuntimeError if any overlap is detected.
    """
    yaml_p = pathlib.Path(data_yaml_path).resolve()
    if not yaml_p.is_file():
        return

    reserved_list_paths: list[pathlib.Path] = []
    if d3_list_path is None:
        p_d3 = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_test_labelling_frames.txt"
        p_d3b = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_d3b_test_labelling_frames.txt"
        if p_d3.is_file():
            reserved_list_paths.append(p_d3)
        if p_d3b.is_file():
            reserved_list_paths.append(p_d3b)
    else:
        explicit_p = pathlib.Path(d3_list_path).resolve()
        if explicit_p.is_file():
            reserved_list_paths.append(explicit_p)

    if not reserved_list_paths:
        return

    # Collect reserved D3 and D3b identifiers (filenames and stems)
    reserved_names: set[str] = set()
    reserved_stems: set[str] = set()
    for lp in reserved_list_paths:
        lines = [l.strip() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for l in lines:
            p = pathlib.Path(l)
            reserved_names.add(p.name)
            reserved_stems.add(p.stem)

    # Inspect data yaml train entry
    with yaml_p.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    train_entry = data_cfg.get("train")
    if not train_entry:
        return

    train_p = pathlib.Path(train_entry)
    if not train_p.is_absolute():
        train_p = (yaml_p.parent / train_p).resolve()

    train_files: list[pathlib.Path] = []
    if train_p.is_file():
        # Text file with image paths
        lines = [l.strip() for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        train_files = [pathlib.Path(l) for l in lines]
    elif train_p.is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            train_files.extend(train_p.glob(ext))

    train_names = {p.name for p in train_files}
    train_stems = {p.stem for p in train_files}

    name_intersection = train_names.intersection(reserved_names)
    stem_intersection = train_stems.intersection(reserved_stems)

    if name_intersection or stem_intersection:
        violating = sorted(list(name_intersection | stem_intersection))
        raise RuntimeError(
            f"D3 Guard Violation: {len(violating)} frame(s) reserved for the D3 held-out test set "
            f"were found in the training dataset ({yaml_p}):\n"
            f"Violations: {violating[:10]}"
        )


def resolve_training_args(
    config_path: Union[pathlib.Path, str],
    game_name: str,
) -> Dict[str, Any]:
    """Resolve training hyperparameters from configs/detection.yaml for a given game."""
    cfg_p = pathlib.Path(config_path).resolve()
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Detection config not found: {cfg_p}")

    with cfg_p.open("r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    if "training" not in full_cfg or game_name not in full_cfg["training"]:
        raise KeyError(f"Training configuration for '{game_name}' not found in {cfg_p}")

    game_cfg = full_cfg["training"][game_name]
    global_cfg = full_cfg["training"]

    # Resolve paths relative to repo root
    data_yaml = str((_REPO_ROOT / game_cfg["data"]).resolve().as_posix())
    model_path = str((_REPO_ROOT / game_cfg.get("model", global_cfg.get("model"))).resolve().as_posix())
    project_dir = str((_REPO_ROOT / game_cfg.get("project", global_cfg.get("project_root", "data/derived/models/week3"))).resolve().as_posix())

    resolved = {
        "data": data_yaml,
        "model": model_path,
        "epochs": int(game_cfg.get("epochs", global_cfg.get("epochs", 50))),
        "imgsz": int(game_cfg.get("image_size", global_cfg.get("image_size", 640))),
        "batch": int(game_cfg.get("batch", global_cfg.get("batch", 8))),
        "workers": int(game_cfg.get("workers", global_cfg.get("workers", 2))),
        "device": game_cfg.get("device", global_cfg.get("device", 0)),
        "patience": int(game_cfg.get("patience", global_cfg.get("patience", 10))),
        "seed": int(game_cfg.get("seed", global_cfg.get("seed", 42))),
        "amp": bool(game_cfg.get("amp", global_cfg.get("amp", True))),
        "project": project_dir,
        "name": game_cfg.get("name", game_name),
        "save_period": int(global_cfg.get("save_period", 10)),
        "exist_ok": True,
        "verbose": True,
        "val": True,
    }
    return resolved


def record_environment_metadata(out_path: pathlib.Path) -> Dict[str, Any]:
    """Capture exact runtime environment versions for reproducibility."""
    import ultralytics
    import torchvision

    metadata = {
        "timestamp": str(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())),
        "python_version": str(sys.version),
        "platform": str(platform.platform()),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "ultralytics_version": str(ultralytics.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda) if torch.cuda.is_available() else None,
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(metadata, f, sort_keys=False)
    return metadata


def train_detector(
    training_args: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute YOLOv8 training, monitor GPU memory, and record training run artifacts."""
    out_run_dir = pathlib.Path(training_args["project"]) / training_args["name"]
    out_run_dir.mkdir(parents=True, exist_ok=True)

    # Record environment metadata before launch
    env_meta_path = out_run_dir / "environment.yaml"
    env_meta = record_environment_metadata(env_meta_path)

    # Save resolved training config copy
    config_copy_path = out_run_dir / "resolved_train_config.yaml"
    with config_copy_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(training_args, f, sort_keys=False)

    print(f"\nInitializing YOLO model from checkpoint: {training_args['model']}")
    model = YOLO(training_args["model"])

    # Reset CUDA memory stats
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    # Enforce D3 held-out test guard
    if "data" in training_args:
        assert_no_d3_frames_in_training(training_args["data"])

    t_start = time.perf_counter()

    # Launch Ultralytics training
    print("Beginning training run...")
    train_results = model.train(
        data=training_args["data"],
        epochs=training_args["epochs"],
        imgsz=training_args["imgsz"],
        batch=training_args["batch"],
        workers=training_args["workers"],
        device=training_args["device"],
        patience=training_args["patience"],
        seed=training_args["seed"],
        amp=training_args["amp"],
        project=training_args["project"],
        name=training_args["name"],
        exist_ok=training_args["exist_ok"],
        verbose=training_args["verbose"],
        val=training_args["val"],
    )

    t_end = time.perf_counter()
    duration_sec = round(t_end - t_start, 2)

    peak_vram_mb = 0.0
    if torch.cuda.is_available():
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    # Verify output weights
    best_pt = out_run_dir / "weights" / "best.pt"
    last_pt = out_run_dir / "weights" / "last.pt"
    results_csv = out_run_dir / "results.csv"

    # Read training summary from results.csv if present
    epochs_completed = 0
    final_metrics: Dict[str, float] = {}
    if results_csv.is_file():
        import pandas as pd
        rdf = pd.read_csv(results_csv)
        rdf.columns = [c.strip() for c in rdf.columns]
        epochs_completed = len(rdf)
        if epochs_completed > 0:
            last_row = rdf.iloc[-1].to_dict()
            for k, v in last_row.items():
                try:
                    final_metrics[k] = float(v)
                except Exception:
                    pass

    summary = {
        "status": "SUCCESS",
        "game": training_args["name"],
        "duration_seconds": duration_sec,
        "duration_formatted": f"{int(duration_sec // 60)}m {int(duration_sec % 60)}s",
        "epochs_completed": epochs_completed,
        "early_stopped": epochs_completed < training_args["epochs"],
        "peak_vram_mb": peak_vram_mb,
        "best_weights": str(best_pt.as_posix()),
        "last_weights": str(last_pt.as_posix()),
        "results_csv": str(results_csv.as_posix()),
        "final_metrics": final_metrics,
        "environment": env_meta,
    }

    summary_json_path = out_run_dir / "training_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTraining completed in {summary['duration_formatted']}!")
    print(f"Peak VRAM used: {peak_vram_mb} MB")
    print(f"Best weights: {best_pt} ({best_pt.stat().st_size if best_pt.is_file() else 'MISSING'} bytes)")
    print(f"Summary saved: {summary_json_path}")

    return summary
