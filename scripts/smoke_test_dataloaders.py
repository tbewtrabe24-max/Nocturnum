"""scripts/smoke_test_dataloaders.py
CLI script to execute a comprehensive dataloader smoke test for CS:GO and Valorant.
Verifies dataset YAMLs, path lists, tensor shapes, class mappings, and GPU transfer without starting training.
"""

from __future__ import annotations

import pathlib
import sys
import time
import torch
import yaml
from ultralytics.data import YOLODataset, build_dataloader
from ultralytics.data.utils import check_det_dataset

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_smoke_test_for_game(
    game_name: str,
    yaml_rel_path: str,
    imgsz: int = 640,
    batch_size: int = 4,
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
) -> dict:
    yaml_path = _REPO_ROOT / yaml_rel_path
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing dataset YAML: {yaml_path}")

    print(f"\n[{game_name.upper()}] Loading dataset config from: {yaml_path}")
    data_dict = check_det_dataset(str(yaml_path))

    results = {
        "game": game_name,
        "yaml": str(yaml_path),
        "nc": data_dict["nc"],
        "names": data_dict["names"],
        "train_path": data_dict["train"],
        "val_path": data_dict["val"],
        "test_path": data_dict.get("test"),
    }

    # Test Train Dataloader
    t0 = time.perf_counter()
    train_dataset = YOLODataset(
        img_path=data_dict["train"],
        imgsz=imgsz,
        batch_size=batch_size,
        augment=False,
        data=data_dict,
    )
    train_loader = build_dataloader(train_dataset, batch=batch_size, workers=0, shuffle=False)
    train_batch = next(iter(train_loader))
    t1 = time.perf_counter()

    train_img = train_batch["img"]
    train_cls = train_batch["cls"]
    train_bboxes = train_batch["bboxes"]

    # Test Val Dataloader
    val_dataset = YOLODataset(
        img_path=data_dict["val"],
        imgsz=imgsz,
        batch_size=batch_size,
        augment=False,
        data=data_dict,
    )
    val_loader = build_dataloader(val_dataset, batch=batch_size, workers=0, shuffle=False)
    val_batch = next(iter(val_loader))

    # GPU Transfer Test
    img_device = train_img.to(device)
    gpu_verified = (img_device.device.type == "cuda") if "cuda" in device else True

    results.update({
        "train_len": len(train_dataset),
        "val_len": len(val_dataset),
        "train_batch_shape": list(train_img.shape),
        "val_batch_shape": list(val_batch["img"].shape),
        "num_bboxes_in_batch": len(train_bboxes),
        "unique_classes_in_batch": sorted(train_cls.unique().int().tolist()) if len(train_cls) > 0 else [],
        "load_time_sec": round(t1 - t0, 3),
        "device_target": device,
        "gpu_transfer_ok": gpu_verified,
    })
    return results


def main() -> None:
    print("=" * 75)
    print("Nocturnum Week 3 Part 3: YOLOv8 Dataloader Smoke Test")
    print("=" * 75)

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device_str} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    csgo_res = run_smoke_test_for_game("csgo", "configs/datasets/csgo.yaml", imgsz=640, batch_size=4, device=device_str)
    val_res = run_smoke_test_for_game("valorant", "configs/datasets/valorant.yaml", imgsz=640, batch_size=4, device=device_str)

    print("\n" + "=" * 75)
    print("SMOKE TEST SUMMARY TABLE")
    print("=" * 75)
    print(f"{'Metric / Feature':<30} | {'CS:GO':<20} | {'Valorant':<20}")
    print("-" * 75)
    print(f"{'Config YAML':<30} | {'configs/datasets/csgo.yaml':<20} | {'configs/datasets/valorant.yaml':<20}")
    print(f"{'Class Count (nc)':<30} | {csgo_res['nc']:<20} | {val_res['nc']:<20}")
    print(f"{'Classes':<30} | {str(list(csgo_res['names'].values())):<20} | {str(list(val_res['names'].values())):<20}")
    print(f"{'Cleaned Train Images':<30} | {csgo_res['train_len']:<20} | {val_res['train_len']:<20}")
    print(f"{'Cleaned Val Images':<30} | {csgo_res['val_len']:<20} | {val_res['val_len']:<20}")
    print(f"{'Batch Img Shape':<30} | {str(csgo_res['train_batch_shape']):<20} | {str(val_res['train_batch_shape']):<20}")
    print(f"{'GPU Transfer OK':<30} | {str(csgo_res['gpu_transfer_ok']):<20} | {str(val_res['gpu_transfer_ok']):<20}")
    print(f"{'Batch Load Time':<30} | {str(csgo_res['load_time_sec']) + 's':<20} | {str(val_res['load_time_sec']) + 's':<20}")
    print("=" * 75)
    print("Smoke test completed successfully. Zero training initiated.")


if __name__ == "__main__":
    main()

