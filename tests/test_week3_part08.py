"""tests/test_week3_part08.py
Pytest suite for Week 3 Part 8:
- Demonstrator notebook verification
- Summary report domain framing and metrics
- D3 held-out test train guard
- Labelling set import validation script (scripts/import_labelled_set.py)
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd
import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

import sys
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from nocturnum.train_detector import assert_no_d3_frames_in_training
from import_labelled_set import validate_yolo_export, check_directory_safety


def test_part08_files_exist() -> None:
    expected = [
        _REPO_ROOT / "notebooks" / "week3_object_detection_demo.ipynb",
        _REPO_ROOT / "reports" / "week3_summary.md",
        _REPO_ROOT / "reports" / "week3" / "part08_checklist.md",
        _REPO_ROOT / "scripts" / "import_labelled_set.py",
    ]
    for p in expected:
        assert p.is_file(), f"Missing Part 8 file: {p}"


def test_notebook_structure_and_contents() -> None:
    nb_path = _REPO_ROOT / "notebooks" / "week3_object_detection_demo.ipynb"
    with nb_path.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    assert "cells" in nb
    assert len(nb["cells"]) >= 10
    assert nb.get("nbformat") == 4

    all_text = ""
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        all_text += source + "\n"

    assert "CS:GO" in all_text
    assert "Valorant" in all_text
    assert "head_source" in all_text
    assert "deathmatch" in all_text.lower()
    assert "smoke-test" in all_text.lower() or "smoke test" in all_text.lower()


def test_d3_guard_clean_passes() -> None:
    valorant_yaml = _REPO_ROOT / "configs" / "datasets" / "valorant.yaml"
    d3_list = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_test_labelling_frames.txt"
    d3b_list = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_d3b_test_labelling_frames.txt"

    assert valorant_yaml.is_file()
    assert d3_list.is_file()
    assert d3b_list.is_file()

    # Must pass cleanly with zero errors on production config checking both D3 and D3b
    assert_no_d3_frames_in_training(valorant_yaml)
    assert_no_d3_frames_in_training(valorant_yaml, d3_list)
    assert_no_d3_frames_in_training(valorant_yaml, d3b_list)


def test_d3_guard_contaminated_fails(tmp_path: pathlib.Path) -> None:
    # Read first line from D3 list
    d3_list = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_test_labelling_frames.txt"
    lines = [l.strip() for l in d3_list.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) > 0
    forbidden_frame = lines[0]

    # Create dummy contaminated training list
    fake_train_list = tmp_path / "fake_train.txt"
    fake_train_list.write_text(f"some/clean/frame.jpg\n{forbidden_frame}\n", encoding="utf-8")

    fake_yaml = tmp_path / "fake_dataset.yaml"
    fake_yaml.write_text(
        f"path: {tmp_path.as_posix()}\ntrain: {fake_train_list.as_posix()}\nval: {fake_train_list.as_posix()}\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError) as exc_info:
        assert_no_d3_frames_in_training(fake_yaml, d3_list)

    assert "D3 Guard Violation" in str(exc_info.value)


def test_d3b_guard_contaminated_fails(tmp_path: pathlib.Path) -> None:
    # Read first line from D3b list
    d3b_list = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_d3b_test_labelling_frames.txt"
    assert d3b_list.is_file()
    lines = [l.strip() for l in d3b_list.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 40
    forbidden_frame = lines[0]

    fake_train_list = tmp_path / "fake_train_d3b.txt"
    fake_train_list.write_text(f"some/clean/frame.jpg\n{forbidden_frame}\n", encoding="utf-8")

    fake_yaml = tmp_path / "fake_dataset_d3b.yaml"
    fake_yaml.write_text(
        f"path: {tmp_path.as_posix()}\ntrain: {fake_train_list.as_posix()}\nval: {fake_train_list.as_posix()}\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError) as exc_info:
        assert_no_d3_frames_in_training(fake_yaml)

    assert "D3 Guard Violation" in str(exc_info.value)


def test_d3b_export_artifacts() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    d3_m = pd.read_csv(det_dir / "valorant_sunain_test_labelling_manifest.csv")
    d3b_m = pd.read_csv(det_dir / "valorant_sunain_d3b_test_labelling_manifest.csv")

    assert len(d3b_m) == 40
    d3_clips = set(d3_m["clip_id"].unique())
    d3b_clips = set(d3b_m["clip_id"].unique())

    # None of the 40 D3b clips should be in D3
    overlap = d3_clips.intersection(d3b_clips)
    assert len(overlap) == 0, f"D3b clips overlap with D3: {overlap}"

    # Check files exist
    d3b_list = det_dir / "valorant_sunain_d3b_test_labelling_frames.txt"
    assert d3b_list.is_file()
    lines = [l.strip() for l in d3b_list.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 40
    for p in lines:
        assert pathlib.Path(p).is_file(), f"Missing D3b image: {p}"

    export_dir = det_dir / "labelling" / "valorant_sunain_d3b_test_set"
    classes_path = export_dir / "classes.txt"
    guide_path = export_dir / "LABELLING_GUIDE.md"
    assert classes_path.is_file()
    assert guide_path.is_file()

    classes = [c.strip() for c in classes_path.read_text(encoding="utf-8").splitlines() if c.strip()]
    assert classes == ["enemy", "enemyhead", "teammate"]
    assert "crosshair" not in classes

    guide_text = guide_path.read_text(encoding="utf-8")
    assert "Do NOT label crosshair" in guide_text
    assert "1. `enemy`" in guide_text
    assert "2. `enemyhead`" in guide_text
    assert "3. `teammate`" in guide_text


def test_eval_d3_baseline_matches_summary() -> None:
    from eval_d3 import load_single_rec_test_baseline
    baseline = load_single_rec_test_baseline()

    summary_path = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "test_eval_summary.json"
    assert summary_path.is_file()
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    # Check overall
    assert baseline["all"]["instances"] == 145
    assert pytest.approx(baseline["all"]["precision"], abs=1e-4) == summary["overall"]["precision"]
    assert pytest.approx(baseline["all"]["recall"], abs=1e-4) == summary["overall"]["recall"]
    assert pytest.approx(baseline["all"]["map50"], abs=1e-4) == summary["overall"]["mAP50"]
    assert pytest.approx(baseline["all"]["map50_95"], abs=1e-4) == summary["overall"]["mAP50_95"]

    # Check per-class
    expected_instances = {"crosshair": 48, "enemy": 43, "enemyhead": 37, "teammate": 17}
    summary_classes = {c["class_name"]: c for c in summary["per_class"]}

    for cname, expected_inst in expected_instances.items():
        assert cname in baseline
        assert baseline[cname]["instances"] == expected_inst
        sc = summary_classes[cname]
        assert pytest.approx(baseline[cname]["precision"], abs=1e-4) == sc["precision"]
        assert pytest.approx(baseline[cname]["recall"], abs=1e-4) == sc["recall"]
        assert pytest.approx(baseline[cname]["map50"], abs=1e-4) == sc["mAP50"]
        assert pytest.approx(baseline[cname]["map50_95"], abs=1e-4) == sc["mAP50_95"]


def test_import_labelled_set_safety() -> None:
    raw_dir = _REPO_ROOT / "csgo_competitive_dataset"
    with pytest.raises(PermissionError) as exc_info:
        check_directory_safety(raw_dir)
    assert "STRICT SAFETY VIOLATION" in str(exc_info.value)


def test_import_labelled_set_validation(tmp_path: pathlib.Path) -> None:
    # Setup mock valid dataset
    dataset_dir = tmp_path / "mock_dataset"
    dataset_dir.mkdir()
    
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("Head\nTarget\nTeammate\n", encoding="utf-8")

    # Image 1: valid
    img1 = dataset_dir / "frame_001.jpg"
    img1.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
    lbl1 = dataset_dir / "frame_001.txt"
    lbl1.write_text("0 0.5 0.5 0.1 0.1\n1 0.5 0.6 0.2 0.4\n", encoding="utf-8")

    # Image 2: valid empty (background)
    img2 = dataset_dir / "frame_002.jpg"
    img2.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
    lbl2 = dataset_dir / "frame_002.txt"
    lbl2.write_text("", encoding="utf-8")

    frame_list = tmp_path / "expected_frames.txt"
    frame_list.write_text(f"{img1.name}\n{img2.name}\n", encoding="utf-8")

    # Validate clean mock export
    res = validate_yolo_export(dataset_dir, classes_file, frame_list)
    assert res["status"] == "PASS"
    assert res["images_found"] == 2
    assert res["labels_found"] == 2
    assert res["total_boxes"] == 2
    assert res["class_counts"]["Head"] == 1
    assert res["class_counts"]["Target"] == 1
    assert res["class_counts"]["Teammate"] == 0

    # Add invalid box: out of bounds coordinate
    lbl1.write_text("0 1.5 0.5 0.1 0.1\n", encoding="utf-8")
    res_bad = validate_yolo_export(dataset_dir, classes_file, frame_list)
    assert res_bad["status"] == "FAIL"
    assert res_bad["coordinate_errors_count"] > 0

    # Add invalid class ID
    lbl1.write_text("99 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    res_bad_cls = validate_yolo_export(dataset_dir, classes_file, frame_list)
    assert res_bad_cls["status"] == "FAIL"
    assert len(res_bad_cls["unknown_class_counts"]) > 0


def test_week3_summary_framing() -> None:
    summary_path = _REPO_ROOT / "reports" / "week3_summary.md"
    content = summary_path.read_text(encoding="utf-8")

    # Required domain framing phrases
    assert "deathmatch-domain measurement" in content.lower()
    assert "single-recording smoke-test feasibility" in content.lower()
    assert "documented limitation" in content.lower()
    assert "head_source" in content
    assert "d2: cs:go competitive" in content.lower()
    assert "d3: valorant sunain test" in content.lower()
    assert "d3b" in content.lower()
    assert "insufficient teammate data (24 train examples, 6 enemy examples in 80 frames)" in content.lower()


def test_d2_d3_import_reports_exist() -> None:
    rep_d2 = _REPO_ROOT / "reports" / "csgo_d2_labelling_import_report.md"
    rep_d3 = _REPO_ROOT / "reports" / "valorant_d3_labelling_import_report.md"

    assert rep_d2.is_file(), "CS:GO D2 import report missing"
    assert rep_d3.is_file(), "Valorant D3 import report missing"

    content_d2 = rep_d2.read_text(encoding="utf-8")
    content_d3 = rep_d3.read_text(encoding="utf-8")

    assert "PASS" in content_d2
    assert "PASS" in content_d3
    assert "54" in content_d2  # 54 empty frames reported
    assert "crosshair bloom" in content_d3.lower()


def test_d3_evaluation_artifacts() -> None:
    rep_d3 = _REPO_ROOT / "reports" / "d3_eval_report.md"
    assert rep_d3.is_file(), "D3 eval report missing"
    content = rep_d3.read_text(encoding="utf-8")

    assert "0.633" in content  # reconciled single-recording crosshair mAP50
    assert "0.496" in content  # reconciled single-recording teammate mAP50
    assert "145" in content    # reconciled single-recording total instances
    assert "0.282" in content
    assert "Insufficient sample (3 inst)" in content

    # Check path lists exist
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    assert (det_dir / "valorant_d3_all.txt").is_file()
    assert (det_dir / "valorant_d3_1080p.txt").is_file()
    assert (det_dir / "valorant_d3_1200p.txt").is_file()


def test_csgo_comp_finetune_artifacts() -> None:
    rep_csgo = _REPO_ROOT / "reports" / "csgo_comp_finetune_report.md"
    assert rep_csgo.is_file(), "CS:GO comp finetune report missing"
    content = rep_csgo.read_text(encoding="utf-8")

    assert "0.936" in content  # test split mAP50
    assert "Teammate" in content
    assert "Teammates Detected as `Target`" in content

    # Check model weights and path lists
    best_pt = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo_comp" / "weights" / "best.pt"
    assert best_pt.is_file(), "CS:GO comp best.pt missing"

    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    train_txt = det_dir / "csgo_comp_train.txt"
    holdout_txt = det_dir / "csgo_comp_holdout_20.txt"
    assert train_txt.is_file()
    assert holdout_txt.is_file()

    train_lines = [l.strip() for l in train_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_lines = [l.strip() for l in holdout_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(train_lines) == 390
    assert len(holdout_lines) == 20


def test_d3b_import_and_eval_artifacts() -> None:
    rep_import = _REPO_ROOT / "reports" / "valorant_d3b_labelling_import_report.md"
    rep_eval = _REPO_ROOT / "reports" / "d3b_eval_report.md"
    summary_json = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "d3b_eval_summary.json"

    assert rep_import.is_file(), "D3b import report missing"
    assert rep_eval.is_file(), "D3b eval report missing"
    assert summary_json.is_file(), "D3b eval summary json missing"

    # Verify import report contents
    content_imp = rep_import.read_text(encoding="utf-8")
    assert "PASS" in content_imp
    assert "40" in content_imp
    assert "68" in content_imp

    # Verify evaluation report contents
    content_eval = rep_eval.read_text(encoding="utf-8")
    assert "0.911" in content_eval  # enemy mAP50
    assert "0.622" in content_eval  # enemyhead mAP50
    assert "0.872" in content_eval  # teammate mAP50
    assert "0.556" in content_eval  # enemyhead recall
    assert "27" in content_eval     # enemy instance count

    # Verify summary JSON
    with summary_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["counts"]["enemy"] == 27
    assert data["counts"]["enemyhead"] == 27
    assert data["counts"]["teammate"] == 14
    assert pytest.approx(data["per_class"]["enemy"]["mAP50"], abs=1e-3) == 0.911
    assert pytest.approx(data["per_class"]["enemyhead"]["mAP50"], abs=1e-3) == 0.622
    assert pytest.approx(data["per_class"]["teammate"]["mAP50"], abs=1e-3) == 0.872

    # Check path lists
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    assert (det_dir / "valorant_d3b_all.txt").is_file()
    assert (det_dir / "valorant_d3b_1080p.txt").is_file()
    assert (det_dir / "valorant_d3b_1200p.txt").is_file()

    all_lines = [l.strip() for l in (det_dir / "valorant_d3b_all.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(all_lines) == 40

