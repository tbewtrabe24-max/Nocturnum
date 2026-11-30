"""scripts/import_labelled_set.py
CLI script to validate a user-annotated Roboflow YOLO export directory.

Checks performed:
1. Directory safety: Enforces that the target input directory is NOT a raw dataset directory.
2. Label file completeness: Ensures every image has a corresponding .txt label file (empty files allowed for zero detections).
3. Frame list alignment: Matches the set of annotated images against an expected path/frame list (flags missing or extra frames).
4. Class validation: Checks all class IDs against the reference classes.txt (or data.yaml).
5. Box coordinate validity: Validates that all coordinates (x, y, w, h) are floats within [0, 1] and bounds [0, 1].

Outputs:
- Generates a detailed Markdown validation report (--output-report).
- STRICT SAFETY: Read-only access to all inputs. Never writes into raw dataset folders.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Raw directories that must NEVER be modified or targeted for annotation writeback
_PROTECTED_RAW_DIRS = [
    "CS-Go.v1i.yolov8",
    "Valorant object detection image dataset",
    "csgo_competitive_dataset",
    "Valorant_data",
    "dataset_aim_expert",
]


def check_directory_safety(target_dir: pathlib.Path) -> None:
    """Ensure target directory is not within protected raw dataset directories."""
    resolved_target = target_dir.resolve()
    for prot in _PROTECTED_RAW_DIRS:
        prot_path = (_REPO_ROOT / prot).resolve()
        if prot_path == resolved_target or prot_path in resolved_target.parents:
            raise PermissionError(
                f"STRICT SAFETY VIOLATION: Directory {target_dir} is located inside protected "
                f"raw dataset directory {prot_path}. Script execution aborted."
            )


def load_expected_frame_list(frame_list_path: pathlib.Path) -> Set[str]:
    """Load expected filenames/stems from a frame list file."""
    if not frame_list_path.is_file():
        raise FileNotFoundError(f"Frame list file not found: {frame_list_path}")

    lines = [l.strip() for l in frame_list_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected_stems = set()
    for l in lines:
        expected_stems.add(pathlib.Path(l).stem)
    return expected_stems


def load_reference_classes(classes_path: pathlib.Path) -> List[str]:
    """Load class names from classes.txt or data.yaml."""
    if not classes_path.is_file():
        raise FileNotFoundError(f"Classes reference file not found: {classes_path}")

    if classes_path.suffix.lower() in [".yaml", ".yml"]:
        import yaml
        with classes_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names", [])
        if isinstance(names, dict):
            return [names[i] for i in sorted(names.keys())]
        return list(names)

    lines = [l.strip() for l in classes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines


def clean_rf_stem(s: str) -> str:
    """Normalize a filename stem by stripping Roboflow hash suffixes (e.g. .rf.hash or _png.rf.hash)."""
    if ".rf." in s:
        s = s.split(".rf.")[0]
        for ext in ["_png", "_jpg", "_jpeg", "_bmp"]:
            if s.endswith(ext):
                s = s[:-len(ext)]
    return s


def find_dataset_pairs(input_dir: pathlib.Path) -> List[Tuple[pathlib.Path, Optional[pathlib.Path]]]:
    """Find all image files in input_dir (recursively or flat) and match with .txt labels."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    pairs: List[Tuple[pathlib.Path, Optional[pathlib.Path]]] = []

    # Check for YOLO subfolder structures (e.g. images/ and labels/ or train/images etc.)
    all_images = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in image_extensions]

    for img_path in sorted(all_images):
        # Look for corresponding .txt label
        # 1. Same directory
        same_dir_txt = img_path.with_suffix(".txt")
        if same_dir_txt.is_file():
            pairs.append((img_path, same_dir_txt))
            continue

        # 2. Parallel labels directory (e.g., images/foo.jpg -> labels/foo.txt)
        parts = list(img_path.parts)
        if "images" in parts:
            idx = parts.index("images")
            parts[idx] = "labels"
            label_cand = pathlib.Path(*parts).with_suffix(".txt")
            if label_cand.is_file():
                pairs.append((img_path, label_cand))
                continue

        # Missing label file
        pairs.append((img_path, None))

    return pairs


def validate_yolo_export(
    input_dir: pathlib.Path,
    classes_file: pathlib.Path,
    frame_list: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Validate user-labelled Roboflow YOLO export."""
    check_directory_safety(input_dir)

    expected_classes = load_reference_classes(classes_file)
    expected_stems = load_expected_frame_list(frame_list) if frame_list else None

    # Check if input_dir contains its own classes.txt or data.yaml
    input_classes_file = input_dir / "classes.txt"
    if not input_classes_file.is_file() and (input_dir / "data.yaml").is_file():
        input_classes_file = input_dir / "data.yaml"

    classes_match_ref = True
    input_classes = None
    if input_classes_file.is_file():
        input_classes = load_reference_classes(input_classes_file)
        if set(input_classes) != set(expected_classes):
            classes_match_ref = False
    else:
        # Fallback to reference classes if no local metadata file
        input_classes = expected_classes

    pairs = find_dataset_pairs(input_dir)

    images_found = len(pairs)
    labels_found = 0
    missing_labels: List[str] = []
    
    found_stems = {clean_rf_stem(img.stem) for img, _ in pairs}
    missing_expected_frames: List[str] = []
    unexpected_extra_frames: List[str] = []

    if expected_stems is not None:
        missing_expected_frames = sorted(list(expected_stems - found_stems))
        unexpected_extra_frames = sorted(list(found_stems - expected_stems))

    total_boxes = 0
    empty_frames_count = 0
    class_counts: Dict[str, int] = {c: 0 for c in expected_classes}
    unknown_class_counts: Dict[int, int] = {}
    
    coordinate_errors: List[Dict[str, Any]] = []
    syntax_errors: List[Dict[str, Any]] = []

    for img_path, lbl_path in pairs:
        if lbl_path is None or not lbl_path.is_file():
            missing_labels.append(img_path.name)
            continue

        labels_found += 1
        content = lbl_path.read_text(encoding="utf-8")
        lines = [l.strip() for l in content.splitlines() if l.strip()]

        if len(lines) == 0:
            empty_frames_count += 1

        for line_num, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                syntax_errors.append({
                    "file": lbl_path.name,
                    "line": line_num,
                    "content": line,
                    "error": f"Expected 5 tokens (class_id x y w h), found {len(parts)}",
                })
                continue

            # Class ID check
            try:
                class_id = int(parts[0])
            except ValueError:
                syntax_errors.append({
                    "file": lbl_path.name,
                    "line": line_num,
                    "content": line,
                    "error": f"Invalid class ID: '{parts[0]}'",
                })
                continue

            # Resolve class name by matching names
            if input_classes and 0 <= class_id < len(input_classes):
                cname = input_classes[class_id]
                if cname in class_counts:
                    class_counts[cname] += 1
                else:
                    unknown_class_counts[class_id] = unknown_class_counts.get(class_id, 0) + 1
            elif 0 <= class_id < len(expected_classes):
                cname = expected_classes[class_id]
                class_counts[cname] += 1
            else:
                unknown_class_counts[class_id] = unknown_class_counts.get(class_id, 0) + 1

            # Bounding box bounds check
            try:
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
            except ValueError:
                syntax_errors.append({
                    "file": lbl_path.name,
                    "line": line_num,
                    "content": line,
                    "error": "Non-numeric coordinate value",
                })
                continue

            total_boxes += 1
            
            # Check range [0, 1] with small float epsilon 1e-4
            eps = 1e-4
            x_min = x_center - width / 2.0
            x_max = x_center + width / 2.0
            y_min = y_center - height / 2.0
            y_max = y_center + height / 2.0

            out_of_bounds = False
            reasons = []

            if not (0.0 - eps <= x_center <= 1.0 + eps):
                out_of_bounds = True
                reasons.append(f"x_center={x_center:.5f} out of [0, 1]")
            if not (0.0 - eps <= y_center <= 1.0 + eps):
                out_of_bounds = True
                reasons.append(f"y_center={y_center:.5f} out of [0, 1]")
            if width <= 0.0 or width > 1.0 + eps:
                out_of_bounds = True
                reasons.append(f"width={width:.5f} not in (0, 1]")
            if height <= 0.0 or height > 1.0 + eps:
                out_of_bounds = True
                reasons.append(f"height={height:.5f} not in (0, 1]")
            if x_min < -eps or x_max > 1.0 + eps:
                out_of_bounds = True
                reasons.append(f"x range [{x_min:.5f}, {x_max:.5f}] exceeds [0, 1]")
            if y_min < -eps or y_max > 1.0 + eps:
                out_of_bounds = True
                reasons.append(f"y range [{y_min:.5f}, {y_max:.5f}] exceeds [0, 1]")

            if out_of_bounds:
                coordinate_errors.append({
                    "file": lbl_path.name,
                    "line": line_num,
                    "class_id": class_id,
                    "coords": (x_center, y_center, width, height),
                    "reasons": reasons,
                })

    is_valid = (
        len(missing_labels) == 0
        and len(missing_expected_frames) == 0
        and len(unexpected_extra_frames) == 0
        and len(unknown_class_counts) == 0
        and len(syntax_errors) == 0
        and len(coordinate_errors) == 0
        and classes_match_ref
    )

    report_dict = {
        "status": "PASS" if is_valid else "FAIL",
        "input_dir": str(input_dir.resolve().as_posix()),
        "classes_file": str(classes_file.resolve().as_posix()),
        "expected_classes": expected_classes,
        "classes_match_ref": classes_match_ref,
        "input_classes": input_classes,
        "images_found": images_found,
        "labels_found": labels_found,
        "empty_frames_count": empty_frames_count,
        "missing_labels": missing_labels,
        "expected_frames_count": len(expected_stems) if expected_stems else None,
        "missing_expected_frames": missing_expected_frames,
        "unexpected_extra_frames": unexpected_extra_frames,
        "total_boxes": total_boxes,
        "class_counts": class_counts,
        "unknown_class_counts": unknown_class_counts,
        "syntax_errors_count": len(syntax_errors),
        "syntax_errors": syntax_errors[:20],
        "coordinate_errors_count": len(coordinate_errors),
        "coordinate_errors": coordinate_errors[:20],
    }
    return report_dict


def generate_markdown_report(report_data: Dict[str, Any], notes: Optional[List[str]] = None) -> str:
    """Format validation summary as GitHub Flavored Markdown."""
    lines = [
        "# Roboflow Labelled Set Import & Validation Report",
        "",
        f"**Validation Verdict:** `{'PASS' if report_data['status'] == 'PASS' else 'FAIL'}`",
        f"**Target Directory:** `{report_data['input_dir']}`",
        f"**Reference Classes:** `{', '.join(report_data['expected_classes'])}`",
        "",
        "## Summary Statistics",
        "",
        "| Metric | Count / Value | Status |",
        "|---|---|---|",
        f"| Images Discovered | {report_data['images_found']} | {'OK' if report_data['images_found'] > 0 else 'EMPTY'} |",
        f"| Label Files Present | {report_data['labels_found']} / {report_data['images_found']} | {'OK' if len(report_data['missing_labels']) == 0 else 'MISSING LABELS'} |",
        f"| Empty (Null) Frames | {report_data['empty_frames_count']} / {report_data['images_found']} | {'INFO (Background)' if report_data['empty_frames_count'] > 0 else '0 EMPTY'} |",
        f"| Expected Frame Alignment | {report_data.get('expected_frames_count', 'N/A')} expected | {'OK' if len(report_data['missing_expected_frames']) == 0 and len(report_data['unexpected_extra_frames']) == 0 else 'MISMATCH'} |",
        f"| Total Bounding Boxes | {report_data['total_boxes']} | {'OK' if report_data['total_boxes'] > 0 else 'WARNING'} |",
        f"| Class ID Validity | {len(report_data['unknown_class_counts'])} unknown | {'OK' if len(report_data['unknown_class_counts']) == 0 else 'UNKNOWN CLASSES'} |",
        f"| Box Bounds [0, 1] Validity | {report_data['coordinate_errors_count']} invalid | {'OK' if report_data['coordinate_errors_count'] == 0 else 'OOB BOXES'} |",
        f"| Syntax Errors | {report_data['syntax_errors_count']} | {'OK' if report_data['syntax_errors_count'] == 0 else 'SYNTAX ERRORS'} |",
        "",
        "## Class Distribution",
        "",
        "| Class Name | ID | Instance Count |",
        "|---|---|---|",
    ]

    for idx, cname in enumerate(report_data["expected_classes"]):
        cnt = report_data["class_counts"].get(cname, 0)
        lines.append(f"| `{cname}` | {idx} | {cnt} |")

    if notes:
        lines.append("")
        lines.append("## Labelling & Protocol Notes")
        for n in notes:
            lines.append(f"- {n}")

    if report_data["unknown_class_counts"]:
        lines.append("")
        lines.append("### Unknown Class IDs")
        for u_id, u_cnt in report_data["unknown_class_counts"].items():
            lines.append(f"- Class ID `{u_id}`: {u_cnt} instances")

    if report_data["missing_labels"]:
        lines.append("")
        lines.append(f"### Missing Labels ({len(report_data['missing_labels'])})")
        for m in report_data["missing_labels"][:10]:
            lines.append(f"- `{m}`")
        if len(report_data["missing_labels"]) > 10:
            lines.append(f"- *...and {len(report_data['missing_labels']) - 10} more*")

    if report_data["missing_expected_frames"]:
        lines.append("")
        lines.append(f"### Missing Expected Frames ({len(report_data['missing_expected_frames'])})")
        for m in report_data["missing_expected_frames"][:10]:
            lines.append(f"- `{m}`")
        if len(report_data["missing_expected_frames"]) > 10:
            lines.append(f"- *...and {len(report_data['missing_expected_frames']) - 10} more*")

    if report_data["unexpected_extra_frames"]:
        lines.append("")
        lines.append(f"### Unexpected Extra Frames ({len(report_data['unexpected_extra_frames'])})")
        for m in report_data["unexpected_extra_frames"][:10]:
            lines.append(f"- `{m}`")
        if len(report_data["unexpected_extra_frames"]) > 10:
            lines.append(f"- *...and {len(report_data['unexpected_extra_frames']) - 10} more*")

    if report_data["coordinate_errors"]:
        lines.append("")
        lines.append(f"### Coordinate & Bound Errors ({report_data['coordinate_errors_count']})")
        for ce in report_data["coordinate_errors"][:10]:
            lines.append(f"- `{ce['file']}:L{ce['line']}`: {', '.join(ce['reasons'])}")

    lines.append("")
    lines.append("---")
    lines.append("*Validation executed by `scripts/import_labelled_set.py`. Strictly read-only against raw datasets.*")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate user-labelled Roboflow YOLO export folder")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing images and labels to validate")
    parser.add_argument("--classes-file", type=str, required=True, help="Path to reference classes.txt or data.yaml")
    parser.add_argument("--frame-list", type=str, default=None, help="Optional text file listing expected image paths")
    parser.add_argument(
        "--output-report",
        type=str,
        default="reports/import_labelling_validation_report.md",
        help="Destination path for Markdown validation report",
    )
    parser.add_argument(
        "--notes",
        type=str,
        nargs="*",
        default=None,
        help="Optional notes to record in the report",
    )
    args = parser.parse_args()

    input_dir = pathlib.Path(args.input_dir).resolve()
    classes_file = pathlib.Path(args.classes_file).resolve()
    frame_list = pathlib.Path(args.frame_list).resolve() if args.frame_list else None
    out_report = pathlib.Path(args.output_report).resolve()

    print("=" * 75)
    print("Nocturnum Labelling Import Validation")
    print("=" * 75)
    print(f"Input Directory:    {input_dir}")
    print(f"Classes Reference:  {classes_file}")
    print(f"Frame List:         {frame_list if frame_list else 'None specified'}")
    print(f"Output Report:      {out_report}")

    try:
        report_data = validate_yolo_export(input_dir, classes_file, frame_list)
    except Exception as e:
        print(f"\n[ERROR] Validation aborted: {e}")
        sys.exit(2)

    md_content = generate_markdown_report(report_data, notes=args.notes)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(md_content, encoding="utf-8")

    print("\n" + "=" * 75)
    print(f"Validation Result: {report_data['status']}")
    print(f"Images verified:    {report_data['images_found']}")
    print(f"Labels verified:    {report_data['labels_found']}")
    print(f"Boxes verified:     {report_data['total_boxes']}")
    print(f"Class breakdown:    {report_data['class_counts']}")
    print(f"Written report:     {out_report}")
    print("=" * 75)

    if report_data["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
