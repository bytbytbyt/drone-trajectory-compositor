"""
Post-process manual ROI annotations.

Inputs (from interactive annotator):
- background_first_frame.png
- roi_records.json
- patches/*.png

Outputs:
- ordered ROI crops
- highlighted composite image
- highlighted composite + trajectory visualization
- trajectory-only visualization
- patch contact sheet
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        prog="ROIPostprocess",
        description="Build highlighted composite and trajectory visualization from ROI records.",
        epilog="-",
    )
    parser.add_argument("--input_dir", type=str, default="./interactive_output", help="annotator output directory.")
    parser.add_argument("--output_dir", type=str, default="", help="postprocess output directory.")
    parser.add_argument("--records_file", type=str, default="roi_records.json", help="records json filename.")
    parser.add_argument(
        "--background_file",
        type=str,
        default="background_first_frame.png",
        help="background image filename.",
    )

    parser.add_argument("--blend_alpha", type=float, default=0.82, help="patch blend ratio on composite.")
    parser.add_argument("--brightness_beta", type=float, default=18.0, help="brightness boost for patch overlay.")
    parser.add_argument("--box_thickness", type=int, default=1, help="box thickness.")
    parser.add_argument("--line_thickness", type=int, default=2, help="trajectory line thickness.")
    parser.add_argument("--point_radius", type=int, default=2, help="trajectory point radius.")
    parser.add_argument("--smooth_window", type=int, default=3, help="moving-average window for centers.")
    parser.add_argument("--sheet_cols", type=int, default=6, help="columns in ROI contact sheet.")
    parser.add_argument("--label_every", type=int, default=1, help="label trajectory every N points.")
    parser.add_argument("--copy_ordered_rois", type=int, default=1, choices=[0, 1], help="copy ordered ROI files.")
    parser.add_argument(
        "--exclude_patch_files",
        type=str,
        default="",
        help="comma-separated patch filenames to exclude, e.g. patch_000020_f000840.png",
    )
    parser.add_argument(
        "--exclude_frame_indices",
        type=str,
        default="",
        help="comma-separated frame indices to exclude, e.g. 840,880",
    )
    parser.add_argument(
        "--add_first_bbox",
        type=str,
        default="",
        help="optional bbox on first frame: x1,y1,x2,y2 . Used to补录第一帧.",
    )
    return parser.parse_args()


def moving_average_points(points, window):
    if len(points) == 0:
        return points
    w = max(1, int(window))
    if w == 1:
        return points
    half = w // 2
    out = []
    arr = np.array(points, dtype=np.float32)
    for i in range(len(points)):
        l = max(0, i - half)
        r = min(len(points), i + half + 1)
        mean_xy = arr[l:r].mean(axis=0)
        out.append((float(mean_xy[0]), float(mean_xy[1])))
    return out


def read_records(records_path):
    with open(records_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", [])
    records = sorted(records, key=lambda r: (r.get("frame_index", 0), r.get("id", 0)))
    return data, records


def parse_bbox_text(text):
    if text is None:
        return None
    t = text.strip()
    if t == "":
        return None
    parts = t.split(",")
    if len(parts) != 4:
        raise ValueError("--add_first_bbox must be x1,y1,x2,y2")
    vals = [int(round(float(p.strip()))) for p in parts]
    return vals[0], vals[1], vals[2], vals[3]


def parse_csv_set(text):
    t = (text or "").strip()
    if t == "":
        return set()
    return {item.strip() for item in t.split(",") if item.strip() != ""}


def parse_csv_int_set(text):
    raw = parse_csv_set(text)
    out = set()
    for item in raw:
        out.add(int(item))
    return out


def draw_gradient_line(image, points, line_thickness):
    if len(points) < 2:
        return
    n = len(points)
    for i in range(1, n):
        t = i / max(1, n - 1)
        # blue -> red gradient in BGR
        color = (int(255 * (1.0 - t)), int(80 + 120 * t), int(255 * t))
        p1 = (int(round(points[i - 1][0])), int(round(points[i - 1][1])))
        p2 = (int(round(points[i][0])), int(round(points[i][1])))
        cv2.line(image, p1, p2, color, line_thickness, cv2.LINE_AA)


def build_contact_sheet(crop_paths, output_path, cols):
    if len(crop_paths) == 0:
        return

    images = []
    labels = []
    max_h = 0
    max_w = 0
    for label, p in crop_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        images.append(img)
        labels.append(label)
        h, w = img.shape[:2]
        max_h = max(max_h, h)
        max_w = max(max_w, w)

    if len(images) == 0:
        return

    cols = max(1, int(cols))
    rows = int(np.ceil(len(images) / cols))
    cell_w = max_w + 12
    cell_h = max_h + 30
    sheet = np.ones((rows * cell_h + 6, cols * cell_w + 6, 3), dtype=np.uint8) * 245

    for idx, (img, label) in enumerate(zip(images, labels)):
        r = idx // cols
        c = idx % cols
        y0 = 6 + r * cell_h
        x0 = 6 + c * cell_w
        h, w = img.shape[:2]
        sheet[y0:y0 + h, x0:x0 + w] = img
        cv2.rectangle(sheet, (x0, y0), (x0 + w, y0 + h), (30, 120, 255), 1)
        cv2.putText(
            sheet,
            label,
            (x0, y0 + h + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output_path), sheet)


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "postprocess"
    output_dir.mkdir(parents=True, exist_ok=True)

    records_path = input_dir / args.records_file
    background_path = input_dir / args.background_file
    if not records_path.exists():
        raise FileNotFoundError(f"records not found: {records_path}")
    if not background_path.exists():
        raise FileNotFoundError(f"background image not found: {background_path}")

    meta, records = read_records(records_path)
    background = cv2.imread(str(background_path))
    if background is None:
        raise ValueError(f"failed to load background image: {background_path}")

    h, w = background.shape[:2]
    first_bbox = parse_bbox_text(args.add_first_bbox)
    if first_bbox is not None:
        x1, y1, x2, y2 = first_bbox
        x1 = int(np.clip(x1, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        x2 = int(np.clip(x2, 0, w))
        y2 = int(np.clip(y2, 0, h))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid --add_first_bbox after clipping.")

        start_frame = int(meta.get("start_frame", 0))
        fps = float(meta.get("fps", 30.0))
        min_id = min([int(r.get("id", 0)) for r in records], default=0)
        extra_record = {
            "id": min_id - 1,
            "frame_index": start_frame,
            "relative_index": 0,
            "time_sec": round(start_frame / max(0.0001, fps), 6),
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
            "patch_file": "",
            "manual_added": True,
        }
        records = [extra_record] + records

    alpha = float(np.clip(args.blend_alpha, 0.0, 1.0))
    beta = float(args.brightness_beta)
    exclude_patch_files = parse_csv_set(args.exclude_patch_files)
    exclude_frame_indices = parse_csv_int_set(args.exclude_frame_indices)

    highlight = background.copy()
    trajectory_only = np.zeros_like(background)

    centers = []
    labels = []
    ordered_crop_map = []

    ordered_dir = output_dir / "ordered_rois"
    if args.copy_ordered_rois == 1:
        ordered_dir.mkdir(parents=True, exist_ok=True)
        # Avoid stale files from previous runs when output_dir is reused.
        for old_file in ordered_dir.glob("*.png"):
            old_file.unlink()

    excluded_count = 0
    for i, rec in enumerate(records):
        frame_index = int(rec.get("frame_index", -1))
        patch_rel = rec.get("patch_file", "")
        patch_base = os.path.basename(patch_rel)
        if frame_index in exclude_frame_indices or patch_rel in exclude_patch_files or patch_base in exclude_patch_files:
            excluded_count += 1
            continue

        x1, y1, x2, y2 = rec.get("bbox_xyxy", [0, 0, 0, 0])
        x1 = int(np.clip(x1, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        x2 = int(np.clip(x2, 0, w))
        y2 = int(np.clip(y2, 0, h))
        if x2 <= x1 or y2 <= y1:
            continue

        patch_path = input_dir / patch_rel
        patch = cv2.imread(str(patch_path)) if patch_rel else None
        if patch is None:
            # Fallback: crop from current highlight if patch is missing.
            patch = highlight[y1:y2, x1:x2].copy()

        if patch.shape[0] != (y2 - y1) or patch.shape[1] != (x2 - x1):
            patch = cv2.resize(patch, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)

        roi_dst = highlight[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi_dst, 1.0 - alpha, patch, alpha, beta)
        highlight[y1:y2, x1:x2] = blended

        cv2.rectangle(highlight, (x1, y1), (x2, y2), (0, 255, 255), args.box_thickness)

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        centers.append((cx, cy))
        labels.append((rec.get("id", i), rec.get("time_sec", 0.0), int(round(cx)), int(round(cy))))

        if args.copy_ordered_rois == 1:
            ordered_name = f"roi_{i:04d}_f{int(rec.get('frame_index', 0)):06d}_t{float(rec.get('time_sec', 0.0)):.3f}.png"
            ordered_path = ordered_dir / ordered_name
            cv2.imwrite(str(ordered_path), patch)
            ordered_crop_map.append((f"{i:03d}", ordered_path))

    smooth_centers = moving_average_points(centers, args.smooth_window)

    highlight_with_track = highlight.copy()
    draw_gradient_line(highlight_with_track, smooth_centers, args.line_thickness)
    draw_gradient_line(trajectory_only, smooth_centers, args.line_thickness)

    label_every = max(1, int(args.label_every))
    for i, (roi_id, t_sec, x, y) in enumerate(labels):
        sx = int(round(smooth_centers[i][0]))
        sy = int(round(smooth_centers[i][1]))
        cv2.circle(highlight_with_track, (sx, sy), args.point_radius, (0, 0, 255), -1)
        cv2.circle(trajectory_only, (sx, sy), args.point_radius, (0, 0, 255), -1)
        if i % label_every == 0:
            text = f"{roi_id}"
            cv2.putText(highlight_with_track, text, (sx + 3, sy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    cv2.imwrite(str(output_dir / "highlight_composite.png"), highlight)
    cv2.imwrite(str(output_dir / "highlight_composite_with_trajectory.png"), highlight_with_track)
    cv2.imwrite(str(output_dir / "trajectory_only.png"), trajectory_only)

    if len(ordered_crop_map) > 0:
        build_contact_sheet(ordered_crop_map, output_dir / "roi_contact_sheet.png", args.sheet_cols)

    summary = {
        "source_input_dir": str(input_dir),
        "record_count": len(records),
        "excluded_count": excluded_count,
        "exclude_patch_files": sorted(list(exclude_patch_files)),
        "exclude_frame_indices": sorted(list(exclude_frame_indices)),
        "added_first_bbox": args.add_first_bbox,
        "output_files": [
            "highlight_composite.png",
            "highlight_composite_with_trajectory.png",
            "trajectory_only.png",
            "roi_contact_sheet.png",
        ],
    }
    with open(output_dir / "postprocess_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(" -- Postprocess done.")
    print(" -- Output dir:", output_dir)


if __name__ == "__main__":
    main()
