"""
Create a 3s GIF animation:
1) drones appear cumulatively (from first to all)
2) then aura trajectory sweeps from start to end on top of all drones

This script reuses visual logic from render_cutout_results.py so style stays consistent.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import render_cutout_results as rcr


def parse_args():
    parser = argparse.ArgumentParser(
        prog="MakeDroneAnimationGif",
        description="Build cumulative-drone + sweeping-aura GIF animation.",
    )
    parser.add_argument("--postprocess_dir", type=str, default="./output/postprocess")
    parser.add_argument(
        "--cutout_dir",
        type=str,
        default="",
        help="default: <postprocess_dir>/cutout",
    )
    parser.add_argument(
        "--output_gif",
        type=str,
        default="",
        help="default: <cutout_dir>/drone_accumulate_then_aura.gif",
    )
    parser.add_argument(
        "--background_image",
        type=str,
        default="",
        help="optional explicit background path; if set, this image is always used.",
    )
    parser.add_argument("--total_seconds", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--phase1_ratio",
        type=float,
        default=0.60,
        help="ratio for cumulative-drone phase in [0,1].",
    )
    parser.add_argument(
        "--gif_scale",
        type=float,
        default=1.00,
        help="resize factor for GIF output (1.0 keeps original resolution).",
    )

    parser.add_argument("--highlight_color", type=str, default="0,255,255", help="B,G,R")
    parser.add_argument("--highlight_alpha", type=float, default=0.0)
    parser.add_argument("--edge_color", type=str, default="0,255,255", help="B,G,R")
    parser.add_argument("--edge_alpha", type=float, default=0.95)
    parser.add_argument("--edge_thickness", type=int, default=1)
    parser.add_argument("--edge_glow_sigma", type=float, default=1.2)

    parser.add_argument("--dim_background", type=int, default=0, choices=[0, 1])
    parser.add_argument("--background_dim_factor", type=float, default=0.85)

    parser.add_argument("--trajectory_break_after_ids", type=str, default="18")
    parser.add_argument("--smooth_window", type=int, default=3)
    parser.add_argument(
        "--aura_step_items",
        type=float,
        default=2.0,
        help="approximate drone-position step per frame in aura sweep stage.",
    )

    parser.add_argument("--aura_color", type=str, default="180,255,255", help="B,G,R")
    parser.add_argument("--aura_alpha", type=float, default=0.18)
    parser.add_argument("--aura_width", type=int, default=42)
    parser.add_argument("--aura_blur_sigma", type=float, default=10.0)
    parser.add_argument("--aura_cover_extra", type=int, default=10)
    parser.add_argument("--aura_show_dots", type=int, default=0, choices=[0, 1])
    parser.add_argument("--aura_dot_spacing", type=float, default=20.0)
    parser.add_argument("--aura_dot_radius", type=int, default=3)
    parser.add_argument("--aura_dot_alpha", type=float, default=0.85)

    return parser.parse_args()


def prepare_item(rgba_path, bbox, highlight_color, highlight_alpha, edge_color, edge_alpha, edge_thickness, edge_glow_sigma):
    rgba = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return None

    x1, y1, x2, y2 = bbox
    w = int(x2 - x1)
    h = int(y2 - y1)
    if w <= 0 or h <= 0:
        return None

    rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = rgba[:, :, 3]
    if int(alpha.max()) <= 2:
        return None

    highlight_rgba = None
    if float(highlight_alpha) > 1e-6:
        color_patch = np.zeros((h, w, 3), dtype=np.uint8)
        color_patch[:, :, 0] = highlight_color[0]
        color_patch[:, :, 1] = highlight_color[1]
        color_patch[:, :, 2] = highlight_color[2]
        color_alpha = np.clip(alpha.astype(np.float32) * float(highlight_alpha), 0, 255).astype(np.uint8)
        highlight_rgba = np.dstack([color_patch, color_alpha])

    edge_mask = rcr.build_edge_mask(
        alpha_u8=alpha,
        edge_thickness=int(edge_thickness),
        glow_sigma=float(edge_glow_sigma),
    )
    edge_patch = np.zeros((h, w, 3), dtype=np.uint8)
    edge_patch[:, :, 0] = edge_color[0]
    edge_patch[:, :, 1] = edge_color[1]
    edge_patch[:, :, 2] = edge_color[2]
    edge_alpha_u8 = np.clip(edge_mask.astype(np.float32) * float(edge_alpha), 0, 255).astype(np.uint8)
    edge_rgba = np.dstack([edge_patch, edge_alpha_u8])

    cx_local, cy_local = rcr.alpha_centroid(alpha)
    return {
        "bbox": [x1, y1, x2, y2],
        "rgba": rgba,
        "highlight_rgba": highlight_rgba,
        "edge_rgba": edge_rgba,
        "center": (float(x1) + float(cx_local), float(y1) + float(cy_local)),
    }


def compose_cumulative(base_bgr, items, count):
    out = base_bgr.copy()
    for i in range(min(count, len(items))):
        item = items[i]
        x1, y1, x2, y2 = item["bbox"]
        rcr.alpha_blend_bgr(out, item["rgba"], x1, y1, x2, y2)
        if item["highlight_rgba"] is not None:
            rcr.alpha_blend_bgr(out, item["highlight_rgba"], x1, y1, x2, y2)
        rcr.alpha_blend_bgr(out, item["edge_rgba"], x1, y1, x2, y2)
    return out


def polyline_length(points):
    if len(points) <= 1:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        x1, y1 = points[i - 1]
        x2, y2 = points[i]
        total += float(np.hypot(float(x2) - float(x1), float(y2) - float(y1)))
    return total


def take_prefix_points(points, length_target):
    if len(points) == 0:
        return []
    if len(points) == 1:
        return [points[0]]
    if length_target <= 0.0:
        return [points[0]]

    out = [points[0]]
    remain = float(length_target)
    for i in range(1, len(points)):
        p0 = np.array(points[i - 1], dtype=np.float32)
        p1 = np.array(points[i], dtype=np.float32)
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-6:
            continue
        if remain >= seg_len:
            out.append((float(p1[0]), float(p1[1])))
            remain -= seg_len
            continue
        t = remain / seg_len
        p = p0 + (p1 - p0) * t
        out.append((float(p[0]), float(p[1])))
        return out
    return out


def build_partial_segments(segments, progress):
    p = float(np.clip(progress, 0.0, 1.0))
    if len(segments) == 0:
        return []
    if p <= 0:
        first = segments[0][0]
        return [([first[0]], [])] if len(first) > 0 else []
    if p >= 1:
        return [(list(centers), list(labels)) for centers, labels in segments]

    lengths = [polyline_length(centers) for centers, _ in segments]
    total = float(sum(lengths))
    if total <= 1e-6:
        first = segments[0][0]
        return [([first[0]], [])] if len(first) > 0 else []

    remain = total * p
    partial = []
    for (centers, labels), seg_len in zip(segments, lengths):
        if len(centers) == 0:
            continue
        if seg_len <= 1e-6:
            if remain > 0:
                partial.append(([centers[0]], [labels[0] if len(labels) > 0 else 0]))
            continue

        if remain >= seg_len:
            partial.append((list(centers), list(labels)))
            remain -= seg_len
            continue

        prefix = take_prefix_points(centers, remain)
        if len(prefix) > 0:
            partial.append((prefix, []))
        remain = 0.0
        break
    return partial


def maybe_resize(frame_bgr, scale):
    s = float(scale)
    if abs(s - 1.0) < 1e-6:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    nw = max(1, int(round(w * s)))
    nh = max(1, int(round(h * s)))
    return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)


def build_gif_duration_list_ms(total_seconds, frame_count):
    """
    GIF duration uses 10ms units in most encoders.
    Build per-frame durations (ms) so total duration is as close as possible to target.
    """
    n = max(1, int(frame_count))
    target_cs = max(1, int(round(float(total_seconds) * 100.0)))  # centiseconds
    base_cs = target_cs // n
    rem = target_cs - base_cs * n

    if base_cs < 1:
        base_cs = 1
        rem = 0

    durations_cs = [base_cs] * n
    if rem > 0:
        idxs = np.linspace(0, n - 1, rem, dtype=int)
        for idx in idxs:
            durations_cs[int(idx)] += 1
    elif rem < 0:
        idxs = np.linspace(0, n - 1, abs(rem), dtype=int)
        for idx in idxs:
            i = int(idx)
            durations_cs[i] = max(1, durations_cs[i] - 1)

    return [int(cs) * 10 for cs in durations_cs]


def build_progress_list_by_step(total_positions, step_items):
    n = int(total_positions)
    if n <= 1:
        return [1.0]

    step = max(0.1, float(step_items))
    max_idx = float(n - 1)
    idx = 0.0
    indices = [0.0]
    while idx < max_idx:
        idx = min(max_idx, idx + step)
        indices.append(idx)
    return [float(v / max_idx) for v in indices]


def main():
    args = parse_args()
    post_dir = Path(args.postprocess_dir)
    cutout_dir = Path(args.cutout_dir) if args.cutout_dir else post_dir / "cutout"
    summary_path = cutout_dir / "cutout_summary.json"
    cutout_rgba_dir = cutout_dir / "cutouts_rgba"

    if not summary_path.exists():
        raise FileNotFoundError(f"missing file: {summary_path}")
    if not cutout_rgba_dir.exists():
        raise FileNotFoundError(f"missing dir: {cutout_rgba_dir}")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    if (args.background_image or "").strip():
        background_path = Path(args.background_image)
    else:
        background_path = Path(summary.get("background_image", ""))
        if not background_path.exists():
            background_path = post_dir.parent / "background_first_frame.png"
    if not background_path.exists():
        raise FileNotFoundError(f"background image not found: {background_path}")

    output_gif = Path(args.output_gif) if args.output_gif else cutout_dir / "drone_accumulate_then_aura.gif"
    output_gif.parent.mkdir(parents=True, exist_ok=True)

    background = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
    if background is None:
        raise ValueError(f"failed to load image: {background_path}")
    h, w = background.shape[:2]

    highlight_color = rcr.parse_bgr(args.highlight_color)
    edge_color = rcr.parse_bgr(args.edge_color)
    aura_color = rcr.parse_bgr(args.aura_color)
    break_after_ids = rcr.parse_csv_int_set(args.trajectory_break_after_ids)

    processed_items = summary.get("processed_items", [])
    processed_items = sorted(
        processed_items,
        key=lambda item: (
            int(item.get("frame_index", 10**9)),
            int(item.get("record_id", 10**9)) if int(item.get("record_id", -1)) >= 0 else 10**9,
            str(item.get("roi_file", "")),
        ),
    )

    prepared_items = []
    labels = []
    for idx, item in enumerate(processed_items):
        roi_file = item.get("roi_file", "")
        bbox = rcr.clip_bbox(item.get("bbox_xyxy", [0, 0, 0, 0]), w, h)
        if bbox is None:
            continue
        rgba_path = cutout_rgba_dir / roi_file
        if not rgba_path.exists():
            continue

        prep = prepare_item(
            rgba_path=rgba_path,
            bbox=bbox,
            highlight_color=highlight_color,
            highlight_alpha=float(np.clip(args.highlight_alpha, 0.0, 1.0)),
            edge_color=edge_color,
            edge_alpha=float(np.clip(args.edge_alpha, 0.0, 1.0)),
            edge_thickness=int(args.edge_thickness),
            edge_glow_sigma=float(args.edge_glow_sigma),
        )
        if prep is None:
            continue
        prepared_items.append(prep)
        rec_id = int(item.get("record_id", -1))
        labels.append(rec_id if rec_id >= 0 else idx)

    if len(prepared_items) == 0:
        raise RuntimeError("no valid cutout items found")

    if int(args.dim_background) == 1:
        background = rcr.apply_background_dim(
            image_bgr=background,
            preserve_mask_u8=np.zeros((h, w), dtype=np.uint8),
            dim_factor=float(np.clip(args.background_dim_factor, 0.0, 1.0)),
        )

    centers_raw = [it["center"] for it in prepared_items]
    centers_smooth = rcr.moving_average(centers_raw, int(args.smooth_window))
    if len(centers_smooth) > 0:
        centers_smooth[0] = centers_raw[0]
        centers_smooth[-1] = centers_raw[-1]
    segments = rcr.split_track_by_break_ids(centers_smooth, labels, break_after_ids)

    total_frames = max(2, int(round(float(args.total_seconds) * max(1, int(args.fps)))))
    phase1_frames = int(round(total_frames * float(np.clip(args.phase1_ratio, 0.0, 1.0))))
    phase1_frames = max(1, min(total_frames - 1, phase1_frames))
    phase2_frames = total_frames - phase1_frames

    frames = []

    # Phase 1: cumulative drones (start from 0 drone on the first frame).
    n_items = len(prepared_items)
    for i in range(phase1_frames):
        if phase1_frames <= 1:
            p = 0.0
        else:
            p = i / float(phase1_frames - 1)  # [0, 1], includes start=0 and end=1
        count = int(np.floor(p * n_items + 1e-9))
        count = int(np.clip(count, 0, n_items))
        frame = compose_cumulative(background, prepared_items, count)
        frame = maybe_resize(frame, args.gif_scale)
        frames.append(frame)

    # Base frame with all drones for phase 2.
    all_drones_frame = compose_cumulative(background, prepared_items, n_items)

    # Phase 2: sweeping aura trail from first to last.
    # Use step-based progression so the head advances about N drone positions per frame.
    progress_list = build_progress_list_by_step(
        total_positions=len(centers_smooth),
        step_items=float(args.aura_step_items),
    )
    if phase2_frames > 0 and len(progress_list) > phase2_frames:
        sampler = np.linspace(0, len(progress_list) - 1, phase2_frames, dtype=int)
        progress_list = [progress_list[int(i)] for i in sampler]

    for p in progress_list:
        partial_segments = build_partial_segments(segments, p)
        aura_frame, _ = rcr.draw_aura_trail(
            base=all_drones_frame,
            segments=partial_segments,
            aura_color=aura_color,
            aura_alpha=float(np.clip(args.aura_alpha, 0.0, 1.0)),
            aura_width=int(args.aura_width),
            aura_blur_sigma=float(args.aura_blur_sigma),
            aura_cover_extra=int(args.aura_cover_extra),
            aura_show_dots=int(args.aura_show_dots),
            dot_spacing=float(args.aura_dot_spacing),
            dot_radius=int(args.aura_dot_radius),
            dot_alpha=float(np.clip(args.aura_dot_alpha, 0.0, 1.0)),
        )
        aura_frame = maybe_resize(aura_frame, args.gif_scale)
        frames.append(aura_frame)

    if len(frames) != total_frames:
        frames = frames[:total_frames]

    duration_ms_list = build_gif_duration_list_ms(args.total_seconds, len(frames))
    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    pil_frames[0].save(
        str(output_gif),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms_list,
        loop=0,
        optimize=False,
        disposal=2,
    )

    real_ms = int(sum(duration_ms_list))

    print(" -- GIF done")
    print(" -- output:", output_gif)
    print(" -- frames:", len(frames))
    print(" -- total_seconds:", float(args.total_seconds))
    print(" -- gif_duration_ms:", real_ms)
    print(" -- fps_effective:", len(frames) / max(1e-6, real_ms / 1000.0))
    print(" -- items:", len(prepared_items))
    print(" -- phase1_frames:", phase1_frames)
    print(" -- phase2_frames:", len(progress_list))
    print(" -- aura_step_items:", float(args.aura_step_items))
    print(" -- background_image:", background_path)
    print(" -- dim_background:", int(args.dim_background))


if __name__ == "__main__":
    main()
