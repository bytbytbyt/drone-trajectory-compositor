"""
Patch cutout + trajectory reconstruction from postprocess outputs.

Expected input layout:
- <root>/postprocess/ordered_rois/*.png
- <root>/roi_records.json
- <root>/background_first_frame.png

Main outputs (written to <postprocess>/cutout):
- cutouts_rgba/*.png                  # per-patch transparent cutout
- masks/*.png                        # per-patch alpha mask
- cutout_on_background.png           # natural cutout composite
- highlight_cutout.png               # highlighted cutout composite
- highlight_cutout_with_trajectory.png
- trajectory_only.png
- cutout_summary.json
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


ROI_NAME_RE = re.compile(r"roi_(\d+)_f(\d+)_t([\d.]+)\.png$")


def parse_args():
    parser = argparse.ArgumentParser(
        prog="PostprocessCutout",
        description="Cut out drone foreground from ordered ROI patches and rebuild composite/trajectory.",
        epilog="-",
    )
    parser.add_argument(
        "--postprocess_dir",
        type=str,
        default="./output/postprocess",
        help="directory containing ordered_rois.",
    )
    parser.add_argument(
        "--records_json",
        type=str,
        default="",
        help="path to roi_records.json, default: parent_of_postprocess/roi_records.json",
    )
    parser.add_argument(
        "--background_image",
        type=str,
        default="",
        help="path to background image, default: parent_of_postprocess/background_first_frame.png",
    )
    parser.add_argument("--smooth_window", type=int, default=3, help="trajectory smoothing window.")
    parser.add_argument("--line_thickness", type=int, default=2, help="trajectory line thickness.")
    parser.add_argument("--point_radius", type=int, default=2, help="trajectory point radius.")
    parser.add_argument("--label_every", type=int, default=1, help="label every N points.")
    parser.add_argument(
        "--highlight_color",
        type=str,
        default="0,255,255",
        help="highlight color in B,G,R format.",
    )
    parser.add_argument(
        "--highlight_alpha",
        type=float,
        default=0.60,
        help="highlight overlay alpha multiplier on each cutout.",
    )
    parser.add_argument(
        "--min_component_ratio",
        type=float,
        default=0.0015,
        help="minimum kept component area ratio in patch.",
    )
    parser.add_argument(
        "--max_component_ratio",
        type=float,
        default=0.80,
        help="maximum kept component area ratio in patch.",
    )
    parser.add_argument(
        "--mask_blur_sigma",
        type=float,
        default=0.9,
        help="gaussian blur sigma applied to final alpha mask.",
    )
    parser.add_argument(
        "--enable_template_fallback",
        type=int,
        default=1,
        choices=[0, 1],
        help="when record mapping fails, locate ROI by template matching on background.",
    )
    parser.add_argument(
        "--template_score_threshold",
        type=float,
        default=0.35,
        help="minimum normalized correlation score for template fallback.",
    )
    parser.add_argument(
        "--template_search_margin",
        type=int,
        default=260,
        help="local search radius around previous bbox center for template fallback.",
    )
    parser.add_argument(
        "--interactive",
        type=int,
        default=0,
        choices=[0, 1],
        help="interactive mask editing per ROI patch.",
    )
    parser.add_argument(
        "--interactive_display_scale",
        type=float,
        default=4.0,
        help="display scale for interactive patch editor.",
    )
    parser.add_argument(
        "--interactive_brush_radius",
        type=int,
        default=4,
        help="initial brush radius in interactive editor.",
    )
    parser.add_argument(
        "--interactive_window",
        type=str,
        default="Patch Cutout Editor",
        help="window title for interactive editor.",
    )
    return parser.parse_args()


def parse_roi_name(path: Path):
    match = ROI_NAME_RE.match(path.name)
    if not match:
        return None
    return {
        "roi_index": int(match.group(1)),
        "frame_index": int(match.group(2)),
        "time_sec": float(match.group(3)),
    }


def parse_bgr(text):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError("--highlight_color must be B,G,R")
    vals = [int(round(float(p))) for p in parts]
    return tuple(int(np.clip(v, 0, 255)) for v in vals)


def load_records(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", [])
    by_frame = {}
    for rec in records:
        frame_idx = int(rec.get("frame_index", -1))
        if frame_idx < 0:
            continue
        by_frame.setdefault(frame_idx, []).append(rec)
    for frame_idx in by_frame:
        by_frame[frame_idx] = sorted(by_frame[frame_idx], key=lambda x: int(x.get("id", 0)))
    return data, by_frame


def choose_record(candidates, used_ids, roi_shape):
    if len(candidates) == 0:
        return None

    roi_h, roi_w = roi_shape[:2]
    best = None
    best_score = None
    for rec in candidates:
        rec_id = int(rec.get("id", -1))
        if rec_id in used_ids:
            continue
        bbox = rec.get("bbox_xyxy", [0, 0, 0, 0])
        if len(bbox) != 4:
            continue
        bw = max(1, int(bbox[2]) - int(bbox[0]))
        bh = max(1, int(bbox[3]) - int(bbox[1]))
        # Prefer record whose bbox size is closest to current ROI image.
        score = abs(bw - roi_w) + abs(bh - roi_h)
        if best_score is None or score < best_score:
            best_score = score
            best = rec

    if best is not None:
        used_ids.add(int(best.get("id", -1)))
    return best


def border_distance_map(image_bgr):
    h, w = image_bgr.shape[:2]
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=np.float32)

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bw = max(1, min(h, w) // 8)
    border = np.concatenate(
        [
            lab[:bw, :, :].reshape(-1, 3),
            lab[h - bw :, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3),
            lab[:, w - bw :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    mu = border.mean(axis=0)
    sigma = border.std(axis=0) + 1.0
    z = (lab - mu[None, None, :]) / sigma[None, None, :]
    return np.linalg.norm(z, axis=2).astype(np.float32)


def keep_best_component(mask, min_ratio, max_ratio):
    h, w = mask.shape[:2]
    area_total = float(max(1, h * w))
    num, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask

    img_cx = (w - 1) / 2.0
    img_cy = (h - 1) / 2.0
    img_diag = max(1.0, np.hypot(img_cx, img_cy))

    best_label = -1
    best_score = -1.0
    fallback_label = -1
    fallback_area = -1

    for lab_idx in range(1, num):
        area = int(stats[lab_idx, cv2.CC_STAT_AREA])
        ratio = area / area_total
        if area > fallback_area:
            fallback_area = area
            fallback_label = lab_idx

        if ratio < min_ratio or ratio > max_ratio:
            continue

        cx, cy = centers[lab_idx]
        dist = np.hypot(cx - img_cx, cy - img_cy) / img_diag
        area_term = min(1.0, ratio / 0.08)
        score = (1.0 - dist) * 0.75 + area_term * 0.25
        if score > best_score:
            best_score = score
            best_label = lab_idx

    if best_label < 0:
        best_label = fallback_label
    if best_label < 0:
        return mask

    out = np.zeros_like(mask)
    out[labels == best_label] = 255
    return out


def segment_foreground(image_bgr, min_ratio, max_ratio, blur_sigma):
    h, w = image_bgr.shape[:2]
    if h < 8 or w < 8:
        return np.ones((h, w), dtype=np.uint8) * 255

    dist = border_distance_map(image_bgr)
    p_high = np.percentile(dist, 86)
    p_mid = np.percentile(dist, 72)

    init_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    edge = max(1, min(h, w) // 10)
    init_mask[:edge, :] = cv2.GC_BGD
    init_mask[h - edge :, :] = cv2.GC_BGD
    init_mask[:, :edge] = cv2.GC_BGD
    init_mask[:, w - edge :] = cv2.GC_BGD

    probable_fg = dist >= p_mid
    sure_fg = dist >= p_high
    init_mask[probable_fg] = cv2.GC_PR_FGD
    init_mask[sure_fg] = cv2.GC_FGD

    # Center prior: user ROI is usually drawn around the drone.
    center_mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    axes = (max(2, w // 5), max(2, h // 5))
    cv2.ellipse(center_mask, center, axes, 0, 0, 360, 255, -1)
    init_mask[center_mask > 0] = np.maximum(init_mask[center_mask > 0], cv2.GC_PR_FGD)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            image_bgr,
            init_mask,
            None,
            bgd_model,
            fgd_model,
            3,
            cv2.GC_INIT_WITH_MASK,
        )
        mask = np.logical_or(init_mask == cv2.GC_FGD, init_mask == cv2.GC_PR_FGD).astype(np.uint8) * 255
    except cv2.error:
        mask = probable_fg.astype(np.uint8) * 255

    mask = keep_best_component(mask, float(min_ratio), float(max_ratio))
    k = max(1, min(h, w) // 14)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    ratio = float(np.count_nonzero(mask)) / float(max(1, h * w))
    if ratio < min_ratio or ratio > max_ratio:
        # Fallback to a less strict distance threshold.
        mask = (dist >= np.percentile(dist, 65)).astype(np.uint8) * 255
        mask = keep_best_component(mask, float(min_ratio), float(max_ratio))

    if blur_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma))
    return np.clip(mask, 0, 255).astype(np.uint8)


def resize_for_display(image, scale, interpolation=cv2.INTER_LINEAR):
    if abs(float(scale) - 1.0) < 1e-6:
        return image
    return cv2.resize(image, None, fx=float(scale), fy=float(scale), interpolation=interpolation)


def enhance_for_display(image_bgr):
    # Display-only enhancement for tiny, low-contrast drone patches.
    out = cv2.convertScaleAbs(image_bgr, alpha=1.18, beta=10)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def make_checkerboard(h, w, cell=8):
    yy, xx = np.indices((h, w))
    board = ((yy // cell + xx // cell) % 2).astype(np.uint8)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[board == 0] = (52, 52, 52)
    bg[board == 1] = (92, 92, 92)
    return bg


def build_editor_canvas(roi_img, mask, mode, brush_radius, display_scale, index_text):
    h, w = roi_img.shape[:2]
    mask_u8 = np.clip(mask, 0, 255).astype(np.uint8)
    alpha = (mask_u8.astype(np.float32) / 255.0)[:, :, None]

    src_preview = enhance_for_display(roi_img)
    overlay = src_preview.copy()
    color = np.zeros_like(roi_img)
    color[:, :, 1] = 255
    overlay = np.clip(overlay * (1.0 - alpha * 0.45) + color * (alpha * 0.45), 0, 255).astype(np.uint8)

    checker = make_checkerboard(h, w, cell=max(4, min(h, w) // 10))
    cutout = np.clip(src_preview * alpha + checker * (1.0 - alpha), 0, 255).astype(np.uint8)

    panel = np.concatenate([src_preview, overlay, cutout], axis=1)
    canvas = resize_for_display(panel, display_scale, interpolation=cv2.INTER_LINEAR)

    panel_h, panel_w = canvas.shape[:2]
    info_h = 120
    final_canvas = np.zeros((panel_h + info_h, panel_w, 3), dtype=np.uint8)
    final_canvas[:info_h, :] = (22, 22, 22)
    final_canvas[info_h:, :] = canvas

    # Column labels
    col_w = panel_w // 3
    cv2.putText(final_canvas, "Source", (12, info_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 210, 255), 2, cv2.LINE_AA)
    cv2.putText(final_canvas, "Mask Overlay", (col_w + 12, info_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 210, 255), 2, cv2.LINE_AA)
    cv2.putText(final_canvas, "Cutout Preview", (2 * col_w + 12, info_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 210, 255), 2, cv2.LINE_AA)

    fill_ratio = float(np.count_nonzero(mask_u8)) / float(max(1, h * w))
    line1 = f"{index_text} | mode: {mode.upper()} | brush: {brush_radius} | fill: {fill_ratio:.3f}"
    line2 = "L-drag: paint | F: keep | B: erase | [ / ]: brush | R: reset | C: clear | A: all"
    line3 = "Enter: confirm & next | S/N/Space: skip | Q/ESC: quit"
    cv2.putText(final_canvas, line1, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (80, 255, 80), 2, cv2.LINE_AA)
    cv2.putText(final_canvas, line2, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 80), 2, cv2.LINE_AA)
    cv2.putText(final_canvas, line3, (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 80), 2, cv2.LINE_AA)

    view_meta = {"info_h": info_h, "panel_h": panel_h, "panel_w": panel_w}
    return final_canvas, view_meta


def interactive_edit_mask(roi_img, init_mask, display_scale, init_brush_radius, window_name, index_text):
    h, w = roi_img.shape[:2]
    scale = max(1.0, float(display_scale))
    original_mask = np.clip(init_mask, 0, 255).astype(np.uint8)
    if original_mask.shape[:2] != (h, w):
        original_mask = cv2.resize(original_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    state = {
        "mask": original_mask.copy(),
        "drawing": False,
        "mode": "keep",
        "brush": max(1, int(init_brush_radius)),
        "cursor": (0, 0),
        "info_h": 0,
    }

    def paint(disp_x, disp_y):
        py_canvas = int(disp_y - state["info_h"])
        if py_canvas < 0:
            return
        px = int(disp_x / scale)
        py = int(py_canvas / scale)
        lx = px % w
        ly = py
        if lx < 0 or lx >= w or ly < 0 or ly >= h:
            return
        value = 255 if state["mode"] == "keep" else 0
        cv2.circle(state["mask"], (lx, ly), state["brush"], int(value), -1, cv2.LINE_AA)

    def on_mouse(event, x, y, flags, param):
        del flags, param
        state["cursor"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            paint(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            paint(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drawing"] = False
            paint(x, y)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        canvas, meta = build_editor_canvas(
            roi_img=roi_img,
            mask=state["mask"],
            mode=state["mode"],
            brush_radius=state["brush"],
            display_scale=scale,
            index_text=index_text,
        )
        state["info_h"] = int(meta["info_h"])
        cx, cy = state["cursor"]
        brush_px = max(1, int(round(state["brush"] * scale)))
        cursor_color = (0, 255, 255) if state["mode"] == "keep" else (0, 0, 255)
        if cy >= state["info_h"]:
            cv2.circle(canvas, (cx, cy), brush_px, cursor_color, 1, cv2.LINE_AA)
        cv2.imshow(window_name, canvas)

        key = cv2.waitKeyEx(20)
        if key < 0:
            continue
        key_low = key & 0xFF

        if key in (10, 13) or key_low in (10, 13):
            return "confirm", state["mask"].copy()
        if key == 27 or key_low == ord("q"):
            return "quit", state["mask"].copy()
        if key_low in (ord("s"), ord("n"), 32):
            return "skip", state["mask"].copy()
        if key_low == ord("f"):
            state["mode"] = "keep"
        elif key_low == ord("b"):
            state["mode"] = "erase"
        elif key_low in (ord("]"), ord("="), ord("+")):
            state["brush"] = min(200, state["brush"] + 1)
        elif key_low in (ord("["), ord("-"), ord("_")):
            state["brush"] = max(1, state["brush"] - 1)
        elif key_low == ord("r"):
            state["mask"] = original_mask.copy()
        elif key_low == ord("c"):
            state["mask"][:] = 0
        elif key_low == ord("a"):
            state["mask"][:] = 255


def make_rgba(image_bgr, alpha):
    return np.dstack([image_bgr, alpha.astype(np.uint8)])


def alpha_blend(base_bgr, rgba_patch, x1, y1, x2, y2):
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    patch = cv2.resize(rgba_patch, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = patch[:, :, :3].astype(np.float32)
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    dst = base_bgr[y1:y2, x1:x2].astype(np.float32)
    out = dst * (1.0 - alpha) + rgb * alpha
    base_bgr[y1:y2, x1:x2] = np.clip(out, 0, 255).astype(np.uint8)


def alpha_centroid(alpha):
    ys, xs = np.where(alpha > 10)
    if len(xs) == 0:
        h, w = alpha.shape[:2]
        return (w / 2.0, h / 2.0)
    return (float(xs.mean()), float(ys.mean()))


def moving_average(points, window):
    if len(points) == 0:
        return points
    w = max(1, int(window))
    if w == 1:
        return points
    half = w // 2
    arr = np.array(points, dtype=np.float32)
    out = []
    for i in range(len(points)):
        l = max(0, i - half)
        r = min(len(points), i + half + 1)
        mean_xy = arr[l:r].mean(axis=0)
        out.append((float(mean_xy[0]), float(mean_xy[1])))
    return out


def clip_bbox(bbox, width, height):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, 0, width))
    y2 = int(np.clip(y2, 0, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def template_match_bbox(background, roi_img, prev_bbox=None, margin=260):
    bg_h, bg_w = background.shape[:2]
    roi_h, roi_w = roi_img.shape[:2]
    if roi_h > bg_h or roi_w > bg_w:
        return None, -1.0

    x_off = 0
    y_off = 0
    search = background

    if prev_bbox is not None:
        px1, py1, px2, py2 = prev_bbox
        cx = (px1 + px2) // 2
        cy = (py1 + py2) // 2
        half_w = roi_w + max(20, int(margin))
        half_h = roi_h + max(20, int(margin))
        sx1 = int(np.clip(cx - half_w, 0, bg_w - 1))
        sy1 = int(np.clip(cy - half_h, 0, bg_h - 1))
        sx2 = int(np.clip(cx + half_w, 0, bg_w))
        sy2 = int(np.clip(cy + half_h, 0, bg_h))
        if sx2 - sx1 > roi_w and sy2 - sy1 > roi_h:
            search = background[sy1:sy2, sx1:sx2]
            x_off, y_off = sx1, sy1

    result = cv2.matchTemplate(search, roi_img, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    x1 = x_off + int(max_loc[0])
    y1 = y_off + int(max_loc[1])
    x2 = x1 + roi_w
    y2 = y1 + roi_h
    return [x1, y1, x2, y2], float(max_val)


def main():
    args = parse_args()
    post_dir = Path(args.postprocess_dir)
    ordered_dir = post_dir / "ordered_rois"
    if not ordered_dir.exists():
        raise FileNotFoundError(f"ordered_rois not found: {ordered_dir}")

    root_dir = post_dir.parent
    records_path = Path(args.records_json) if args.records_json else root_dir / "roi_records.json"
    background_path = Path(args.background_image) if args.background_image else root_dir / "background_first_frame.png"
    if not records_path.exists():
        raise FileNotFoundError(f"roi_records.json not found: {records_path}")
    if not background_path.exists():
        raise FileNotFoundError(f"background image not found: {background_path}")

    highlight_color = parse_bgr(args.highlight_color)
    highlight_alpha = float(np.clip(args.highlight_alpha, 0.0, 1.0))

    background = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
    if background is None:
        raise ValueError(f"failed to load background image: {background_path}")
    img_h, img_w = background.shape[:2]

    meta, records_by_frame = load_records(records_path)
    roi_files = sorted(ordered_dir.glob("*.png"))
    if len(roi_files) == 0:
        raise ValueError(f"no ROI images in: {ordered_dir}")

    cutout_dir = post_dir / "cutout"
    rgba_dir = cutout_dir / "cutouts_rgba"
    mask_dir = cutout_dir / "masks"
    cutout_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for folder in [rgba_dir, mask_dir]:
        for old in folder.glob("*.png"):
            old.unlink()

    cutout_comp = background.copy()
    highlight_comp = background.copy()
    traj_canvas = np.zeros_like(background)
    centers = []
    labels = []
    used_record_ids = set()
    processed_items = []
    unmatched_files = []
    skipped_by_user = []
    prev_bbox = None
    stop_early = False
    interactive_mode = int(args.interactive) == 1

    for idx, roi_path in enumerate(roi_files, start=1):
        name_meta = parse_roi_name(roi_path)
        if name_meta is None:
            continue
        frame_idx = int(name_meta["frame_index"])

        roi_img = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
        if roi_img is None:
            continue

        alpha_mask = segment_foreground(
            roi_img,
            min_ratio=float(args.min_component_ratio),
            max_ratio=float(args.max_component_ratio),
            blur_sigma=float(args.mask_blur_sigma),
        )

        if interactive_mode:
            action, edited_mask = interactive_edit_mask(
                roi_img=roi_img,
                init_mask=alpha_mask,
                display_scale=float(args.interactive_display_scale),
                init_brush_radius=int(args.interactive_brush_radius),
                window_name=str(args.interactive_window),
                index_text=f"{idx}/{len(roi_files)} {roi_path.name}",
            )
            if action == "skip":
                skipped_by_user.append(roi_path.name)
                continue
            if action == "quit":
                stop_early = True
                break
            alpha_mask = np.clip(edited_mask, 0, 255).astype(np.uint8)

        rgba = make_rgba(roi_img, alpha_mask)
        cv2.imwrite(str(rgba_dir / roi_path.name), rgba)
        cv2.imwrite(str(mask_dir / roi_path.name), alpha_mask)

        candidates = records_by_frame.get(frame_idx, [])
        rec = choose_record(candidates, used_record_ids, roi_img.shape)
        bbox = None
        match_source = "record"
        template_score = None

        if rec is not None:
            bbox = clip_bbox(rec.get("bbox_xyxy", [0, 0, 0, 0]), img_w, img_h)

        if bbox is None and int(args.enable_template_fallback) == 1:
            fallback_bbox, fallback_score = template_match_bbox(
                background,
                roi_img,
                prev_bbox=prev_bbox,
                margin=int(args.template_search_margin),
            )
            if fallback_bbox is not None and fallback_score >= float(args.template_score_threshold):
                bbox = clip_bbox(fallback_bbox, img_w, img_h)
                match_source = "template"
                template_score = float(fallback_score)

        if bbox is None:
            unmatched_files.append(roi_path.name)
            continue
        x1, y1, x2, y2 = bbox
        prev_bbox = bbox

        alpha_blend(cutout_comp, rgba, x1, y1, x2, y2)
        alpha_blend(highlight_comp, rgba, x1, y1, x2, y2)

        color_patch = np.zeros_like(roi_img)
        color_patch[:, :, 0] = highlight_color[0]
        color_patch[:, :, 1] = highlight_color[1]
        color_patch[:, :, 2] = highlight_color[2]
        color_alpha = np.clip(alpha_mask.astype(np.float32) * highlight_alpha, 0, 255).astype(np.uint8)
        color_rgba = make_rgba(color_patch, color_alpha)
        alpha_blend(highlight_comp, color_rgba, x1, y1, x2, y2)

        resized_alpha = cv2.resize(alpha_mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        cx_local, cy_local = alpha_centroid(resized_alpha)
        cx = float(x1) + cx_local
        cy = float(y1) + cy_local
        centers.append((cx, cy))
        if rec is not None:
            label_id = int(rec.get("id", -1))
        else:
            label_id = int(name_meta["roi_index"])
        labels.append((label_id, int(round(cx)), int(round(cy))))

        processed_items.append(
            {
                "roi_file": roi_path.name,
                "frame_index": frame_idx,
                "record_id": int(rec.get("id", -1)) if rec is not None else -1,
                "bbox_xyxy": [x1, y1, x2, y2],
                "match_source": match_source,
                "template_score": template_score,
            }
        )

    if interactive_mode:
        try:
            cv2.destroyWindow(str(args.interactive_window))
        except cv2.error:
            pass

    centers_smooth = moving_average(centers, args.smooth_window)
    highlight_with_traj = highlight_comp.copy()

    if len(centers_smooth) >= 2:
        n = len(centers_smooth)
        for i in range(1, n):
            t = i / max(1, n - 1)
            color = (int(255 * (1.0 - t)), int(90 + 130 * t), int(255 * t))
            p1 = (int(round(centers_smooth[i - 1][0])), int(round(centers_smooth[i - 1][1])))
            p2 = (int(round(centers_smooth[i][0])), int(round(centers_smooth[i][1])))
            cv2.line(highlight_with_traj, p1, p2, color, int(args.line_thickness), cv2.LINE_AA)
            cv2.line(traj_canvas, p1, p2, color, int(args.line_thickness), cv2.LINE_AA)

    label_every = max(1, int(args.label_every))
    for idx, (rec_id, _, _) in enumerate(labels):
        x = int(round(centers_smooth[idx][0]))
        y = int(round(centers_smooth[idx][1]))
        cv2.circle(highlight_with_traj, (x, y), int(args.point_radius), (0, 0, 255), -1)
        cv2.circle(traj_canvas, (x, y), int(args.point_radius), (0, 0, 255), -1)
        if idx % label_every == 0:
            cv2.putText(
                highlight_with_traj,
                str(rec_id),
                (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(str(cutout_dir / "cutout_on_background.png"), cutout_comp)
    cv2.imwrite(str(cutout_dir / "highlight_cutout.png"), highlight_comp)
    cv2.imwrite(str(cutout_dir / "highlight_cutout_with_trajectory.png"), highlight_with_traj)
    cv2.imwrite(str(cutout_dir / "trajectory_only.png"), traj_canvas)

    summary = {
        "postprocess_dir": str(post_dir),
        "records_json": str(records_path),
        "background_image": str(background_path),
        "highlight_color_bgr": list(highlight_color),
        "highlight_alpha": highlight_alpha,
        "roi_files_found": len(roi_files),
        "cutouts_generated": len(list(rgba_dir.glob("*.png"))),
        "items_used_for_composition": len(processed_items),
        "unmatched_roi_files": unmatched_files,
        "template_fallback_enabled": int(args.enable_template_fallback),
        "template_score_threshold": float(args.template_score_threshold),
        "interactive": int(args.interactive),
        "interactive_display_scale": float(args.interactive_display_scale),
        "interactive_brush_radius": int(args.interactive_brush_radius),
        "stop_early": stop_early,
        "skipped_by_user": skipped_by_user,
        "processed_items": processed_items,
        "source_meta": {
            "video_path": meta.get("video_path", ""),
            "fps": meta.get("fps", 0),
            "start_t": meta.get("start_t", 0),
            "end_t": meta.get("end_t", 0),
        },
    }
    with open(cutout_dir / "cutout_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(" -- Cutout done.")
    print(" -- Postprocess dir:", post_dir)
    print(" -- Cutout dir:", cutout_dir)
    print(" -- ROIs used:", len(processed_items), "/", len(roi_files))


if __name__ == "__main__":
    main()
