"""
Render final visualizations from interactive cutout outputs.

Expected inputs:
- <postprocess_dir>/cutout/cutout_summary.json
- <postprocess_dir>/cutout/cutouts_rgba/*.png
- background image (from summary or root/background_first_frame.png)

Outputs (default: <postprocess_dir>/cutout/rendered):
- cutout_only_black.png
- cutout_only_rgba.png
- cutout_on_background.png
- highlight_on_background.png
- edge_highlight_on_background.png
- edge_highlight_bright_blue_on_background.png (optional)
- aura_trail_on_background.png (optional)
- aura_trail_only.png (optional)
- highlight_with_trajectory.png (optional, when --show_trajectory=1)
- trajectory_only.png (optional, when --show_trajectory=1)
- render_summary.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        prog="RenderCutoutResults",
        description="Build cutout-only/highlight/trajectory visualizations from saved cutouts.",
        epilog="-",
    )
    parser.add_argument(
        "--postprocess_dir",
        type=str,
        default="./output/postprocess",
        help="postprocess directory containing cutout/ subfolder.",
    )
    parser.add_argument(
        "--cutout_dir",
        type=str,
        default="",
        help="optional explicit cutout dir. default: <postprocess_dir>/cutout",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="optional output dir. default: <cutout_dir>/rendered",
    )
    parser.add_argument(
        "--background_image",
        type=str,
        default="",
        help="optional background image path.",
    )
    parser.add_argument(
        "--highlight_color",
        type=str,
        default="0,255,255",
        help="highlight color in B,G,R format.",
    )
    parser.add_argument("--highlight_alpha", type=float, default=0.35, help="interior highlight alpha multiplier.")
    parser.add_argument(
        "--edge_color",
        type=str,
        default="0,255,255",
        help="edge highlight color in B,G,R format.",
    )
    parser.add_argument("--edge_alpha", type=float, default=0.95, help="edge highlight alpha multiplier.")
    parser.add_argument("--edge_thickness", type=int, default=1, help="edge thickness in pixels on local ROI.")
    parser.add_argument("--edge_glow_sigma", type=float, default=1.2, help="gaussian sigma for edge glow mask.")
    parser.add_argument(
        "--dim_background",
        type=int,
        default=0,
        choices=[0, 1],
        help="dim non-cutout background in highlight outputs.",
    )
    parser.add_argument(
        "--background_dim_factor",
        type=float,
        default=0.45,
        help="brightness factor for non-cutout background, in [0,1].",
    )
    parser.add_argument(
        "--export_bright_blue_edge_vis",
        type=int,
        default=1,
        choices=[0, 1],
        help="export additional bright-blue edge visualization.",
    )
    parser.add_argument(
        "--bright_blue_edge_color",
        type=str,
        default="255,190,20",
        help="bright-blue edge color in B,G,R format.",
    )
    parser.add_argument(
        "--bright_blue_edge_alpha",
        type=float,
        default=1.0,
        help="bright-blue edge alpha multiplier.",
    )
    parser.add_argument(
        "--show_trajectory",
        type=int,
        default=0,
        choices=[0, 1],
        help="render trajectory images (disabled by default).",
    )
    parser.add_argument(
        "--trajectory_break_after_ids",
        type=str,
        default="",
        help="comma-separated record ids. Break track after these ids, e.g. 18",
    )
    parser.add_argument(
        "--trajectory_base",
        type=str,
        default="edge",
        choices=["edge", "highlight"],
        help="base image for trajectory overlay.",
    )
    parser.add_argument(
        "--trajectory_style",
        type=str,
        default="comet",
        choices=["classic", "comet"],
        help="trajectory drawing style.",
    )
    parser.add_argument(
        "--trajectory_start_color",
        type=str,
        default="80,255,80",
        help="trajectory start color in B,G,R.",
    )
    parser.add_argument(
        "--trajectory_end_color",
        type=str,
        default="0,80,255",
        help="trajectory end color in B,G,R.",
    )
    parser.add_argument("--trajectory_alpha_min", type=float, default=0.25, help="minimum segment alpha.")
    parser.add_argument("--trajectory_alpha_max", type=float, default=0.95, help="maximum segment alpha.")
    parser.add_argument("--trajectory_min_thickness", type=int, default=1, help="minimum segment thickness.")
    parser.add_argument("--trajectory_max_thickness", type=int, default=5, help="maximum segment thickness.")
    parser.add_argument(
        "--mark_start_end",
        type=int,
        default=1,
        choices=[0, 1],
        help="draw start/end markers on trajectory.",
    )
    parser.add_argument(
        "--draw_direction_arrow",
        type=int,
        default=1,
        choices=[0, 1],
        help="draw a direction arrow near trajectory tail.",
    )
    parser.add_argument(
        "--draw_points",
        type=int,
        default=0,
        choices=[0, 1],
        help="draw per-frame points on trajectory.",
    )
    parser.add_argument(
        "--draw_labels",
        type=int,
        default=0,
        choices=[0, 1],
        help="draw id labels on trajectory (only when show_trajectory=1).",
    )
    parser.add_argument("--smooth_window", type=int, default=3, help="trajectory smoothing window.")
    parser.add_argument("--line_thickness", type=int, default=2, help="trajectory line thickness.")
    parser.add_argument("--point_radius", type=int, default=2, help="trajectory point radius.")
    parser.add_argument("--label_every", type=int, default=1, help="label every N points.")
    parser.add_argument(
        "--show_aura_trail",
        type=int,
        default=0,
        choices=[0, 1],
        help="render transparent outer aura trail along drone path.",
    )
    parser.add_argument(
        "--aura_base",
        type=str,
        default="edge",
        choices=["edge", "highlight", "bright_blue_edge"],
        help="base image for aura overlay.",
    )
    parser.add_argument(
        "--aura_color",
        type=str,
        default="255,220,120",
        help="aura color in B,G,R format.",
    )
    parser.add_argument("--aura_alpha", type=float, default=0.20, help="aura alpha multiplier.")
    parser.add_argument("--aura_width", type=int, default=34, help="aura band width in pixels.")
    parser.add_argument("--aura_blur_sigma", type=float, default=9.0, help="aura blur sigma.")
    parser.add_argument(
        "--aura_cover_extra",
        type=int,
        default=8,
        help="extra dilation radius to guarantee aura covers drone body.",
    )
    parser.add_argument(
        "--aura_show_dots",
        type=int,
        default=0,
        choices=[0, 1],
        help="whether to draw dotted points inside aura trail.",
    )
    parser.add_argument("--aura_dot_spacing", type=float, default=20.0, help="dot spacing along aura path.")
    parser.add_argument("--aura_dot_radius", type=int, default=3, help="dot radius on aura path.")
    parser.add_argument("--aura_dot_alpha", type=float, default=0.65, help="dot alpha multiplier.")
    return parser.parse_args()


def parse_bgr(text):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError("--highlight_color must be B,G,R")
    vals = [int(round(float(x))) for x in parts]
    return tuple(int(np.clip(v, 0, 255)) for v in vals)


def parse_csv_int_set(text):
    raw = (text or "").strip()
    if raw == "":
        return set()
    out = set()
    for part in raw.split(","):
        token = part.strip()
        if token == "":
            continue
        out.add(int(token))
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


def alpha_centroid(alpha):
    ys, xs = np.where(alpha > 10)
    if len(xs) == 0:
        h, w = alpha.shape[:2]
        return (w / 2.0, h / 2.0)
    return (float(xs.mean()), float(ys.mean()))


def alpha_blend_bgr(base_bgr, rgba_patch, x1, y1, x2, y2):
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    patch = cv2.resize(rgba_patch, (w, h), interpolation=cv2.INTER_LINEAR)
    src = patch[:, :, :3].astype(np.float32)
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    dst = base_bgr[y1:y2, x1:x2].astype(np.float32)
    out = dst * (1.0 - alpha) + src * alpha
    base_bgr[y1:y2, x1:x2] = np.clip(out, 0, 255).astype(np.uint8)


def alpha_blend_rgba(base_rgba, rgba_patch, x1, y1, x2, y2):
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    patch = cv2.resize(rgba_patch, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    src_rgb = patch[:, :, :3]
    src_a = patch[:, :, 3:4] / 255.0

    dst = base_rgba[y1:y2, x1:x2].astype(np.float32)
    dst_rgb = dst[:, :, :3]
    dst_a = dst[:, :, 3:4] / 255.0

    out_a = src_a + dst_a * (1.0 - src_a)
    out_rgb = src_rgb * src_a + dst_rgb * dst_a * (1.0 - src_a)

    nonzero = out_a > 1e-6
    out_rgb[nonzero[:, :, 0]] = out_rgb[nonzero[:, :, 0]] / out_a[nonzero[:, :, 0]]

    out = np.dstack([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)])
    base_rgba[y1:y2, x1:x2] = out.astype(np.uint8)


def draw_trajectory(base, centers, labels, line_thickness, point_radius, label_every, draw_labels):
    out = base.copy()
    traj = np.zeros_like(base)
    if len(centers) >= 2:
        n = len(centers)
        for i in range(1, n):
            t = i / max(1, n - 1)
            color = (int(255 * (1.0 - t)), int(90 + 130 * t), int(255 * t))
            p1 = (int(round(centers[i - 1][0])), int(round(centers[i - 1][1])))
            p2 = (int(round(centers[i][0])), int(round(centers[i][1])))
            cv2.line(out, p1, p2, color, int(line_thickness), cv2.LINE_AA)
            cv2.line(traj, p1, p2, color, int(line_thickness), cv2.LINE_AA)

    step = max(1, int(label_every))
    for idx, label in enumerate(labels):
        x = int(round(centers[idx][0]))
        y = int(round(centers[idx][1]))
        cv2.circle(out, (x, y), int(point_radius), (0, 0, 255), -1)
        cv2.circle(traj, (x, y), int(point_radius), (0, 0, 255), -1)
        if int(draw_labels) == 1 and idx % step == 0:
            cv2.putText(
                out,
                str(label),
                (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
    return out, traj


def lerp_color(c1, c2, t):
    t = float(np.clip(t, 0.0, 1.0))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def blend_layer(dst, layer, alpha):
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0:
        return
    cv2.addWeighted(layer, a, dst, 1.0, 0.0, dst)


def draw_trajectory_comet(
    base,
    centers,
    labels,
    line_thickness,
    point_radius,
    label_every,
    draw_labels,
    start_color,
    end_color,
    alpha_min,
    alpha_max,
    th_min,
    th_max,
    mark_start_end,
    draw_direction_arrow,
    draw_points,
):
    out = base.copy()
    traj = np.zeros_like(base)
    n = len(centers)
    if n >= 2:
        for i in range(1, n):
            t = i / max(1, n - 1)
            color = lerp_color(start_color, end_color, t)
            seg_alpha = float(alpha_min + (alpha_max - alpha_min) * t)
            seg_th = int(round(th_min + (th_max - th_min) * t))
            seg_th = max(1, seg_th)
            p1 = (int(round(centers[i - 1][0])), int(round(centers[i - 1][1])))
            p2 = (int(round(centers[i][0])), int(round(centers[i][1])))

            layer_o = np.zeros_like(base)
            layer_t = np.zeros_like(base)
            cv2.line(layer_o, p1, p2, color, seg_th, cv2.LINE_AA)
            cv2.line(layer_t, p1, p2, color, seg_th, cv2.LINE_AA)
            blend_layer(out, layer_o, seg_alpha)
            blend_layer(traj, layer_t, seg_alpha)

    if int(mark_start_end) == 1 and n > 0:
        p_start = (int(round(centers[0][0])), int(round(centers[0][1])))
        p_end = (int(round(centers[-1][0])), int(round(centers[-1][1])))
        cv2.circle(out, p_start, max(3, int(point_radius) + 1), start_color, 2, cv2.LINE_AA)
        cv2.circle(out, p_end, max(3, int(point_radius) + 2), end_color, -1, cv2.LINE_AA)
        cv2.circle(traj, p_start, max(3, int(point_radius) + 1), start_color, 2, cv2.LINE_AA)
        cv2.circle(traj, p_end, max(3, int(point_radius) + 2), end_color, -1, cv2.LINE_AA)

    if int(draw_direction_arrow) == 1 and n >= 2:
        p_last = (int(round(centers[-1][0])), int(round(centers[-1][1])))
        p_prev = (int(round(centers[-2][0])), int(round(centers[-2][1])))
        cv2.arrowedLine(
            out,
            p_prev,
            p_last,
            end_color,
            max(2, int(line_thickness)),
            cv2.LINE_AA,
            tipLength=0.35,
        )
        cv2.arrowedLine(
            traj,
            p_prev,
            p_last,
            end_color,
            max(2, int(line_thickness)),
            cv2.LINE_AA,
            tipLength=0.35,
        )

    if int(draw_points) == 1:
        step = max(1, int(label_every))
        for idx, label in enumerate(labels):
            x = int(round(centers[idx][0]))
            y = int(round(centers[idx][1]))
            cv2.circle(out, (x, y), int(point_radius), (0, 0, 255), -1)
            cv2.circle(traj, (x, y), int(point_radius), (0, 0, 255), -1)
            if int(draw_labels) == 1 and idx % step == 0:
                cv2.putText(
                    out,
                    str(label),
                    (x + 3, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
    return out, traj


def build_edge_mask(alpha_u8, edge_thickness, glow_sigma):
    binary = np.where(alpha_u8 > 10, 255, 0).astype(np.uint8)
    k = max(1, int(edge_thickness))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    edge = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)

    if float(glow_sigma) > 0:
        glow = cv2.GaussianBlur(edge, (0, 0), sigmaX=float(glow_sigma), sigmaY=float(glow_sigma))
        edge = np.maximum(edge, glow)
    return edge.astype(np.uint8)


def overlay_edge_on_image(base_bgr, bbox, edge_mask, color_bgr, alpha_mult):
    x1, y1, x2, y2 = bbox
    patch = np.zeros((edge_mask.shape[0], edge_mask.shape[1], 3), dtype=np.uint8)
    patch[:, :, 0] = color_bgr[0]
    patch[:, :, 1] = color_bgr[1]
    patch[:, :, 2] = color_bgr[2]
    alpha_mask = np.clip(edge_mask.astype(np.float32) * float(alpha_mult), 0, 255).astype(np.uint8)
    rgba = np.dstack([patch, alpha_mask])
    alpha_blend_bgr(base_bgr, rgba, x1, y1, x2, y2)


def apply_background_dim(image_bgr, preserve_mask_u8, dim_factor):
    factor = float(np.clip(dim_factor, 0.0, 1.0))
    if factor >= 0.999:
        return image_bgr
    mask = (np.clip(preserve_mask_u8, 0, 255).astype(np.float32) / 255.0)[:, :, None]
    src = image_bgr.astype(np.float32)
    dimmed = np.clip(src * factor, 0, 255)
    out = dimmed * (1.0 - mask) + src * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def split_track_by_break_ids(centers, labels, break_after_ids):
    n = min(len(centers), len(labels))
    if n == 0:
        return []
    centers = list(centers[:n])
    labels = list(labels[:n])
    if len(break_after_ids) == 0:
        return [(centers, labels)]

    segments = []
    start = 0
    for i in range(n - 1):
        if int(labels[i]) in break_after_ids:
            segments.append((centers[start:i + 1], labels[start:i + 1]))
            start = i + 1
    if start < n:
        segments.append((centers[start:n], labels[start:n]))
    return [(c, l) for c, l in segments if len(c) > 0]


def sample_polyline(points, spacing):
    if len(points) == 0:
        return []
    if len(points) == 1:
        return [points[0]]

    step = max(1e-3, float(spacing))
    pts = [np.array(p, dtype=np.float32) for p in points]
    samples = [tuple(float(x) for x in pts[0])]
    dist_acc = 0.0
    next_target = step

    for i in range(1, len(pts)):
        p0 = pts[i - 1]
        p1 = pts[i]
        seg_vec = p1 - p0
        seg_len = float(np.linalg.norm(seg_vec))
        if seg_len < 1e-6:
            continue
        while next_target <= dist_acc + seg_len:
            t = (next_target - dist_acc) / seg_len
            p = p0 + seg_vec * t
            samples.append((float(p[0]), float(p[1])))
            next_target += step
        dist_acc += seg_len

    last = tuple(float(x) for x in pts[-1])
    if len(samples) == 0 or np.hypot(samples[-1][0] - last[0], samples[-1][1] - last[1]) > 1e-3:
        samples.append(last)
    return samples


def overlay_mask_color(base_bgr, mask_u8, color_bgr, alpha_mult):
    alpha = np.clip(mask_u8.astype(np.float32) / 255.0 * float(alpha_mult), 0.0, 1.0)[:, :, None]
    if np.max(alpha) <= 1e-6:
        return base_bgr
    src = base_bgr.astype(np.float32)
    color = np.zeros_like(src)
    color[:, :, 0] = color_bgr[0]
    color[:, :, 1] = color_bgr[1]
    color[:, :, 2] = color_bgr[2]
    out = src * (1.0 - alpha) + color * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_aura_trail(
    base,
    segments,
    aura_color,
    aura_alpha,
    aura_width,
    aura_blur_sigma,
    aura_cover_extra,
    aura_show_dots,
    dot_spacing,
    dot_radius,
    dot_alpha,
):
    out = base.copy()
    trail_only = np.zeros_like(base)
    h, w = base.shape[:2]

    width = max(1, int(aura_width))
    blur_sigma = max(0.0, float(aura_blur_sigma))
    cover_extra = max(0, int(aura_cover_extra))
    show_dots = int(aura_show_dots) == 1
    dot_spacing = max(0.0, float(dot_spacing))
    dot_radius = max(1, int(dot_radius))
    dot_alpha = float(np.clip(dot_alpha, 0.0, 1.0))
    aura_alpha = float(np.clip(aura_alpha, 0.0, 1.0))

    for seg_centers, _ in segments:
        if len(seg_centers) == 0:
            continue

        band_mask = np.zeros((h, w), dtype=np.uint8)
        if len(seg_centers) == 1:
            p = (int(round(seg_centers[0][0])), int(round(seg_centers[0][1])))
            cv2.circle(band_mask, p, max(2, width // 2), 255, -1, cv2.LINE_AA)
        else:
            for i in range(1, len(seg_centers)):
                p1 = (int(round(seg_centers[i - 1][0])), int(round(seg_centers[i - 1][1])))
                p2 = (int(round(seg_centers[i][0])), int(round(seg_centers[i][1])))
                cv2.line(band_mask, p1, p2, 255, width, cv2.LINE_AA)

        if cover_extra > 0:
            k = 2 * cover_extra + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            band_mask = cv2.dilate(band_mask, kernel, iterations=1)

        if blur_sigma > 0:
            band_mask = cv2.GaussianBlur(band_mask, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

        out = overlay_mask_color(out, band_mask, aura_color, aura_alpha)
        trail_only = overlay_mask_color(trail_only, band_mask, aura_color, aura_alpha)

        if show_dots and dot_spacing > 0:
            dot_mask = np.zeros((h, w), dtype=np.uint8)
            samples = sample_polyline(seg_centers, dot_spacing)
            for p in samples:
                cv2.circle(dot_mask, (int(round(p[0])), int(round(p[1]))), dot_radius, 255, -1, cv2.LINE_AA)

            dot_blur = max(0.8, blur_sigma * 0.35)
            dot_mask = cv2.GaussianBlur(dot_mask, (0, 0), sigmaX=dot_blur, sigmaY=dot_blur)
            # Dot color slightly brighter than aura color.
            dot_color = (
                min(255, int(aura_color[0] * 0.65 + 90)),
                min(255, int(aura_color[1] * 0.65 + 90)),
                min(255, int(aura_color[2] * 0.65 + 90)),
            )
            out = overlay_mask_color(out, dot_mask, dot_color, dot_alpha)
            trail_only = overlay_mask_color(trail_only, dot_mask, dot_color, dot_alpha)

    return out, trail_only


def draw_trajectory_with_segments(base, segments, args, traj_start_color, traj_end_color):
    out = base.copy()
    traj = np.zeros_like(base)
    for seg_centers, seg_labels in segments:
        if len(seg_centers) == 0:
            continue
        if args.trajectory_style == "comet":
            seg_out, seg_traj = draw_trajectory_comet(
                base=out,
                centers=seg_centers,
                labels=seg_labels,
                line_thickness=args.line_thickness,
                point_radius=args.point_radius,
                label_every=args.label_every,
                draw_labels=int(args.draw_labels),
                start_color=traj_start_color,
                end_color=traj_end_color,
                alpha_min=float(args.trajectory_alpha_min),
                alpha_max=float(args.trajectory_alpha_max),
                th_min=int(args.trajectory_min_thickness),
                th_max=int(args.trajectory_max_thickness),
                mark_start_end=int(args.mark_start_end),
                draw_direction_arrow=int(args.draw_direction_arrow),
                draw_points=int(args.draw_points),
            )
        else:
            seg_out, seg_traj = draw_trajectory(
                base=out,
                centers=seg_centers,
                labels=seg_labels,
                line_thickness=args.line_thickness,
                point_radius=args.point_radius,
                label_every=args.label_every,
                draw_labels=int(args.draw_labels),
            )
        out = seg_out
        traj = cv2.add(traj, seg_traj)
    return out, traj


def main():
    args = parse_args()
    post_dir = Path(args.postprocess_dir)
    cutout_dir = Path(args.cutout_dir) if args.cutout_dir else post_dir / "cutout"
    summary_path = cutout_dir / "cutout_summary.json"
    cutout_rgba_dir = cutout_dir / "cutouts_rgba"

    if not summary_path.exists():
        raise FileNotFoundError(f"cutout summary not found: {summary_path}")
    if not cutout_rgba_dir.exists():
        raise FileNotFoundError(f"cutouts_rgba not found: {cutout_rgba_dir}")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    if args.background_image:
        background_path = Path(args.background_image)
    else:
        summary_bg = summary.get("background_image", "")
        if summary_bg:
            background_path = Path(summary_bg)
        else:
            background_path = post_dir.parent / "background_first_frame.png"
    if not background_path.exists():
        raise FileNotFoundError(f"background image not found: {background_path}")

    output_dir = Path(args.output_dir) if args.output_dir else cutout_dir / "rendered"
    output_dir.mkdir(parents=True, exist_ok=True)

    background = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
    if background is None:
        raise ValueError(f"failed to load background image: {background_path}")
    h, w = background.shape[:2]

    highlight_color = parse_bgr(args.highlight_color)
    edge_color = parse_bgr(args.edge_color)
    bright_blue_edge_color = parse_bgr(args.bright_blue_edge_color)
    aura_color = parse_bgr(args.aura_color)
    traj_start_color = parse_bgr(args.trajectory_start_color)
    traj_end_color = parse_bgr(args.trajectory_end_color)
    highlight_alpha = float(np.clip(args.highlight_alpha, 0.0, 1.0))
    edge_alpha = float(np.clip(args.edge_alpha, 0.0, 1.0))
    bright_blue_edge_alpha = float(np.clip(args.bright_blue_edge_alpha, 0.0, 1.0))
    export_bright_blue_edge_vis = int(args.export_bright_blue_edge_vis) == 1
    dim_background = int(args.dim_background) == 1
    background_dim_factor = float(np.clip(args.background_dim_factor, 0.0, 1.0))
    break_after_ids = parse_csv_int_set(args.trajectory_break_after_ids)

    cutout_only_black = np.zeros_like(background)
    cutout_only_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    cutout_on_bg = background.copy()
    highlight_on_bg = background.copy()
    edge_highlight_on_bg = background.copy()
    edge_highlight_bright_blue_on_bg = background.copy()
    preserve_mask = np.zeros((h, w), dtype=np.uint8)

    processed_items = summary.get("processed_items", [])
    processed_items = sorted(
        processed_items,
        key=lambda item: (
            int(item.get("frame_index", 10**9)),
            int(item.get("record_id", 10**9)) if int(item.get("record_id", -1)) >= 0 else 10**9,
            str(item.get("roi_file", "")),
        ),
    )
    used_items = []
    centers = []
    labels = []

    for idx, item in enumerate(processed_items):
        roi_file = item.get("roi_file", "")
        bbox = item.get("bbox_xyxy", [0, 0, 0, 0])
        bbox = clip_bbox(bbox, w, h)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox

        rgba_path = cutout_rgba_dir / roi_file
        if not rgba_path.exists():
            continue
        rgba = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            continue

        alpha_blend_bgr(cutout_only_black, rgba, x1, y1, x2, y2)
        alpha_blend_rgba(cutout_only_rgba, rgba, x1, y1, x2, y2)
        alpha_blend_bgr(cutout_on_bg, rgba, x1, y1, x2, y2)
        alpha_blend_bgr(highlight_on_bg, rgba, x1, y1, x2, y2)
        alpha_blend_bgr(edge_highlight_on_bg, rgba, x1, y1, x2, y2)
        if export_bright_blue_edge_vis:
            alpha_blend_bgr(edge_highlight_bright_blue_on_bg, rgba, x1, y1, x2, y2)

        local_alpha = cv2.resize(rgba[:, :, 3], (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        preserve_mask[y1:y2, x1:x2] = np.maximum(preserve_mask[y1:y2, x1:x2], local_alpha)

        # Interior highlight (light tint)
        color_patch = np.zeros((local_alpha.shape[0], local_alpha.shape[1], 3), dtype=np.uint8)
        color_patch[:, :, 0] = highlight_color[0]
        color_patch[:, :, 1] = highlight_color[1]
        color_patch[:, :, 2] = highlight_color[2]
        color_alpha = np.clip(local_alpha.astype(np.float32) * highlight_alpha, 0, 255).astype(np.uint8)
        color_rgba = np.dstack([color_patch, color_alpha])
        alpha_blend_bgr(highlight_on_bg, color_rgba, x1, y1, x2, y2)

        # Edge highlight (strong tint)
        edge_mask = build_edge_mask(
            alpha_u8=local_alpha,
            edge_thickness=int(args.edge_thickness),
            glow_sigma=float(args.edge_glow_sigma),
        )
        overlay_edge_on_image(highlight_on_bg, [x1, y1, x2, y2], edge_mask, edge_color, edge_alpha)
        overlay_edge_on_image(edge_highlight_on_bg, [x1, y1, x2, y2], edge_mask, edge_color, edge_alpha)
        preserve_mask[y1:y2, x1:x2] = np.maximum(preserve_mask[y1:y2, x1:x2], edge_mask)
        if export_bright_blue_edge_vis:
            overlay_edge_on_image(
                edge_highlight_bright_blue_on_bg,
                [x1, y1, x2, y2],
                edge_mask,
                bright_blue_edge_color,
                bright_blue_edge_alpha,
            )

        cx_local, cy_local = alpha_centroid(local_alpha)
        centers.append((float(x1) + cx_local, float(y1) + cy_local))
        rec_id = int(item.get("record_id", -1))
        labels.append(rec_id if rec_id >= 0 else idx)
        used_items.append(item)

    centers_raw = list(centers)
    centers = moving_average(centers, args.smooth_window)
    if len(centers) > 0:
        # Keep physical start/end anchored to the first/last drone positions.
        centers[0] = centers_raw[0]
        centers[-1] = centers_raw[-1]
    segments = split_track_by_break_ids(centers, labels, break_after_ids)

    if dim_background:
        highlight_on_bg = apply_background_dim(highlight_on_bg, preserve_mask, background_dim_factor)
        edge_highlight_on_bg = apply_background_dim(edge_highlight_on_bg, preserve_mask, background_dim_factor)
        if export_bright_blue_edge_vis:
            edge_highlight_bright_blue_on_bg = apply_background_dim(
                edge_highlight_bright_blue_on_bg,
                preserve_mask,
                background_dim_factor,
            )

    cv2.imwrite(str(output_dir / "cutout_only_black.png"), cutout_only_black)
    cv2.imwrite(str(output_dir / "cutout_only_rgba.png"), cutout_only_rgba)
    cv2.imwrite(str(output_dir / "cutout_on_background.png"), cutout_on_bg)
    cv2.imwrite(str(output_dir / "highlight_on_background.png"), highlight_on_bg)
    cv2.imwrite(str(output_dir / "edge_highlight_on_background.png"), edge_highlight_on_bg)
    if export_bright_blue_edge_vis:
        cv2.imwrite(
            str(output_dir / "edge_highlight_bright_blue_on_background.png"),
            edge_highlight_bright_blue_on_bg,
        )

    output_files = [
        "cutout_only_black.png",
        "cutout_only_rgba.png",
        "cutout_on_background.png",
        "highlight_on_background.png",
        "edge_highlight_on_background.png",
    ]
    if export_bright_blue_edge_vis:
        output_files.append("edge_highlight_bright_blue_on_background.png")

    if int(args.show_aura_trail) == 1:
        if args.aura_base == "highlight":
            aura_base = highlight_on_bg
        elif args.aura_base == "bright_blue_edge":
            aura_base = edge_highlight_bright_blue_on_bg if export_bright_blue_edge_vis else edge_highlight_on_bg
        else:
            aura_base = edge_highlight_on_bg

        aura_on_bg, aura_only = draw_aura_trail(
            base=aura_base,
            segments=segments,
            aura_color=aura_color,
            aura_alpha=float(args.aura_alpha),
            aura_width=int(args.aura_width),
            aura_blur_sigma=float(args.aura_blur_sigma),
            aura_cover_extra=int(args.aura_cover_extra),
            aura_show_dots=int(args.aura_show_dots),
            dot_spacing=float(args.aura_dot_spacing),
            dot_radius=int(args.aura_dot_radius),
            dot_alpha=float(args.aura_dot_alpha),
        )
        cv2.imwrite(str(output_dir / "aura_trail_on_background.png"), aura_on_bg)
        cv2.imwrite(str(output_dir / "aura_trail_only.png"), aura_only)
        output_files.extend(["aura_trail_on_background.png", "aura_trail_only.png"])
    else:
        for stale_name in ["aura_trail_on_background.png", "aura_trail_only.png"]:
            stale_path = output_dir / stale_name
            if stale_path.exists():
                stale_path.unlink()

    if int(args.show_trajectory) == 1:
        base_for_traj = edge_highlight_on_bg if args.trajectory_base == "edge" else highlight_on_bg
        highlight_with_traj, trajectory_only = draw_trajectory_with_segments(
            base=base_for_traj,
            segments=segments,
            args=args,
            traj_start_color=traj_start_color,
            traj_end_color=traj_end_color,
        )
        cv2.imwrite(str(output_dir / "highlight_with_trajectory.png"), highlight_with_traj)
        cv2.imwrite(str(output_dir / "trajectory_only.png"), trajectory_only)
        output_files.extend(["highlight_with_trajectory.png", "trajectory_only.png"])
    else:
        # Remove stale trajectory outputs from previous runs.
        for stale_name in ["highlight_with_trajectory.png", "trajectory_only.png"]:
            stale_path = output_dir / stale_name
            if stale_path.exists():
                stale_path.unlink()

    render_summary = {
        "postprocess_dir": str(post_dir),
        "cutout_dir": str(cutout_dir),
        "output_dir": str(output_dir),
        "background_image": str(background_path),
        "source_processed_items": len(processed_items),
        "used_items": len(used_items),
        "highlight_color_bgr": list(highlight_color),
        "edge_color_bgr": list(edge_color),
        "export_bright_blue_edge_vis": int(args.export_bright_blue_edge_vis),
        "bright_blue_edge_color_bgr": list(bright_blue_edge_color),
        "trajectory_style": args.trajectory_style,
        "trajectory_start_color_bgr": list(traj_start_color),
        "trajectory_end_color_bgr": list(traj_end_color),
        "trajectory_break_after_ids": sorted(list(break_after_ids)),
        "highlight_alpha": highlight_alpha,
        "edge_alpha": edge_alpha,
        "bright_blue_edge_alpha": bright_blue_edge_alpha,
        "dim_background": int(args.dim_background),
        "background_dim_factor": background_dim_factor,
        "show_trajectory": int(args.show_trajectory),
        "show_aura_trail": int(args.show_aura_trail),
        "aura_base": args.aura_base,
        "aura_color_bgr": list(aura_color),
        "aura_alpha": float(args.aura_alpha),
        "aura_width": int(args.aura_width),
        "aura_blur_sigma": float(args.aura_blur_sigma),
        "aura_cover_extra": int(args.aura_cover_extra),
        "aura_show_dots": int(args.aura_show_dots),
        "aura_dot_spacing": float(args.aura_dot_spacing),
        "aura_dot_radius": int(args.aura_dot_radius),
        "aura_dot_alpha": float(args.aura_dot_alpha),
        "trajectory_base": args.trajectory_base,
        "draw_labels": int(args.draw_labels),
        "outputs": output_files,
    }
    with open(output_dir / "render_summary.json", "w", encoding="utf-8") as f:
        json.dump(render_summary, f, ensure_ascii=False, indent=2)

    print(" -- Render done.")
    print(" -- Output:", output_dir)
    print(" -- Used items:", len(used_items), "/", len(processed_items))


if __name__ == "__main__":
    main()
