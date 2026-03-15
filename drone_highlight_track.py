"""
Interactive ROI compositor for drone trajectory work.
Workflow:
1) first frame is background
2) video plays
3) pause every N frames
4) draw one or multiple rectangles with mouse
5) press ENTER to continue
6) selected patches are copied to composite/layer outputs
"""

import argparse
import json
import os
import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        prog="InteractiveROICompositor",
        description="Manually annotate drone ROI patches and build a composite image.",
        epilog="-",
    )
    parser.add_argument("--video_path", type=str, required=True, help="input video path.")
    parser.add_argument("--output_dir", type=str, default="./interactive_output", help="output folder.")
    parser.add_argument("--start_t", type=float, default=0.0, help="start time (seconds).")
    parser.add_argument("--end_t", type=float, default=999999.0, help="end time (seconds).")
    parser.add_argument("--skip_frame", type=int, default=1, help="process every Nth frame.")
    parser.add_argument("--pause_every", type=int, default=30, help="pause every N processed frames.")
    parser.add_argument(
        "--annotate_first_frame",
        type=int,
        default=1,
        choices=[0, 1],
        help="whether to annotate first frame before playback.",
    )
    parser.add_argument("--playback_speed", type=float, default=1.0, help="video playback speed multiplier.")
    parser.add_argument("--display_scale", type=float, default=1.0, help="display scale for UI.")
    parser.add_argument("--window_name", type=str, default="ROI Annotator", help="OpenCV window title.")
    return parser.parse_args()


def clamp_box(x1, y1, x2, y2, width, height):
    ax1 = int(np.clip(min(x1, x2), 0, width - 1))
    ay1 = int(np.clip(min(y1, y2), 0, height - 1))
    ax2 = int(np.clip(max(x1, x2), 0, width))
    ay2 = int(np.clip(max(y1, y2), 0, height))
    if ax2 <= ax1 or ay2 <= ay1:
        return None
    return ax1, ay1, ax2, ay2


def resize_for_display(image, scale):
    if abs(scale - 1.0) < 1e-6:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)


class BoxAnnotator:
    def __init__(self, window_name, display_scale):
        self.window_name = window_name
        self.display_scale = max(0.1, float(display_scale))
        self.frame = None
        self.frame_h = 0
        self.frame_w = 0
        self.boxes = []
        self.dragging = False
        self.drag_start = (0, 0)  # display coordinate
        self.drag_now = (0, 0)    # display coordinate

    def set_frame(self, frame):
        self.frame = frame
        self.frame_h, self.frame_w = frame.shape[:2]
        self.boxes = []
        self.dragging = False

    def _to_frame_xy(self, disp_xy):
        x = int(round(disp_xy[0] / self.display_scale))
        y = int(round(disp_xy[1] / self.display_scale))
        return x, y

    def _to_disp_xy(self, frame_xy):
        x = int(round(frame_xy[0] * self.display_scale))
        y = int(round(frame_xy[1] * self.display_scale))
        return x, y

    def on_mouse(self, event, x, y, flags, param):
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.drag_start = (x, y)
            self.drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            self.drag_now = (x, y)
            fx1, fy1 = self._to_frame_xy(self.drag_start)
            fx2, fy2 = self._to_frame_xy(self.drag_now)
            clipped = clamp_box(fx1, fy1, fx2, fy2, self.frame_w, self.frame_h)
            if clipped is None:
                return
            x1, y1, x2, y2 = clipped
            if (x2 - x1) < 2 or (y2 - y1) < 2:
                return
            # Keep exactly one ROI per frame. Redrawing replaces previous selection.
            self.boxes = [(x1, y1, x2, y2)]

    def render(self, header_text):
        canvas = resize_for_display(self.frame.copy(), self.display_scale)

        for idx, (x1, y1, x2, y2) in enumerate(self.boxes, start=1):
            dx1, dy1 = self._to_disp_xy((x1, y1))
            dx2, dy2 = self._to_disp_xy((x2, y2))
            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), (0, 255, 255), 2)
            cv2.putText(
                canvas,
                f"{idx}",
                (dx1, max(0, dy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if self.dragging:
            cv2.rectangle(canvas, self.drag_start, self.drag_now, (0, 255, 0), 1)

        lines = [
            header_text,
            "Drag mouse: set ROI (replaces previous)",
            "Enter: continue (save only if a box exists) | U: undo | C: clear",
            "S/N/Space: skip this frame | Q/ESC: quit",
            f"Current box count: {len(self.boxes)} / 1",
        ]
        y = 24
        for line in lines:
            cv2.putText(
                canvas,
                line,
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (50, 255, 50),
                2,
                cv2.LINE_AA,
            )
            y += 24
        return canvas

    def annotate(self, frame, header_text):
        self.set_frame(frame)
        while True:
            cv2.imshow(self.window_name, self.render(header_text))
            key = cv2.waitKeyEx(20)
            if key < 0:
                continue
            key_low = key & 0xFF
            if key in (10, 13) or key_low in (10, 13):
                return "confirm", list(self.boxes)
            if key_low == ord("u"):
                if len(self.boxes) > 0:
                    self.boxes.pop()
            elif key_low == ord("c"):
                self.boxes = []
            elif key_low in (ord("s"), ord("n"), 32):
                return "skip", []
            elif key_low == ord("q") or key == 27:
                return "quit", []


def show_frame(window_name, frame, display_scale, text, wait_ms):
    canvas = resize_for_display(frame.copy(), display_scale)
    cv2.putText(canvas, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 255, 50), 2, cv2.LINE_AA)
    cv2.imshow(window_name, canvas)
    key = cv2.waitKeyEx(wait_ms)
    return key


def apply_boxes(frame, boxes, composite, roi_layer, roi_mask):
    for x1, y1, x2, y2 in boxes:
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        composite[y1:y2, x1:x2] = patch
        roi_layer[y1:y2, x1:x2] = patch
        roi_mask[y1:y2, x1:x2] = 255


def append_box_records(frame, boxes, abs_idx, rel_idx, fps, patch_dir, records, record_id):
    for box in boxes:
        x1, y1, x2, y2 = box
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        patch_name = f"patch_{record_id:06d}_f{abs_idx:06d}.png"
        patch_path = os.path.join(patch_dir, patch_name)
        cv2.imwrite(patch_path, patch)
        records.append(
            {
                "id": record_id,
                "frame_index": abs_idx,
                "relative_index": rel_idx,
                "time_sec": round(abs_idx / fps, 6),
                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "bbox_xywh": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                "patch_file": os.path.join("patches", patch_name),
            }
        )
        record_id += 1
    return record_id


def save_outputs(output_dir, background, composite, roi_layer, roi_mask, records, meta):
    os.makedirs(output_dir, exist_ok=True)
    patch_dir = os.path.join(output_dir, "patches")
    os.makedirs(patch_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, "background_first_frame.png"), background)
    cv2.imwrite(os.path.join(output_dir, "composite_result.png"), composite)
    cv2.imwrite(os.path.join(output_dir, "roi_layer.png"), roi_layer)
    cv2.imwrite(os.path.join(output_dir, "roi_mask.png"), roi_mask)

    overlay = background.copy()
    color_mask = np.zeros_like(background)
    color_mask[:, :, 2] = roi_mask
    overlay = cv2.addWeighted(overlay, 1.0, color_mask, 0.35, 0)
    cv2.imwrite(os.path.join(output_dir, "roi_overlay_preview.png"), overlay)

    meta["total_roi_count"] = len(records)
    meta["records"] = records
    with open(os.path.join(output_dir, "roi_records.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    pause_every = max(1, int(args.pause_every))
    skip_frame = max(1, int(args.skip_frame))
    display_scale = max(0.1, float(args.display_scale))

    print(" -- Load Param: video_path", args.video_path)
    print(" -- Load Param: output_dir", args.output_dir)
    print(" -- Load Param: start_t", args.start_t)
    print(" -- Load Param: end_t", args.end_t)
    print(" -- Load Param: skip_frame", skip_frame)
    print(" -- Load Param: pause_every", pause_every)
    print(" -- Load Param: annotate_first_frame", args.annotate_first_frame)
    print(" -- Load Param: playback_speed", args.playback_speed)
    print(" -- Load Param: display_scale", display_scale)

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        print("Error: cannot open video:", args.video_path)
        raise SystemExit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(0, int(args.start_t * fps))
    if total_frames > 0:
        end_frame = min(total_frames - 1, int(args.end_t * fps))
    else:
        end_frame = int(args.end_t * fps)
    if end_frame < start_frame:
        print("Error: end_t is earlier than start_t.")
        cap.release()
        raise SystemExit(1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok, first_frame = cap.read()
    if not ok:
        print("Error: cannot read first frame at start_t.")
        cap.release()
        raise SystemExit(1)

    background = first_frame.copy()
    composite = background.copy()
    roi_layer = np.zeros_like(background)
    roi_mask = np.zeros(background.shape[:2], dtype=np.uint8)
    patch_dir = os.path.join(args.output_dir, "patches")
    os.makedirs(patch_dir, exist_ok=True)
    record_id = 0
    records = []

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    annotator = BoxAnnotator(args.window_name, display_scale)
    cv2.setMouseCallback(args.window_name, annotator.on_mouse)

    if args.annotate_first_frame == 1:
        header = f"Annotate FIRST frame {start_frame} (t={start_frame / fps:.3f}s)"
        action, boxes = annotator.annotate(first_frame, header)
        if action == "quit":
            cap.release()
            cv2.destroyAllWindows()
            print("Quit before playback.")
            raise SystemExit(0)
        if action == "confirm" and len(boxes) > 0:
            apply_boxes(first_frame, boxes, composite, roi_layer, roi_mask)
            record_id = append_box_records(
                first_frame,
                boxes,
                start_frame,
                0,
                fps,
                patch_dir,
                records,
                record_id,
            )
    else:
        start_tip = (
            "First frame is background. Press ENTER to start; "
            "Q/ESC to quit."
        )
        while True:
            key = show_frame(args.window_name, first_frame, display_scale, start_tip, 30)
            if key < 0:
                continue
            key_low = key & 0xFF
            if key in (10, 13) or key_low in (10, 13):
                break
            if key_low == ord("q") or key == 27:
                cap.release()
                cv2.destroyAllWindows()
                print("Quit before playback.")
                raise SystemExit(0)

    wait_ms = int(max(1, 1000.0 / (fps * max(0.01, args.playback_speed))))
    abs_idx = start_frame
    rel_idx = 0  # processed frame count after skip_frame filtering
    raw_rel_idx = 0

    stop_all = False
    while abs_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        abs_idx += 1
        raw_rel_idx += 1
        if raw_rel_idx % skip_frame != 0:
            continue
        rel_idx += 1

        should_pause = (rel_idx % pause_every == 0)
        if not should_pause:
            text = f"Playing frame {abs_idx} | press P to annotate now"
            key = show_frame(args.window_name, frame, display_scale, text, wait_ms)
            if key >= 0:
                key_low = key & 0xFF
                if key_low == ord("p"):
                    should_pause = True
                elif key_low == ord("q") or key == 27:
                    stop_all = True
                    break

        if should_pause:
            header = f"Annotate frame {abs_idx} (t={abs_idx / fps:.3f}s)"
            action, boxes = annotator.annotate(frame, header)
            if action == "quit":
                stop_all = True
                break
            if action == "confirm" and len(boxes) > 0:
                apply_boxes(frame, boxes, composite, roi_layer, roi_mask)
                record_id = append_box_records(
                    frame,
                    boxes,
                    abs_idx,
                    rel_idx,
                    fps,
                    patch_dir,
                    records,
                    record_id,
                )

    cap.release()
    cv2.destroyAllWindows()

    meta = {
        "video_path": args.video_path,
        "fps": fps,
        "start_t": args.start_t,
        "end_t": args.end_t,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "pause_every": pause_every,
        "stop_early": stop_all,
    }
    save_outputs(args.output_dir, background, composite, roi_layer, roi_mask, records, meta)

    print(" -- Saved background_first_frame.png")
    print(" -- Saved roi_layer.png / roi_mask.png")
    print(" -- Saved composite_result.png")
    print(" -- Saved roi_records.json and patch crops")


if __name__ == "__main__":
    main()
