# Drone Trajectory Compositor

This repository contains two related workflows:

1. `composite_image.py`: merge frames from a video into a single composite image.
2. Drone trajectory visualization pipeline: annotate ROI, postprocess, cut out the drone, render highlight/aura effects, and export GIF/video.

## Attribution

This repository is based on and extended from [`RENyunfan/composite_image`](https://github.com/RENyunfan/composite_image).

The original project provides the base video-to-composite-image workflow in `composite_image.py`. This repository adds the drone ROI annotation, postprocess, cutout, rendering, and animation pipeline on top of that foundation.

## Environment

Install the required dependencies from the repository root:

```bash
pip install opencv-python numpy pillow
```

Notes:
- Use `python3` instead of `python`.
- Run commands from the repository root.

## Repository Workflows

### 1. Composite Image From Video

This is the original lightweight workflow for merging a time range of video frames into one image.

#### VAR Mode (recommended)

```bash
python3 composite_image.py --video_path=./example_video.mp4 --start_t=0.0 --end_t=99.0 --skip_frame=2 --mode=VAR
```

![VAR mode example](./img/image-20230909002327059.png)

#### MIN Mode

```bash
python3 composite_image.py --video_path=./example_video.mp4 --start_t=0.0 --end_t=99.0 --skip_frame=2 --mode=MIN
```

![MIN mode example](./img/image-20230909002235029.png)

#### MAX Mode

```bash
python3 composite_image.py --video_path=./example_video.mp4 --start_t=0.0 --end_t=99.0 --skip_frame=2 --mode=MAX
```

![MAX mode example](./img/image-20230909002149494.png)

Parameters:
- `--video_path`: path to the input video
- `--start_t`: start time for compositing
- `--end_t`: end time for compositing
- `--skip_frame`: frame skip interval; use `1` to process every frame
- `--mode`: image merge mode
  - `VAR` (recommended): use the pixel furthest from the mean
  - `MAX`: keep the lightest pixel
  - `MIN`: keep the darkest pixel

### 2. Drone Highlight and Trajectory Rendering Pipeline

This is the recommended end-to-end workflow for highlighting a drone and generating a polished visual result.

#### 2.1 Annotate Drone ROI Interactively

```bash
python3 drone_highlight_track.py \
  --video_path ./exp4.mp4 \
  --output_dir ./output \
  --start_t 0.0 \
  --end_t 99.0 \
  --skip_frame 40 \
  --pause_every 1 \
  --annotate_first_frame 1 \
  --display_scale 1.0
```

Common controls:
- drag with mouse: draw one bounding box per frame
- `Enter`: confirm and go to next frame
- `S` / `N` / `Space`: skip current frame
- `U`: undo
- `C`: clear
- `Q` / `ESC`: quit

Outputs:
- `output/background_first_frame.png`
- `output/roi_records.json`
- `output/patches/*.png`

#### 2.2 Postprocess ROI Results

```bash
python3 roi_postprocess.py \
  --input_dir ./output \
  --output_dir ./output/postprocess \
  --exclude_patch_files patch_000020_f000840.png
```

Optional arguments:
- `--exclude_frame_indices 840,880`
- `--add_first_bbox x1,y1,x2,y2`

Outputs:
- `output/postprocess/ordered_rois/*.png`
- `output/postprocess/postprocess_summary.json`

#### 2.3 Cut Out the Drone

Manual correction is recommended:

```bash
python3 postprocess_cutout.py \
  --postprocess_dir ./output/postprocess \
  --interactive 1 \
  --interactive_display_scale 4.0 \
  --interactive_brush_radius 4
```

Common controls:
- left mouse drag: paint
- `F`: keep mode
- `B`: erase mode
- `[` / `]`: brush size
- `R`: reset
- `C`: clear
- `A`: keep all
- `Enter`: confirm next image
- `S` / `N` / `Space`: skip
- `Q` / `ESC`: quit

Outputs:
- `output/postprocess/cutout/cutouts_rgba/*.png`
- `output/postprocess/cutout/masks/*.png`
- `output/postprocess/cutout/cutout_summary.json`

#### 2.4 Render Highlight and Aura

```bash
python3 render_cutout_results.py \
  --postprocess_dir ./output/postprocess \
  --output_dir ./output/postprocess/cutout/rendered_pale_yellow_dim085 \
  --show_trajectory 0 \
  --show_aura_trail 1 \
  --trajectory_break_after_ids 18 \
  --aura_base edge \
  --aura_color 180,255,255 \
  --aura_alpha 0.18 \
  --aura_width 42 \
  --aura_blur_sigma 10 \
  --aura_cover_extra 10 \
  --aura_show_dots 0 \
  --aura_dot_alpha 0.85 \
  --dim_background 1 \
  --background_dim_factor 0.85
```

Notes:
- color arguments use `B,G,R`
- `--aura_show_dots 0` keeps only the glow area without dots
- `--trajectory_break_after_ids 18` breaks the line between item 18 and 19

#### 2.5 Export GIF and Video

```bash
python3 make_drone_animation_gif.py \
  --postprocess_dir ./output/postprocess \
  --background_image ./output/background_first_frame.png \
  --output_gif ./output/postprocess/cutout/rendered_pale_yellow_dim085/drone_accumulate_from_empty_then_aura_3s_edge_only_fast2_bgfirst.gif \
  --total_seconds 3.0 \
  --fps 30 \
  --phase1_ratio 0.60 \
  --gif_scale 1.0 \
  --highlight_alpha 0.0 \
  --trajectory_break_after_ids 18 \
  --aura_step_items 2.0 \
  --aura_color 180,255,255 \
  --aura_alpha 0.18 \
  --aura_width 42 \
  --aura_blur_sigma 10 \
  --aura_cover_extra 10 \
  --aura_show_dots 0 \
  --aura_dot_alpha 0.85 \
  --dim_background 0
```

Convert GIF to MP4:

```bash
ffmpeg -y \
  -i ./output/postprocess/cutout/rendered_pale_yellow_dim085/drone_accumulate_from_empty_then_aura_3s_edge_only_fast2_bgfirst.gif \
  -vf "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2" \
  -movflags +faststart \
  -pix_fmt yuv420p \
  ./output/postprocess/cutout/rendered_pale_yellow_dim085/drone_accumulate_from_empty_then_aura_3s_edge_only_fast2_bgfirst.mp4
```

## Output Structure

- `output/roi_records.json`: ROI annotations for sampled frames
- `output/background_first_frame.png`: first-frame background
- `output/patches/`: cropped patches from the annotation phase
- `output/postprocess/ordered_rois/`: reordered ROI patches
- `output/postprocess/cutout/cutouts_rgba/`: cutout results with transparent background
- `output/postprocess/cutout/rendered_*/`: rendered images, GIFs, and videos

## Suggested `.gitignore`

This repository may generate large videos and derived outputs. In most cases, do not commit those artifacts.

```gitignore
output/
interactive_output/
*.mp4
*.gif
*.png
__pycache__/
```

If you need to keep `img/` examples tracked, do not ignore all `*.png`. Prefer ignoring only generated output directories.

## Troubleshooting

1. `python: command not found`

Use `python3`.

2. Running scripts from `output/postprocess` causes path errors

Run commands from the repository root, or use correct relative paths such as `../../script.py`.

3. Background dimming does not change

`--dim_background` and `--background_dim_factor` control background brightness. `--aura_dot_alpha` only affects trajectory dot transparency.
