# Outputs

`labels.json` is the ground truth, in [COCO's detection format](https://cocodataset.org/#format-data): per frame, a box and mask per target, with its range and bearing from the camera, its true heading, its `dims_m` (length, beam and height above the waterline, as built), the horizon, and what rendered it. A target's category is its asset's type, under its kind's supercategory, with a fixed id, so every `labels.json` agrees. FiftyOne reads the boxes and their fields as they are; the per-frame keys (`horizon_px`, `camera`, `band`, `hfov_deg`, `time_s`) stay in the JSON:

```python
import fiftyone as fo

fo.Dataset.from_dir("out/", fo.types.COCODetectionDataset, data_path=".")
```

Boxes, masks, `horizon_px` and poses are true at the frame's `time_s`. While a thermal camera turns, its picture trails them by `lag_tau_s` times the turn rate on average, and further where the camera filters from frame to frame. The rows are read in turn, `row_readout_s` apart, so only the middle row is seen at `time_s`; the rows above it are earlier and those below it later. A sequence's first frame has neither, as no frame before it tells how the camera turns. A small target can trail out of its mask on a fast turn, and is then dropped as `low_contrast`.

A mask is the target's object-index pixels, so an occluding wave leaves it holes or splits it; the box is its extent. It is stored as `segmentation`, COCO's uncompressed run-length encoding with `iscrowd` 0: `size` is `[height, width]` and `counts` alternates background and target runs, background first, counted down each column. supervision decodes it as is:

```python
import supervision as sv

dataset = sv.DetectionDataset.from_coco("out/", "out/labels.json", force_masks=True)
```

FiftyOne's COCO importer loads the same masks as `segmentations`, once pycocotools is installed.

![FiftyOne's detections and segmentations for one frame](fiftyone.jpg)

![Masks lit, the rest dimmed](masks.jpg)

A target a viewer cannot tell from its surroundings gets no box or mask, as an occluded one gets none. On each of its rows the background is the line through the medians of the background either side, past the few pixels its own glare reaches. The target's mean ΔE*ab from that line, less the flanks' mean ΔE*ab from it, is its excess, a local target-to-clutter contrast (Schmieder & Weathersby 1983). Under `labels.MIN_EXCESS_DE` the target is dropped. Only an 8-bit frame as written is judged, EO or LWIR: an exr or a 16-bit LWIR png keeps every box and mask.

With `outputs.keep_if_any_sees`, a target that any camera of a band sees at an instant is boxed in every camera of that band that has it in frame.

Every target left without a box is listed under `dropped`, with its image, range, bearing and reason: `no_pixels` (out of frame, hidden or under a pixel), or `low_contrast`, with its excess, box and area.

![A ship too faint to box](visibility.png)

`in_frame_share`, on dropped targets and annotations, is the share of the box around the whole target that the frame holds. At 0 the target is out of frame; above 0, a `no_pixels` target is hidden, or too small to cover a pixel. It is null where the target reaches behind the camera.

`track_id` is the target's, the same in every camera, band and frame of one seed, boxed or dropped. In a merged `--variants` root each seed starts its ids again; the `file_name` of an instant's images tells its seed.

`instants` is the truth to score fused boxes, tracks and ranges against. Each holds one rig at one time: the `image_ids` it took, its poses, `horizon_deg`, and under `targets` every target, in view or not. `position_m` from one instant to the next gives a target's velocity.

- **World** is east, north, up in metres, its origin at sea level under the ownship's start. North is the ownship's heading of 0, which bearings turn clockwise from, in [0, 360).
- **`T_world_ownship`** and **`T_world_head`** take a point in the ownship's axes (starboard, bow, up) and the head's (right, ahead, up) to world. A camera's pose is `T_world_head` times its `extrinsics["head"]` in `calibration.json`, in OpenCV's axes.
- **Ranges and angles** in `instants` are from the head; an annotation's are from its camera.
- **`left_deg`, `right_deg`, `bottom_deg`, `top_deg`** box the whole target, as if nothing hid it: bearings, `right_deg` below `left_deg` when it spans north, then elevations up from the horizontal, `bottom_deg` at the nearest waterline.
- **`horizon_deg`** is the horizon's elevation, below 0, or null while a wave holds the head below the sea's mean level.

Limitation: a turbine's box holds its blades where the first frame has them, and `top_deg` reads low within about 100 m of a ship over 100 m long.

```python
import json

truth = json.load(open("out/labels.json"))
boxed = {(a["image_id"], a["track_id"]) for a in truth["annotations"]}
for instant in truth["instants"]:
    for target in instant["targets"]:
        seen = any((i, target["track_id"]) in boxed for i in instant["image_ids"])
        print(instant["time_s"], target["track_id"], target["waterline_range_m"], seen)
```

`scenario.toml` beside `labels.json` is the scenario as rendered: `extends`, presets and `--set` resolved. At the same commit it renders the same scene again on its own. At a `--variants` root it is the run's template; each seed's draws are under `info.scenarios`.

`render --variants` writes one `labels.json` per seed folder and merges them into one beside the folders: ids renumbered, each `file_name` from there, and each seed's scenario, every drawn value in it, under `info.scenarios` by its folder. `video` and `panorama` take one seed folder: a merged root has no `calibration.json`, and its seeds repeat each camera's times.

A recording folder from `seascape recording` carries its own `labels.json`: the render's, cut to the cameras the folder holds, with `info` whole. Each image also names its `video`, the folder's mp4, and its `frame`, its 0-based index in that mp4, which is the `counter` of its row in the camera's metadata CSV. Its `file_name` is still the frame's path in the render, which the folder does not hold.

An LWIR jpg is what a thermal camera shows: 8-bit grey through the camera's `agc`, its curve damped so a clip does not flicker. An LWIR png is what it measures: 16-bit centikelvin, the unit radiometric thermal cameras write, so `cv2.imread(path, cv2.IMREAD_UNCHANGED) / 100` is kelvin. A viewer shows that as flat grey; `montage`, `panorama` and `video` tone it through the same AGC as the jpg.

The AGC defaults to a FLIR Boson+'s factory settings, information-based equalisation: detail takes the greys a smooth sea or sky would. `agc = { preset = "night" }` takes one of FLIR's presets for its Boson-based M364C LR (`day`, `night`, `high_contrast`, `dock`); a field beside it, set or drawn, overrides the preset. `information_based = false` is plain plateau equalisation, and `linear_fraction = 1` a linear stretch, which leaves a frame with a hot exhaust a few greys. `level_rate_k_s` limits how fast the curve slides, so the contrast takes seconds to settle after something hot or cold enters. The Jenoptik preset sets it as measured on one; an `agc` preset beside it drops it.

`agc = { preset = "clahe" }` replaces it with OpenCV's CLAHE of the 16-bit counts, stretched over 0-255, to match recordings whose 8-bit was made that way. Its curve changes from tile to tile and frame to frame, so a panorama shows its seams and a clip can flicker.

`seascape montage` lays a render out for review, one row per band, each frame captioned with its camera. It reads the images already written, so it needs no Blender and a layout can be redone without re-rendering:

```bash
uv run seascape render scenarios/twin-pod.toml -o out/
uv run seascape montage scenarios/twin-pod.toml -o out/   # out/montage.png
```

`seascape panorama` stitches each rig's frames, per band, from `calibration.json`:

```bash
uv run seascape panorama out/ --projection rectilinear --frame head --ruler
```

`--overlay` puts each rig's bands in one image instead, every frame outlined and named, to show how they cover each other.
