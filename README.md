# QS4: Quasi-Static Stabilization for Social Sensing

<p align="center">
  <img src="demo.gif" width="720" alt="QS4 Demo">
</p>
<p align="center">
  <img src="demo2.gif" width="720" alt="QS4 Demo2">
</p>
<p align="center">
  <sub>Both animations are made with QS4 v2.0 in its standard setup (AKAZE, model M1). The v1.0 animations remain available at the v1.0 tag.</sub>
</p>


---

## Versions

- **v1.0 — Water (2026).** This tag designates the public repository snapshot associated with Kashiwada & Nihei (2026). **Tag:** [v1.0](https://github.com/jinkashiwada/QS4/tree/v1.0)
- **v2.0 — ICUS study.** This version adds a Python package for Step 1, the viewpoint stabilization used in the ICUS paper (manuscript in preparation). The original Step 1–3 scripts and sample workflow remain available below.

## Step 1 in v2.0

Choose a projective homography (M1), a similarity (M2), a camera rotation (M3), or a camera rotation with zoom (M4). When fixed features appear only across the street, a general homography can align those features yet extrapolate poorly across the water. Constraining the model and comparing the stabilized views makes that behavior easier to assess. See [method and paper correspondence](docs/method.md).

QS4 v2.0 offers two ways to find corresponding points between frames. **AKAZE is the standard.** It needs no model weights, runs on a CPU, and is what the animations at the top of this page use. **RoMa v2 is optional.** Set it up when you need the background fixed more accurately than AKAZE achieves on your clip ([Higher accuracy: add RoMa v2](#higher-accuracy-add-roma-v2-optional)).

### Standard: run on your own clip with AKAZE

Install the package in a Python environment with H.264 encoding support through PyAV.

```bash
python -m pip install .
python -m qs4 stabilize my_clip.mp4 --reference-frame 0 --model M2 --output run
```

The default AKAZE matcher runs without model weights. Use a short clip with a common viewpoint and a clearly visible fixed background. Frame numbers are zero-based. Use `--config background.json` to specify background bands, excluded rectangles, check windows or guide lines. With M3 or M4, supply `--focal-px` in reference-frame pixels and optionally `--principal-point X Y`. With `--model all`, QS4 fits all four models to the same correspondences. See [model setup and licenses](docs/models_and_licenses.md) for the optional SAM 2.1 water exclusion and the optional reference-side depth exclusion.

With AKAZE and M1, `--relay-window N` allows a rejected frame to register through one directly fitted frame among the previous N frames. The default of 0 leaves rejected frames blank. Relay estimates can be less accurate and are marked `M1_via_anchor` in the `status` field of `frame_transforms.csv` and `quality.json`.

Use `--end-frame N` to include frames through source frame N, or omit it to continue through the last frame of the video.

Use `include_polygons` to keep selected background areas and `exclude_polygons` to remove water or foreground occlusions. Give vertices as `[x, y]` reference-frame pixels. This example uses a fixed exclusion. See [static-region configuration](docs/method.md#static-region-configuration) for frame-specific polygons and how they combine with bands and rectangles.

```json
{"exclude_polygons": [[[20, 210], [650, 200], [820, 440], [20, 460]]]}
```

Each run writes `stabilized.mp4`, `frame_transforms.csv`, `metadata.json` and `quality.json`. Open `compare.html` to check background alignment and residuals. To compare runs made separately on the same source clip and reference, run:

```bash
python -m qs4 compare run_m2 run_m4 --output comparison.html
```

[Open the stabilized MP4 in ICUS](docs/to_icus.md) to calibrate and draw inspection lines. Background alignment and low held-out residuals alone cannot establish the accuracy of water-surface distances or velocities.

### Higher accuracy: add RoMa v2 (optional)

Move to RoMa v2 when the standard run leaves too much motion in the background, for example when many frames are left blank or when fixed objects still drift in `compare.html`. RoMa v2 is a learned dense matcher and is the matcher used in the ICUS paper. It needs PyTorch and model weights that you obtain yourself, and it takes several seconds per frame on a CPU.

1. Install the additional dependencies.

   ```bash
   python -m pip install '.[roma]'
   ```

2. Download `romav2.0.1.pt` from the [official RoMa v2.0.1 release](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1) and place it in the `checkpoints` subdirectory of the folder printed by this command.

   ```bash
   python -c "import torch; print(torch.hub.get_dir())"
   ```

3. Set up the DINOv3 backbone as the [RoMa v2 instructions](https://github.com/Parskatt/RoMaV2) describe, and read the terms. The backbone is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). QS4 includes no model weights. See [model setup and licenses](docs/models_and_licenses.md) for details and for offline use.

4. Run the same command with `--matcher roma` and a new output folder.

   ```bash
   python -m qs4 stabilize my_clip.mp4 --reference-frame 0 --model M2 --matcher roma --output run_roma
   ```

5. Compare the two runs side by side.

   ```bash
   python -m qs4 compare run run_roma --output comparison.html
   ```

The table gives one example, measured on `Sample.mp4` with reference frame 109, model M1 and the same background polygons for both matchers. Displacement and jitter of fixed objects are in source pixels, measured in 14 windows on the frames that all three methods registered.

| | v1.0 | v2.0 AKAZE (standard) | v2.0 RoMa v2 |
| --- | ---: | ---: | ---: |
| Frames registered, of 306 | 209 | 188 | 212 |
| Displacement, 95th percentile, the 94 frames of the animation | 5.44 | 3.03 | 2.63 |
| Displacement, 95th percentile, whole clip (188 frames) | 14.59 | 7.75 | 2.80 |
| Jitter between frames, whole clip | 1.95 | 0.72 | 0.48 |

On the second sample clip (Video 2 in the animations above, five views and 438 frames in total), the two matchers performed about equally. The 95th percentile of the displacement was 6.82 px with AKAZE and 7.15 px with RoMa v2 (8.56 px with v1.0), and the jitter was 0.52 px and 0.71 px (1.05 px with v1.0). RoMa v2 is therefore not always the more accurate choice. Compare the two runs on your own clip before adopting one.

RoMa v2 results can differ by a few pixels between devices such as CPU and MPS. Use the same device to reproduce a run. The default is the CPU in FP32.

### Public checks

To run the public checks from the source tree:

```bash
python -m unittest discover -s tests -v
python tests/check_street.py --image synthetic_street.png --output street_check
```

The second command creates the short shake video from a local synthetic street image. Set `PYTHONPATH=.` or install the package before invoking that script. The test image from the ICUS virtual-street experiment is the input used for validation.

## Overview
This study proposes the **Quasi-Static Stabilization for Social Sensing (QS4)** method, 
which enables the evaluation of water surface velocity distributions from unstable citizen video data.
The Python scripts demonstrate the processing pipeline, including:
- Feature detection and stabilization (Step 1)
- Homography-based orthorectification (Step 2)
- Optical flow analysis and visualization (Step 3)

---

## Current Status
**Status:** Published in *Water* on 29 April 2026  
**Recognition:** Selected as an **Editor's Choice Article** by *Water*.

- [Open-access article (DOI: 10.3390/w18091054)](https://doi.org/10.3390/w18091054)
- [Tokyo University of Science announcement (22 December 2026)](https://www.tus.ac.jp/today/archive/20261222_8913.html)

The repository contains demonstration scripts and may continue to evolve. The current code is not guaranteed to be identical to the version used in the published study.

---

## How to Cite
If you use or refer to QS4 in your research, please cite the published article:

> Kashiwada, J.; Nihei, Y. Evaluation of Water Surface Velocity Distribution Using a Quasi-Static Stabilization Technique for Social Sensing. *Water* **2026**, *18*(9), 1054. [https://doi.org/10.3390/w18091054](https://doi.org/10.3390/w18091054)

---


For results using the new Step 1, also cite the ICUS manuscript and the software release:

> Kashiwada, J. *ICUS: Image Calibration Guided by Urban Structure for Evaluating Water Surface Velocity from Urban Flood Videos with Insufficient Ground Control Points*. Manuscript in preparation. **Article DOI:** <!-- Add when assigned. -->

> Kashiwada, J. *QS4: Quasi-Static Stabilization for Social Sensing*, v2.0.0 [Software]. **Archive DOI:** to be assigned when the release is archived.

See [CITATION.cff](CITATION.cff) for citation metadata.

---

# Original v1.0 Workflow

## Step 1 – Video Stabilisation

```bash
python 01_Step1_StabilizeVideo.py <video.mp4> --reference-frame <index> --output-scale <scale> [--roi X Y W H]
```
**Outputs (stored under `output/`):**
- `<video>_homography_preview.mp4` – stabilised preview video  
- `<video>_homography.csv` – per-frame projective transforms + match counts (`matches_total`, `matches_inliers`)  
- `01_match_viz/<video_stem>_matches.mp4` – reference vs current frame match visualisation  
- `01_QSIs/<video_stem>/frame_XXXX.png` – stabilised frames  
  (omit with `--skip-frame-export`, scale output via `--output-scale` if needed)

---

## Step 2 – Ortho-rectification Workflow

### 2-1 GCP Digitising
```bash
python 02-1_Step2_GCPCollector.py [--frames-dir output/01_QSIs/<video_stem>] [--frame-index N]
```
(Skip this step when a curated `GCPdata.csv` is supplied.)  
Select a representative stabilised frame, click GCPs, and populate `GCPdata.csv`.  
Annotated frames are written to `output/02-1_GCPs/<frame_name>/`.

---

### 2-2 Homography Calibration
```bash
python 02-2_Step2_CalcHomography.py --gcp GCPdata.csv [--enable-plot]
```
Produces:
- `output/02-2_transformed/homography_matrix.csv`  
- `output/02-2_transformed/homography_transformation_output.csv`  
- `output/02-2_transformed/overall_map.png`  
- Optional `residual_scatter.png` when `--enable-plot` is supplied

---

### 2-3 Apply Homography to Frames
```bash
python 02-3_Step2_ApplyHomography.py --gcp GCPdata.csv
```
Step 1 frames are discovered automatically under `output/01_QSIs/`  
(or specify `--frames-dir` to override).  
The first run creates `output/02_region_config.csv` (bounds + pix_per_meter); edit this file as required.  
Orthorectified PNGs are written to `output/02-3_Ortho-QSIs/<video_stem>/`.

---

### 2-4 Assemble Ortho Frames to Video
```bash
python 02-4_Step2_FramesToVideo.py
```
When multiple orthorectified sets exist, choose one from the prompt. Provide start/end indices and fps;  
the assembled MP4 is saved to `output/Ortho-QSI_<start>_<end>.mp4`.

---

## Step 3 – Optical Flow & Velocity Visualisation
```bash
python 03_Step3_OpticalFlow.py analyze --settings OpticalFlow_setting.csv [options]
python 03_Step3_OpticalFlow.py visualize --settings OpticalFlow_setting.csv [options]
```
- Reads `pix_per_meter` from `output/02_region_config.csv` (prompting if missing).  
- ROI selection dialog opens for confirmation; updates are saved back to `OpticalFlow_setting.csv`.  
- `analyze`: computes Farnebäck optical flow unless `--render-only` is supplied, then regenerates plots from existing CSVs.  
- `visualize`: generates plots from previously saved flow data.  

**Outputs per video (under `output/03_OpticalFlow/<stem>/`):**
- `optical_flow_overlay.mp4` – vectors on stabilised footage  
- `average_optical_flow_vectors.csv` – mean flow field in pixel units  
- `flow_heatmap.png` / `flow_heatmap_sketch.png` – heatmap (jet) + white vectors, scaled between 0 and ceil(95th percentile) unless `--heatmap-min/--heatmap-max` provided.

---

### Common Options
| Option | Description |
|--------|--------------|
| `--vector-step <int>` | spacing between drawn vectors (pixels) |
| `--line-thickness <int>` | vector line width (default 1) |
| `--heatmap-min/max <float>` | override automatic colour scaling |
| `--render-only` | skip re-computation and regenerate plots only |

---

## Data Preparation Notes
1. Populate `GCPdata.csv` with lat/lon (degrees) or planar x/y (meters) and mark `valid=1` for points to include in calibration.  
2. Ensure `pix_per_meter` in `output/02_region_config.csv` matches the intended scale.  
3. `OpticalFlow_setting.csv` should list `video_path` (e.g., `output/Ortho-QSI_0000_0158.mp4`). ROI columns will be created/updated by Step 3.

---

## Directory Layout
```
output/
  ├─ 01_QSIs/<video_stem>/                    – stabilised frames (Step 1)
  ├─ 01_match_viz/<video_stem>_matches.mp4    – match visualisation (Step 1)
  ├─ 02-1_GCPs/<frame_name>/                  – annotated GCP images (Step 2-1)
  ├─ 02_region_config.csv                     – ortho bounds & pix-per-meter (Step 2-3)
  ├─ 02-2_transformed/                        – homography outputs (Step 2-2)
  ├─ 02-3_Ortho-QSIs/<video_stem>/            – orthorectified frames (Step 2-3)
  ├─ Ortho-QSI_<start>_<end>.mp4              – ortho video(s) (Step 2-4)
  └─ 03_OpticalFlow/<video>/                  – optical flow results (Step 3)
```


---

## Beginner Demo – Guided Workflow
1. Stabilise your footage:
   ```bash
   python 01_Step1_StabilizeVideo.py Sample.mp4 --reference-frame 109 --output-scale 1.2
   ```
   Check `output/01_match_viz/` for the match animation and confirm frames appear under `output/01_QSIs/`.
2. (Optional) Review `GCPdata.csv` and adjust valid flags/coordinates if needed.  
3. Calibrate the homography:
   ```bash
   python 02-2_Step2_CalcHomography.py --gcp GCPdata.csv
   ```
   Inspect `output/02-2_transformed/` for diagnostics and the homography matrix file.
4. Apply the homography to the stabilised frames:
   ```bash
   python 02-3_Step2_ApplyHomography.py --gcp GCPdata.csv
   ```
   If prompted, supply `pix-per-meter` (e.g., 10); orthorectified frames appear under `output/02-3_Ortho-QSIs/Sample/`.
5. Convert the orthorectified frames to a video:
   ```bash
   python 02-4_Step2_FramesToVideo.py
   ```
   Select the desired frame set and provide start/end indices and frame rate. Output: `output/Ortho-QSI_<start>_<end>.mp4`.
6. (Optional) Run optical flow analysis and visualisation:
   ```bash
   python 03_Step3_OpticalFlow.py analyze --settings OpticalFlow_setting.csv
   python 03_Step3_OpticalFlow.py visualize --settings OpticalFlow_setting.csv
   ```

---

## License
This repository is distributed under the MIT License.  
Users are free to use, modify, and distribute the code with appropriate credit.

Model weights are not included. The optional RoMa v2 matcher (`--matcher roma`) relies on a DINOv3 backbone that is distributed under the DINOv3 License, and the optional SAM 2.1 and Depth Anything V2 models have their own terms. If you enable them, obtain the weights yourself and follow those terms. See [model setup and licenses](docs/models_and_licenses.md).

---

## Contact
**Author:** Jin Kashiwada  
**Affiliation:** Department of Civil Engineering, Tokyo University of Science  
**Email:** jin.kashiwada@rs.tus.ac.jp
