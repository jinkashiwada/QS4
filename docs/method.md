# Viewpoint stabilization

QS4 aligns each frame directly to one reference in a short clip. Coordinates are zero-based OpenCV pixel centers in the stored video raster. For videos with rotation metadata, interpret points and principal-point coordinates in that raster. The output uses the reference raster orientation. One black pixel is appended on the right or bottom when an input dimension is odd, to allow H.264 4:2:0 encoding.

For AKAZE with M1, `--relay-window N` lets a rejected direct fit use one intermediate frame chosen from the three most recent directly fitted frames within the previous N frames (default 0, disabled). QS4 uses a reciprocal 0.85-ratio test and checks the local fit, the composed projection and the support in the reference mask. Relay estimates can be less accurate and carry the status `M1_via_anchor`, with the anchor index, direct rejection reasons and held-out residual through the anchor recorded in `quality.json`.

RoMa results can differ by several pixels across devices such as CPU and MPS, so use the same device when reproducing a run (CPU with FP32 by default).

| Stage | Implementation | Paper correspondence |
| --- | --- | --- |
| Eligible fixed background | A hand-set upper band, inclusion and exclusion polygons, and optional artifact rectangles, optionally intersected with SAM water-core exclusion and reference-frame inverse-depth exclusion. | §4.2 and Text S7.2 |
| Direct correspondence | RoMa v2 2.0.1, base setting, with a balanced spatial selection of up to 5,000 pairs after testing both endpoints. AKAZE is a weight-free option with reciprocal 0.8-ratio tests. It uses up to 1,920 pixels of width and retries detection at a lower response threshold when few features survive the background mask. | §4.2 and Text S7.2 use RoMa v2. |
| Holdout and outlier removal | Keep the highest-ranked pair in each 2-pixel duplicate neighborhood at both endpoints. Hold out points before fitting using a deterministic modulo-10 rule on quantized source coordinates. Its nominal fraction is 10%; regular dense grids can yield a larger fraction (20.1% across the 660 refitted study frames). Fit M1 with MAGSAC++ (5 input pixels), then keep robust inliers with symmetric transfer error at most 6 pixels. Apply minimum support, residual and projection checks. | Text S7.2 |
| Restricted models | Fit M2 by least squares to the same inliers. Initialize M3 and M4 from M2 and minimize forward image residuals. A failed rotational fit can inherit M2. | §4.2 and Text S7.2 |
| Diagnostics | Use each frame's median forward held-out residual and support-aware normalized cross-correlation in the selected 61 × 61 fixed windows. The comparison page synchronizes the rendered videos and can show reference guide lines. | Text S7.2 and Table S6 |

## Model parameters

- **M1 — projective.** The general 3 × 3 homography has eight free parameters after removing homogeneous scale.
- **M2 — similarity.** In-plane rotation, uniform scale and two translations.
- **M3 — camera rotation.** `H = K R K⁻¹`, with three rotation parameters.
- **M4 — rotation plus zoom.** `H = K diag(s,s,1) R K⁻¹`, with positive uniform zoom and three rotation parameters.

For M3/M4, use `--focal-px` to set the focal length in stored reference pixels. Both axes use that focal length. The principal point defaults to `((width−1)/2, (height−1)/2)`. If the input was cropped or resized, move the principal point through that pixel mapping and scale the focal length using the same resize factor before supplying the values. A principal point can lie outside a cropped image. The paper selected interval-specific values by profiling the training residual. The CLI accepts those values as inputs. A viewpoint-stabilization focal length need not equal the focal length from ICUS metric calibration.

## Static-region configuration

Save an optional JSON file and pass `--config`. This example uses pixel coordinates for a 960 × 540 clip.

```json
{
  "bands": {
    "0": [[0, 315], [480, 290], [959, 310]],
    "20": [[0, 306], [480, 282], [959, 301]]
  },
  "exclude": [[0, 0, 225, 48]],
  "fixed_windows": [[320, 180], [640, 180]],
  "guide_lines": [[[275, 155], [415, 152]], [[580, 174], [580, 225]]]
}
```

The band keeps pixels above the piecewise-linear boundary. Anchor frames share x coordinates, and their y values interpolate over the source frame indices. Rectangles use half-open bounds `[x0, y0, x1, y1]`. The generic mask applies a four-pixel erosion in the source raster. SAM uses the below-band area as a prompt at each anchor; only validated water cores are removed. A frame without a resolved SAM mask retains the hand mask and is flagged in `quality.json`. Fixed-window centers and guide lines use output canvas coordinates. A fixed-window center needs at least 90 pixels of clearance on every side.

`include_polygons` keeps the union of its polygons within the band, if a band is supplied. `exclude_polygons` removes the union of its polygons in addition to the rectangles. Give each polygon as three or more `[x, y]` vertices in reference-frame pixels. A list applies the same geometry at every frame. For a moving boundary, give an object keyed by zero-based source frame, using the same polygon and vertex order at each key. Coordinates interpolate linearly between keys and use the nearest key outside that range. Draw keyed vertices on their corresponding source frames, in the same pixel units as the reference.

```json
{
  "include_polygons": [[[10, 10], [900, 10], [950, 420], [10, 470]]],
  "exclude_polygons": {
    "0": [[[20, 215], [650, 200], [820, 438], [20, 456]]],
    "20": [[[20, 219], [670, 210], [819, 441], [20, 458]]]
  }
}
```

## Output and interpretation

`raw_to_canvas_h00…h22` maps source raster coordinates into the fixed output canvas. Matrices use homogeneous coordinates and are applied by QS4 when rendering. The reference has an identity transform. A rejected frame has blank matrix fields and a black video frame to retain timing. The transform table records both input PTS and output PTS with their rational time bases. The output timeline starts at zero and preserves exact frame-to-frame PTS differences. The encoder writes video only. Add `--save-inliers` to export the shared M1 fit inliers to `inliers.csv`, with both endpoints in the stored input pixel raster.

The CLI takes a continuous user clip and has no historical v1 transform to inherit. Paper comparisons additionally used archived v1 fallback matrices, the study's crop and margin and a matched reference picture. Those inputs are outside the release candidate. The fixed-window diagnostic uses the in-memory rendered pixels, whereas Table S6 measured the encoded research videos. Low background residuals cannot validate extrapolation over water, particularly when the camera translates, the water is far from the supporting points or there is near-field parallax.
