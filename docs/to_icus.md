# Open a QS4 video in ICUS

1. Stabilize a short video with a single reference. To make the reference the first output frame for the generic ICUS importer, pass the same index to `--start-frame` and `--reference-frame`. Choose a clip and time span where that starting point is suitable.
2. Review `compare.html` and `frame_transforms.csv`. Check that the measurement interval contains only valid frames and that the entire inspection line stays within the transformed image support. Padding and rejected frames appear black. QS4 retains their timestamps.
3. In the ICUS input workspace, choose the local video file `stabilized.mp4`. The raster is already stabilized. Place the calibration principal point at the correct location on that canvas, add the vertical and horizontal structural lines, enter the waterline baseline and its real length, and check the calibration grid.
4. Draw the inspection line, set the time interval, inspect the space–time image, read the streak and save the velocity estimate.

The generic ICUS importer reads media timestamps and uses the first frame as its default reference (shown as frame 1 in the UI). It does not automatically consume the QS4 transform CSV, quality JSON or metadata JSON. Keep these files for traceability and use the QS4 table to identify invalid frames and check original-to-output frame correspondence.
