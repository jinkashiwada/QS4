"""Build a local comparison page for several fits on the same canvas."""

import csv
from fractions import Fraction
from html import escape
import json
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote


def write_comparison(runs, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    cards = []
    reference_signature = None
    frame_times = None
    all_lines = []
    for run in runs:
        run = Path(run)
        metadata = json.loads((run / "metadata.json").read_text())
        quality = json.loads((run / "quality.json").read_text())["frames"]
        with (run / "frame_transforms.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(quality) or not rows:
            raise ValueError("The frame table and quality records do not align.")
        source_timing = [int(r["source_pts"]) * Fraction(r["source_time_base"]) for r in rows]
        timing = [int(r["output_pts"]) * Fraction(r["output_time_base"]) for r in rows]
        signature = (metadata["canvas_size"], metadata["source_reference_frame"],
                     metadata["source_start_frame"], source_timing, timing)
        if reference_signature is not None and signature != reference_signature:
            raise ValueError("Runs must share the same canvas, reference and frame timestamps.")
        reference_signature = signature
        frame_times = [float(t) for t in timing]
        held = [r["heldout_median_px"] for r in quality if r["heldout_median_px"] is not None]
        shifts = [w["shift_px"] for r in quality for w in r["fixed_windows"] if w["result"] == "ok"]
        holdout = f"{median(held):.3f} px ({len(held)} frames)" if held else "Unavailable"
        window = f"{median(shifts):.3f} px ({len(shifts)} windows)" if shifts else "Unavailable"
        count = sum(r["valid"] == "True" for r in rows)
        video = run / "stabilized.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        src = escape(quote(os.path.relpath(video, output.parent), safe="/"), quote=True)
        label = escape(f'{metadata["model"]} · {metadata["matcher"]}')
        w, h = (int(v) for v in metadata["canvas_size"])
        cards.append(f"""
<section><h2>{label}</h2>
<div class="media">
<video src="{src}" preload="metadata" muted playsinline aria-label="{label}"></video>
<canvas width="{w}" height="{h}" aria-hidden="true"></canvas>
</div>
<dl><dt>Valid frames</dt><dd>{count}/{len(rows)}</dd>
<dt>Held-out residual</dt><dd>{holdout}</dd>
<dt>Fixed-window shift</dt><dd>{window}</dd></dl></section>""")
        all_lines.append([[[float(v) for v in point] for point in line]
                          for line in metadata["guide_lines"]])
    if not cards:
        raise ValueError("Select at least one run.")
    page = _PAGE.replace("__CARDS__", "".join(cards)).replace(
        "__TIMES__", json.dumps(frame_times, allow_nan=False)
    ).replace("__LINES__", json.dumps(all_lines, allow_nan=False))
    with output.open("x") as stream:
        stream.write(page)


_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>QS4 stabilization comparison</title>
<style>
body{font:1rem system-ui;color:#182830;background:#f4f7f7;margin:0;padding:1.5rem}
main{max-width:1240px;margin:auto}
h1{font-size:1.5rem;margin:0 0 1rem}
h2{font-size:1.05rem;margin:.2rem 0 .75rem}
.controls{display:flex;flex-wrap:wrap;gap:.8rem;align-items:center;margin-bottom:1rem}
input[type=range]{width: min(38rem,65vw)}
button{font:inherit;padding:.3rem .7rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:1rem}
section{background:white;padding:1rem;border:1px solid #d1dddd;border-radius:.5rem}
.media{position:relative}
video{display:block;width:100%;height:auto;background:black}
canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
dl{margin-bottom:0;display:grid;grid-template-columns:auto 1fr;gap:.3rem .75rem}
dd{margin:0}
</style>
<main><h1>QS4 stabilization comparison</h1>
<div class="controls"><button type="button" id="play">Play</button>
<label for="frame">Frame</label><input id="frame" type="range" min="0" value="0">
<output id="position"></output></div>
<div class="grid">__CARDS__</div></main>
<script>
const times = __TIMES__;
const lines = __LINES__;
const videos = Array.from(document.querySelectorAll("video"));
const slider = document.getElementById("frame");
const play = document.getElementById("play");
const position = document.getElementById("position");
slider.max = times.length - 1;
function show(i) {
  slider.value = i;
  position.value = i + " / " + slider.max + " · " + times[i].toFixed(3) + " s";
}
function seek(i) {
  const offset = i+1 < times.length ? Math.min(.0001, (times[i+1]-times[i])/2) : 0;
  videos.forEach(v => { if (v.readyState) v.currentTime = times[i] + offset; });
  show(i);
}
slider.addEventListener("input", () => { videos.forEach(v => v.pause()); seek(+slider.value); });
play.addEventListener("click", () => {
  if (!videos[0].paused) { videos.forEach(v => v.pause()); return; }
  seek(videos[0].ended ? 0 : +slider.value);
  Promise.all(videos.map(v => v.play())).catch(() => videos.forEach(v => v.pause()));
});
videos[0].addEventListener("play", () => { play.textContent = "Pause"; });
videos[0].addEventListener("pause", () => { play.textContent = "Play"; });
videos[0].addEventListener("timeupdate", () => {
  if (videos[0].paused) return;
  let i = +slider.value;
  while (i+1 < times.length && times[i+1] <= videos[0].currentTime) i++;
  show(i);
  videos.slice(1).forEach(v => {
    if (Math.abs(v.currentTime-videos[0].currentTime) > .08) v.currentTime = videos[0].currentTime;
  });
});
document.querySelectorAll("canvas").forEach((canvas, i) => {
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = "#32f6de";
  ctx.lineWidth = Math.max(2, canvas.width/500);
  for (const [a, b] of lines[i]) {
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  }
});
show(0);
</script></html>
"""
