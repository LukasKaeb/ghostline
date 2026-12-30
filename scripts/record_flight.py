"""Record the viewer frame by frame, so that two versions show the same flight for comparison.

uv run python scripts/record_flight.py out.mp4 [challenge] [--seed N] [--drone ID]

Needs ffmpeg and a graphics adapter. The scores go to a JSON file next to the video.
"""

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rendercanvas.offscreen import RenderCanvas

from autotrack import viewer as module
from autotrack.city import CHALLENGES

FPS = 30


def nearest_track(snapshot, drone: int) -> int | None:
    """Track ids differ between versions, the simulated drones do not."""
    if drone not in snapshot.drones or not snapshot.tracks:
        return None
    place = snapshot.drones[drone][0][-1]
    gaps = {id: np.linalg.norm(t.position - place) for id, t in snapshot.tracks.items()}
    best = min(gaps, key=gaps.get)
    return best if gaps[best] < 30 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("challenge", nargs="?", default="fast", choices=CHALLENGES)
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--seconds", type=float, default=70)
    parser.add_argument("--drone", type=int, default=1, help="simulated drone whose track the second half follows")
    parser.add_argument("--placed", action="store_true", help="put the dishes where they see the most, not at the corners")
    args = parser.parse_args()

    clock = 0.0
    module.time = SimpleNamespace(perf_counter=lambda: clock)  # one video frame per drawn frame, however long it takes
    viewer = module.Viewer(RenderCanvas(size=(1920, 1080)), args.seed, replace(CHALLENGES[args.challenge], placed=args.placed))
    viewer._look(None)
    viewer.show["Predictions"] = True
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE)
    try:
        for _ in range(round(args.seconds * FPS)):
            viewer.upcoming.result()
            clock += 1 / FPS
            if viewer.after.time > args.seconds / 2:
                track = nearest_track(viewer.after, args.drone)
                if track is not None and track != viewer.follow:
                    viewer._look(track)
            encoder.stdin.write(np.ascontiguousarray(viewer.canvas.draw()))
        scores = {**viewer.after.scores, "held": viewer.after.held, "lost": viewer.after.lost, "time": viewer.after.time}
    finally:
        viewer.close()
        encoder.stdin.close()
        failed = encoder.wait()
    if failed:
        raise SystemExit("ffmpeg could not write the video")
    args.out.with_suffix(".json").write_text(json.dumps(scores, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
