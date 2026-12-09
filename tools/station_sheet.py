"""Turn a recorded clip into a few pictures that show what the counter saw.

    python3 -m boxcounter --record              # pack 2-3 boxes, then Ctrl-C
    python3 tools/station_sheet.py data/recordings/clip_<date>_<time>.mp4

Replays the clip through the counter exactly as it ran live (same settings
from config/config.yaml) and writes contact sheets to data/sheets/:
sheet_01.jpg, sheet_02.jpg, ... Each tile is one moment: on the left the
camera picture with what the counter drew on it (packing zone, pad outlet,
the box with its pads and time, HAND during a reach), on the right what the
counter "sees" (white = box, orange = something new, red = movement). Under
each tile: the time and what the counter was doing.

The counter's decisions (box arrived, every pad, box counted) are printed and
saved to data/sheets/decisions.txt.

Where pads are counted at the machine, one more picture is written:
data/sheets/outlet_timeline.jpg — the whole clip on one line, left to right.
The coloured band is the stretch of paper between machine and box, frame by
frame (paper-coloured while a pad lies there, roller-coloured while it is
bare); under it, how much of the stretch is paper-coloured (white line,
the dashed line is the limit) and how much is moving (red). Green lines are
the pads counted, the blue bar says when a box stood at the station. The
bare moments are also listed, with their length, in decisions.txt.

The sheets are ordinary JPEG pictures: copy them to a PC/phone and send them
like a screenshot.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boxcounter.annotate import draw_station_overlay     # noqa: E402
from boxcounter.config import load_config                # noqa: E402
from boxcounter.station import StationMonitor, brown_mask  # noqa: E402

TILE_W, TILE_H = 320, 240
COLS, ROWS = 2, 6                  # 12 moments per sheet


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: List[str] = []
        self.t = 0.0

    def emit(self, record):
        self.lines.append(f"{self.t:7.2f}s  {record.getMessage()}")


class _Timeline:
    """Everything that happened on the stretch watched for pads, one pixel
    column per frame."""

    KYMO, PLOT, TEXT = 72, 56, 16

    def __init__(self, mon: StationMonitor, fps: float):
        self.fps = fps
        self.rect = mon.to_full(mon.mouth)
        # which way the pad runs: towards the box (as the counter has it)
        self.upright = mon._upright
        self.cols: List[np.ndarray] = []
        self.paper: List[float] = []
        self.bare: List[bool] = []
        self.moving: List[float] = []
        self.box: List[bool] = []

    def add(self, frame: np.ndarray, mon: StationMonitor) -> None:
        x, y, w, h = self.rect
        crop = frame[y:y + h, x:x + w]
        along = crop.mean(axis=1 if self.upright else 0).reshape(-1, 1, 3)
        self.cols.append(cv2.resize(along.astype(np.uint8), (1, self.KYMO),
                                    interpolation=cv2.INTER_AREA))
        self.paper.append(float(brown_mask(crop).mean()))
        # (bare as the counter itself judges it: no paper on the stretch,
        # or none on its end right at the machine)
        self.bare.append(bool(mon.learned and not mon._o_paper_now))
        self.moving.append(float(mon._o_recent[-1]) if mon._o_recent else 0.0)
        self.box.append(mon.present_session() is not None)

    def bare_moments(self) -> List[str]:
        """'12.40s  no paper for 0.63 s' for every time the stretch was bare."""
        out, start = [], None
        for i, bare in enumerate(self.bare + [False]):
            if bare and start is None:
                start = i
            elif not bare and start is not None:
                if i - start >= 2:
                    out.append(f"{start / self.fps:7.2f}s  no paper between machine and "
                               f"box for {(i - start) / self.fps:.2f} s")
                start = None
        return out

    def save(self, path: Path, pad_frames: List[int], per_row: int = 1500) -> None:
        n = len(self.cols)
        if n == 0:
            return
        rows = []
        for r0 in range(0, n, per_row):
            r1 = min(n, r0 + per_row)
            m = r1 - r0
            band = np.zeros((self.KYMO, per_row, 3), np.uint8)
            band[:, :m] = np.hstack(self.cols[r0:r1])
            plot = np.zeros((self.PLOT, per_row, 3), np.uint8)
            mid = self.PLOT - 1 - int(0.5 * (self.PLOT - 6))
            plot[mid, 0:m:6] = (120, 120, 120)                     # the limit: half paper
            for i in range(r0, r1):
                x = i - r0
                y = self.PLOT - 1 - int(min(1.0, 5 * self.moving[i]) * (self.PLOT - 6))
                plot[max(0, y - 1):y + 1, x] = (60, 60, 235)
                y = self.PLOT - 1 - int(min(1.0, self.paper[i]) * (self.PLOT - 6))
                plot[max(0, y - 1):y + 1, x] = (255, 255, 255)
                if self.box[i]:
                    plot[0:3, x] = (235, 140, 40)
            text = np.zeros((self.TEXT, per_row, 3), np.uint8)
            step = max(1, int(round(5 * self.fps)))
            for i in range(((r0 + step - 1) // step) * step, r1, step):
                cv2.putText(text, f"{i / self.fps:.0f}s", (i - r0 + 2, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
                text[0:4, i - r0] = (200, 200, 200)
            row = np.vstack([band, plot, text])
            for f in pad_frames:
                if r0 <= f < r1:
                    row[:self.KYMO + self.PLOT, f - r0] = (60, 220, 60)
            rows.append(row)
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", help="a video recorded with python3 -m boxcounter --record")
    ap.add_argument("--config", "-c", default="config/config.yaml")
    ap.add_argument("--every", type=float, default=1.0,
                    help="seconds between pictures (default 1.0)")
    ap.add_argument("--out", default=None, help="folder (default: data/sheets)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out or Path(cfg.output.data_dir) / "sheets")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("sheet_*.jpg")) + [out_dir / "outlet_timeline.jpg"]:
        if old.exists():                 # (the sheets of the clip before)
            old.unlink()

    cap = cv2.VideoCapture(args.clip)
    if not cap.isOpened():
        print(f"Cannot open {args.clip}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or float(cfg.camera.fps)

    collect = _Collect()
    st_log = logging.getLogger("boxcounter.station")
    st_log.setLevel(logging.INFO)
    st_log.addHandler(collect)
    st_log.propagate = False

    mon = None
    timeline: Optional[_Timeline] = None
    tiles: List[np.ndarray] = []
    sheets = 0
    total = 0
    next_t = 0.0
    i = 0

    def flush(final: bool = False) -> None:
        nonlocal sheets, tiles
        per = COLS * ROWS
        while len(tiles) >= per or (final and tiles):
            chunk, tiles = tiles[:per], tiles[per:]
            while len(chunk) < per:
                chunk.append(np.zeros_like(chunk[0]))
            rows = [np.hstack(chunk[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]
            sheets += 1
            cv2.imwrite(str(out_dir / f"sheet_{sheets:02d}.jpg"), np.vstack(rows),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        t = i / fps
        collect.t = t
        if mon is None:
            mon = StationMonitor(cfg.station, cfg.processing.roi, frame.shape[:2],
                                 debug=True)
        total += len(mon.update(frame, t))
        if (mon.outlet is not None and mon.pad_mode == "outlet"
                and cfg.station.count_pads):
            if timeline is None:
                timeline = _Timeline(mon, fps)
            timeline.add(frame, mon)
        if t + 1e-9 < next_t:
            continue
        next_t = t + args.every
        state = mon.state_text()
        view = draw_station_overlay(frame, mon.overlay(), total, fps, 0.0, state)
        dbg = mon.debug_view()
        if dbg is None:
            dbg = np.zeros_like(frame)
        left = cv2.resize(view, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        right = cv2.resize(dbg, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
        tile = np.hstack([left, right])
        caption = np.zeros((22, tile.shape[1], 3), np.uint8)
        text = f"{t:6.1f}s  " + state.replace("—", "-")
        cv2.putText(caption, text.encode("ascii", "replace").decode()[:95], (4, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(np.vstack([tile, caption]))
        flush()
    flush(final=True)
    cap.release()

    lines = list(collect.lines)
    if timeline is not None and mon is not None:
        t0 = mon._t0 or 0.0
        pads = [int(round((e.start + t0) * fps)) for e in mon.pad_events]
        timeline.save(out_dir / "outlet_timeline.jpg", pads)
        lines += ["", "The stretch between machine and box, over the whole clip:"]
        lines += timeline.bare_moments() or ["  it showed paper all the time"]
    text = "\n".join(lines)
    (out_dir / "decisions.txt").write_text(text + "\n")
    print(text)
    print(f"\nBoxes counted in this clip: {total}")
    print(f"{sheets} picture(s) in {out_dir}/ (sheet_01.jpg ...), "
          f"decisions in {out_dir}/decisions.txt")
    if timeline is not None:
        print(f"The paper at the machine over the whole clip: {out_dir}/outlet_timeline.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
