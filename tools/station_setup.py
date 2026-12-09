"""Set up the packing-station counter: three pictures, once per station.

    python3 tools/station_setup.py

1. With the packing spot EMPTY (the pad lying there as it comes out of the
   machine), it takes a picture of the spot.
2. With an EMPTY BOX standing on the spot, that same pad lying into it, it
   takes a second picture. Use a BIG box, clearly wider than the pad.
3. After that pad is pulled out and the next one has come, a third.

The setup measures the STATION, not the box: from the first two pictures,
where boxes stand; from the last two, the stretch of paper between the
machine and the box — paper lying on rollers, where a pad can be told from
no pad — which is where pads are counted. Afterwards boxes of every size
count with this one setup: big ones (also bigger than the picture) are
seen left and right of the pad, small ones that stand under the pad are
seen each time the pad is pulled out. It says what it found and offers to
save that to the config (a backup of the config is kept). Works on the Pi's
own screen or over SSH:
everything is shown as text. The pictures are also saved in data/ so they
can be looked at or sent along when asking for help.

Test it without a camera on a recorded video:

    python3 tools/station_setup.py --source data/recordings/clip.mp4 \\
        --empty-at 2.0 --box-at 12.0 --yes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boxcounter import asciiview                        # noqa: E402
from boxcounter.camera import create_source             # noqa: E402
from boxcounter.config import load_config               # noqa: E402
from boxcounter.configedit import apply_to_file         # noqa: E402
from boxcounter.station import (_WATCH_OTHER, brown_mask, foreground,   # noqa: E402
                                outlet_end, outlet_lane, outlet_windows, pad_target,
                                paper_look, same_pad)

_CSI = "\x1b["
_BOLD, _DIM, _RESET = f"{_CSI}1m", f"{_CSI}2m", f"{_CSI}0m"
_GREEN, _AMBER, _RED = f"{_CSI}32m", f"{_CSI}33m", f"{_CSI}31m"


def _h(text: str) -> None:
    print(f"\n{_BOLD}{text}{_RESET}")
    print(_DIM + "-" * min(72, max(20, len(text))) + _RESET)


def _ok(text: str) -> None:
    print(f"  {_GREEN}OK{_RESET}    {text}")


def _warn(text: str) -> None:
    print(f"  {_AMBER}NOTE{_RESET}  {text}")


def _bad(text: str) -> None:
    print(f"  {_RED}PROBLEM{_RESET} {text}")


class Grabber:
    """Frames from the camera, or from a video file at given times."""

    def __init__(self, cfg, source: Optional[str]):
        self.source = create_source(cfg.camera, source)
        self.is_video = source is not None
        self.fps = 30.0
        self.source.start()
        if self.is_video:
            cap = getattr(self.source, "cap", None)
            if cap is not None and cap.get(cv2.CAP_PROP_FPS) > 0:
                self.fps = cap.get(cv2.CAP_PROP_FPS)
        self._frame_no = 0

    def median(self, n: int, at_s: Optional[float] = None) -> Optional[np.ndarray]:
        """Median of n frames (a moving hand or flicker averages out)."""
        if self.is_video and at_s is not None:
            target = int(at_s * self.fps)
            while self._frame_no < target:
                if self.source.read() is None:
                    return None
                self._frame_no += 1
        frames: List[np.ndarray] = []
        while len(frames) < n:
            f = self.source.read()
            if f is None:
                break
            self._frame_no += 1
            frames.append(f)
            if not self.is_video:
                time.sleep(0.04)
        if not frames:
            return None
        return np.median(np.stack(frames), axis=0).astype(np.uint8)

    def stop(self) -> None:
        self.source.stop()


def analyse(empty: np.ndarray, box: np.ndarray, cfg) -> dict:
    """Find the box: what differs between the two pictures."""
    st = cfg.station
    fh, fw = empty.shape[:2]
    scale = min(1.0, st.work_width / float(fw))
    size = (max(32, int(round(fw * scale))), max(24, int(round(fh * scale))))
    e = cv2.GaussianBlur(cv2.resize(empty, size, interpolation=cv2.INTER_AREA), (3, 3), 0)
    b = cv2.GaussianBlur(cv2.resize(box, size, interpolation=cv2.INTER_AREA), (3, 3), 0)
    ww, wh = size
    rx, ry, rw, rh = cfg.processing.roi
    roi = np.zeros((wh, ww), bool)
    roi[int(ry * wh):int((ry + rh) * wh), int(rx * ww):int((rx + rw) * ww)] = True
    roi_area = float(np.count_nonzero(roi))

    _, fg = foreground(b, e.astype(np.float32), e, st.diff_threshold, st.suppress_shadows)
    fg &= roi
    m = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = {"found": False, "size": size, "roi_area": roi_area,
           "changed_frac": float(np.count_nonzero(fg)) / roi_area}
    if n <= 1:
        return out
    # The box: the biggest blob, preferring one near the middle of the view.
    best, best_score = 0, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = cents[i]
        off = ((cx / ww - 0.5) ** 2 + (cy / wh - 0.5) ** 2) ** 0.5
        score = area * (1.0 - min(0.8, off))
        if score > best_score:
            best, best_score = i, score
    comp = labels == best
    x, y, w, h = (int(v) for v in stats[best, :4])
    # The pad lying across the box can cut it in two as the camera sees it
    # (paper on cardboard hardly differs from paper on rollers): another
    # sizeable piece level with this one, with paper or cardboard in
    # between, is the other half of the same box.
    kraft = brown_mask(b)
    for i in range(1, n):
        if i == best:
            continue
        ix, iy, iw, ih = (int(v) for v in stats[i, :4])
        sizeable = stats[i, cv2.CC_STAT_AREA] >= 0.25 * stats[best, cv2.CC_STAT_AREA]
        level = min(y + h, iy + ih) - max(y, iy)
        upright = min(x + w, ix + iw) - max(x, ix)
        if level >= 0.5 * min(h, ih):                    # side by side
            g0, g1 = min(x + w, ix + iw), max(x, ix)
            between = kraft[max(y, iy):min(y + h, iy + ih), g0:g1]
            as_deep = level >= 0.5 * max(h, ih)
        elif upright >= 0.5 * min(w, iw):                # one above the other
            g0, g1 = min(y + h, iy + ih), max(y, iy)
            between = kraft[g0:g1, max(x, ix):min(x + w, ix + iw)]
            as_deep = upright >= 0.5 * max(w, iw)
        else:
            continue
        if sizeable:
            if between.size == 0 or between.mean() >= 0.6:
                comp |= labels == i
        elif (as_deep and g1 - g0 >= 8 and between.size and between.mean() >= 0.6
              and stats[i, cv2.CC_STAT_AREA] >= 20):
            # (The box stands off the middle: beyond the pad only a narrow
            # part of it shows. It is as deep as the rest of the box, and
            # the pad lies between the two.)
            comp |= labels == i
    ys_, xs_ = np.nonzero(comp)
    x, y = int(xs_.min()), int(ys_.min())
    w, h = int(xs_.max()) - x + 1, int(ys_.max()) - y + 1
    area = int(np.count_nonzero(comp))
    brown = float(np.count_nonzero(kraft[comp])) / max(1, area)
    edge = []
    x0, y0 = int(rx * ww), int(ry * wh)
    x1, y1 = int((rx + rw) * ww) - 1, int((ry + rh) * wh) - 1
    if x <= x0 + 1:
        edge.append("left")
    if x + w - 1 >= x1 - 1:
        edge.append("right")
    if y <= y0 + 1:
        edge.append("top")
    if y + h - 1 >= y1 - 1:
        edge.append("bottom")
    out.update({
        "found": True, "bbox": (x, y, w, h), "area_frac": area / roi_area,
        "brown_frac": brown, "edges": edge, "mask": comp,
        "box_frac_of_rect": area / float(max(1, w * h)),
    })
    return out


def find_outlet(box: np.ndarray, after: Optional[np.ndarray], cfg, res: dict,
                rank: int = 0) -> Optional[dict]:
    """The stretch of paper between the machine and the box: where the pad
    lies on rollers and rail, so that a pad can be told from no pad, and
    where no box ever stands. It is what is paper-coloured in the picture
    with the box (and in the one with the next pad), outside the box's
    outline and touching it — the biggest such piece (rank 1: the second
    biggest, ...). Returns {"zone": [x, y, w, h] fractions, ...}."""
    size = res["size"]
    ww, wh = size

    def small(img):
        return cv2.GaussianBlur(cv2.resize(img, size, interpolation=cv2.INTER_AREA), (3, 3), 0)

    paper = brown_mask(small(box))
    if after is not None:
        paper &= brown_mask(small(after))
    # (Only inside the region the counter looks at, like the box itself: of
    # a box wider than that region, the part outside it is cardboard
    # "outside the box's outline, touching it" too — and not the paper.)
    rx, ry, rw, rh = cfg.processing.roi
    region = np.zeros((wh, ww), bool)
    region[int(ry * wh):int((ry + rh) * wh), int(rx * ww):int((rx + rw) * ww)] = True
    paper &= region
    x, y, w, h = res["bbox"]
    gap = max(2, int(0.015 * max(ww, wh)))            # the box's rim and its shadow
    outside = paper.copy()
    outside[max(0, y - gap):y + h + gap, max(0, x - gap):x + w + gap] = False
    m = cv2.morphologyEx(outside.astype(np.uint8), cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    near = np.zeros((wh, ww), bool)
    near[max(0, y - 3 * gap):y + h + 3 * gap, max(0, x - 3 * gap):x + w + 3 * gap] = True
    pieces = sorted(((int(stats[i, cv2.CC_STAT_AREA]), -i) for i in range(1, n)
                     if (near & (labels == i)).any()), reverse=True)
    if rank >= len(pieces):
        return None
    best_area, best = pieces[rank][0], -pieces[rank][1]
    comp = labels == best
    sx, sy, sw, sh = (int(v) for v in stats[best, :4])
    # Its solid part: a thin paper-coloured line along the box's edge, or a
    # scrap sticking out, must not stretch the rectangle past the paper.
    sub = comp[sy:sy + sh, sx:sx + sw]
    cols = np.nonzero(sub.mean(axis=0) >= 0.5)[0]
    if cols.size:
        rows = np.nonzero(sub[:, cols.min():cols.max() + 1].mean(axis=1) >= 0.5)[0]
        if rows.size:
            sx, sw = sx + int(cols.min()), int(cols.max() - cols.min() + 1)
            sy, sh = sy + int(rows.min()), int(rows.max() - rows.min() + 1)
    return {"zone": [round(sx / ww, 3), round(sy / wh, 3),
                     round(sw / ww, 3), round(sh / wh, 3)],
            "frac": best_area / float(ww * wh), "px": (sw, sh), "mask": comp}


def propose(res: dict, cfg) -> dict:
    """Config values from the box alone (used as they are where the paper
    between machine and box cannot be seen; otherwise add_outlet replaces
    zone and box sizes by values for the whole station)."""
    ww, wh = res["size"]
    x, y, w, h = res["bbox"]
    # The zone is where boxes are looked for: the box's own outline plus room
    # for it to be put down a bit off the mark. What is outside is ignored.
    mx, my = 0.35 * w, 0.35 * h
    zx0, zy0 = max(0.0, (x - mx) / ww), max(0.0, (y - my) / wh)
    zx1, zy1 = min(1.0, (x + w + mx) / ww), min(1.0, (y + h + my) / wh)
    frac = res["area_frac"]
    min_frac = round(max(0.02, 0.45 * frac), 3)
    max_frac = round(min(0.98, max(0.5, 2.5 * frac)), 3)
    if max_frac <= min_frac:
        max_frac = min(1.0, min_frac + 0.1)
    return {
        "counting.mode": "station",
        "station.zone": [round(zx0, 3), round(zy0, 3),
                         round(zx1 - zx0, 3), round(zy1 - zy0, 3)],
        "station.min_box_frac": min_frac,
        "station.max_box_frac": max_frac,
        "station.box_color": "brown" if res["brown_frac"] >= 0.5 else "any",
    }


MAX_HIDDEN = 0.5       # an outlet zone hiding more of the box than this is not saved


def box_side(zone: List[float], res: dict) -> List[float]:
    """Where the box is, seen from the stretch of paper (a point, fractions
    of the picture): straight on from the stretch, on the side the box's
    outline lies on. (Not the middle of that outline: with a wide box and
    the pad coming out into one end of it, the middle lies more to the side
    than ahead, and the pad would be taken to run sideways.)"""
    ww, wh = res["size"]
    bx, by, bw, bh = res["bbox"]
    sx, sy, sw, sh = zone[0] * ww, zone[1] * wh, zone[2] * ww, zone[3] * wh
    # (the stretch was found outside the outline: the box is on one side of it)
    gaps = {"above": sy - (by + bh), "below": by - (sy + sh),
            "left": sx - (bx + bw), "right": bx - (sx + sw)}
    side = max(gaps, key=lambda k: gaps[k])
    if side in ("above", "below"):
        return [round((sx + sw / 2.0) / ww, 3), round((by + bh / 2.0) / wh, 3)]
    return [round((bx + bw / 2.0) / ww, 3), round((sy + sh / 2.0) / wh, 3)]


def pad_goes_on(zone: List[float], res: dict, empty: np.ndarray, toward) -> bool:
    """Does the pad go on from this piece of paper towards the box? In the
    picture of the EMPTY spot the pad lies there on the rollers: the first
    part of its lane beyond the piece is paper. (Another box standing next
    to the box of the setup is paper-coloured and touches its outline too —
    but towards the box of the setup there are bare rollers in that
    picture.)"""
    ww, wh = res["size"]
    lx, ly, lw, lh = outlet_lane(zone, ww, wh, toward)
    (ox, oy, ow, oh), _, _ = outlet_windows(zone, ww, wh, toward)
    depth = max(4, int(0.05 * max(ww, wh)))
    first = np.zeros((wh, ww), bool)
    first[max(0, ly):ly + lh, max(0, lx):lx + lw] = True
    nearby = np.zeros((wh, ww), bool)
    nearby[max(0, oy - depth):oy + oh + depth, max(0, ox - depth):ox + ow + depth] = True
    first &= nearby
    n = int(np.count_nonzero(first))
    small = cv2.GaussianBlur(cv2.resize(empty, (ww, wh), interpolation=cv2.INTER_AREA),
                             (3, 3), 0)
    return n > 0 and np.count_nonzero(brown_mask(small) & first) >= 0.5 * n


def _towards(packing_zone: Optional[List[float]], toward) -> Optional[Tuple[float, float]]:
    if toward is not None:
        return float(toward[0]), float(toward[1])
    if packing_zone is None:
        return None
    px, py, pw, ph = packing_zone
    return px + pw / 2.0, py + ph / 2.0


def box_hidden_by(zone: List[float], res: dict,
                  packing_zone: Optional[List[float]] = None, toward=None) -> float:
    """How much of the box, as found in step 2, the counter will not look at:
    what lies on the stretch between machine and box and — where it is known
    which way the pad runs (toward, or the middle of the packing zone) — in
    the pad's lane through the box."""
    ww, wh = res["size"]
    zx, zy, zw, zh = zone
    x0, y0 = int(zx * ww), int(zy * wh)
    x1, y1 = int((zx + zw) * ww), int((zy + zh) * wh)
    mask = res["mask"]
    total = max(1, int(np.count_nonzero(mask)))
    out = np.zeros(mask.shape, bool)
    out[y0:y1, x0:x1] = True
    target = _towards(packing_zone, toward)
    if target is not None:
        lx, ly, lw, lh = outlet_lane(zone, ww, wh, target)
        out[max(0, ly):ly + lh, max(0, lx):lx + lw] = True
    return float(np.count_nonzero(mask & out)) / total


MIN_BOX = 0.06         # a box found beside the pad is at least this much of the picture
SMALL_BOX = 0.08       # a box showing less than this beside the pad is no good for the setup


def station_zone(zone: List[float], packing_zone: Optional[List[float]], roi: List[float],
                 toward=None) -> List[float]:
    """Where boxes of any size can stand: everything on the box's side of
    the machine, across the whole picture — from the machine's end of the
    stretch of paper to the picture edge the pad points at (toward: where
    the box is, else the middle of the packing zone)."""
    ox, oy, ow, oh = zone
    rx, ry, rw, rh = roi
    tx, ty = _towards(packing_zone, toward)
    cx, cy = ox + ow / 2.0, oy + oh / 2.0
    x0, y0, x1, y1 = rx, ry, rx + rw, ry + rh
    if abs(ty - cy) >= abs(tx - cx):            # the pad runs up/down the picture
        if ty < cy:
            y1 = min(y1, oy + oh)
        else:
            y0 = max(y0, oy)
    elif tx < cx:
        x1 = min(x1, ox + ow)
    else:
        x0 = max(x0, ox)
    # (each edge rounded by itself: position and size rounded separately
    # can add up to a hair more than the whole picture)
    x0, y0 = round(x0, 3), round(y0, 3)
    x1, y1 = min(1.0, round(x1, 3)), min(1.0, round(y1, 3))
    return [x0, y0, round(max(0.0, x1 - x0), 3), round(max(0.0, y1 - y0), 3)]


def pad_beside_lane(zone: List[float], packing_zone: Optional[List[float]], res: dict,
                    pictures, toward=None) -> float:
    """How much of the picture a pad lying at the spot shows BESIDE its lane
    (the lane is the middle of the paper; a pad is wider, and lies a little
    differently every time). A box found beside the pad must be clearly
    bigger than that, or a pad on the empty rollers would pass for one."""
    ww, wh = res["size"]
    toward = _towards(packing_zone, toward)
    lx, ly, lw, lh = outlet_lane(zone, ww, wh, toward)
    bx, by, bw, bh = outlet_lane(zone, ww, wh, toward, share=1.6)
    beside = np.zeros((wh, ww), bool)
    beside[max(0, by):by + bh, max(0, bx):bx + bw] = True
    beside[max(0, ly):ly + lh, max(0, lx):lx + lw] = False
    worst = 0
    for img in pictures:
        if img is None:
            continue
        small = cv2.GaussianBlur(cv2.resize(img, (ww, wh), interpolation=cv2.INTER_AREA),
                                 (3, 3), 0)
        worst = max(worst, int(np.count_nonzero(brown_mask(small) & beside)))
    return worst / float(res["roi_area"])


def add_outlet(updates: dict, out: dict, res: dict, empty: Optional[np.ndarray] = None,
               roi: Optional[List[float]] = None) -> float:
    """Save the outlet zone unless it would hide most of the box. With it
    saved, the settings are those of the STATION, not of the box shown:
    boxes are looked for on the whole box side of the machine, and they may
    be of any size — from one that fills the picture down to the smallest
    that can still be told from a pad lying beside its lane. (Smaller ones
    stand under the pad and are found when the pad is pulled out.)
    empty: the picture of the empty spot with the pad lying there.
    Returns the part of the box the pad's lane hides."""
    # (where the box stands, seen from the stretch: the pad runs towards it)
    toward = box_side(out["zone"], res)
    hidden = box_hidden_by(out["zone"], res, toward=toward)
    if hidden > MAX_HIDDEN:
        return hidden
    updates["station.outlet_zone"] = out["zone"]
    updates["station.outlet_toward"] = toward
    updates["station.zone"] = station_zone(out["zone"], None, roi or [0.0, 0.0, 1.0, 1.0],
                                           toward)
    pad = (pad_beside_lane(out["zone"], None, res, [empty], toward)
           if empty is not None else 0.0)
    updates["station.min_box_frac"] = round(max(MIN_BOX, 1.5 * pad), 3)
    updates["station.max_box_frac"] = 0.98
    return hidden


def check_outlet(box: np.ndarray, after: np.ndarray, zone: List[float],
                 packing_zone: List[float], res: dict,
                 toward: Optional[List[float]] = None) -> dict:
    """Can pads be counted at the machine? The counter's own two tests, run
    on the pictures of step 2 (old pad) and step 3 (next pad): it must see
    paper on the stretch between machine and box in both, and it should
    tell the two pads apart."""
    ww, wh = res["size"]
    fh, fw = box.shape[:2]
    sx, sy = fw / float(ww), fh / float(wh)
    # (the same windows as the counter will use)
    target = pad_target(packing_zone, zone, toward)
    _, watch, mouth = outlet_windows(zone, ww, wh, target)
    end = outlet_end(zone, ww, wh, target)

    def full(r):
        return (int(round(r[0] * sx)), int(round(r[1] * sy)),
                int(round(r[2] * sx)), int(round(r[3] * sy)))

    out, patches = {}, []
    for name, img in (("before", box), ("after", after)):
        small = cv2.GaussianBlur(cv2.resize(img, (ww, wh), interpolation=cv2.INTER_AREA),
                                 (3, 3), 0)
        mx, my, mw, mh = mouth
        ex, ey, ew, eh = end
        # (paper on the whole stretch, and on its end right at the machine)
        out["paper_" + name] = (paper_look(small[my:my + mh, mx:mx + mw])
                                and paper_look(small[ey:ey + eh, ex:ex + ew]))
        fx, fy, fw_, fh_ = full(watch)
        patches.append(cv2.GaussianBlur(
            cv2.cvtColor(img[fy:fy + fh_, fx:fx + fw_], cv2.COLOR_BGR2GRAY), (3, 3), 0))
    out["match"] = same_pad(patches[0], patches[1])
    out["paper"] = bool(out["paper_before"] and out["paper_after"])
    out["tells_apart"] = bool(out["match"] <= _WATCH_OTHER)
    out["ok"] = out["paper"]
    return out


def measure(empty: np.ndarray, box: np.ndarray, after: Optional[np.ndarray], cfg
            ) -> Tuple[dict, Optional[dict], dict]:
    """From the three pictures to the settings: (what analyse() found, the
    settings to save or None, what happened). Everything the tool decides is
    decided here, so that it can be tested without a camera.

    What happened: "refused" ("" | "no box" | "hardly shows"), "stretch"
    (the stretch of paper was found: pads are counted at the machine and
    the settings are those of the station), "why" (why not: "no paper" |
    "over the box" | "check failed" | ""), "out" (find_outlet's result),
    "goes_on" (the first picture shows the pad going on from that stretch
    towards the box), "check" (check_outlet's), "hidden" (how much of the
    box the pad hides)."""
    res = analyse(empty, box, cfg)
    facts = {"refused": "", "stretch": False, "why": "", "out": None,
             "goes_on": False, "check": None, "hidden": 0.0}
    if not res["found"] or res["area_frac"] < 0.01:
        facts["refused"] = "no box"
        return res, None, facts
    updates = propose(res, cfg)
    base = dict(updates)
    # Pads: at the machine if the camera sees the paper where it comes out,
    # otherwise per reach into the box. (Always written, so an outlet
    # measured for an earlier camera position does not linger.)
    updates["station.outlet_zone"] = []
    updates["station.outlet_toward"] = []
    updates["station.pad_method"] = "auto"
    def usable(found) -> bool:
        return found is not None and found["frac"] >= 0.004 and min(found["px"]) >= 8

    out = find_outlet(box, after, cfg, res)
    # Not everything paper-coloured that touches the box is the paper:
    # another box standing next to it is, too. Of the biggest pieces, the
    # first one the pad goes on from towards the box; if that shows for
    # none of them, the biggest, as it is.
    for rank in range(4):
        piece = find_outlet(box, after, cfg, res, rank)
        if piece is None:
            break
        if usable(piece) and pad_goes_on(piece["zone"], res, empty,
                                         box_side(piece["zone"], res)):
            out, facts["goes_on"] = piece, True
            break
    facts["out"] = out
    if not usable(out):
        facts["why"] = "no paper"
        if after is not None and usable(find_outlet(box, None, cfg, res)):
            # Paper lay there in the second picture and does not in the
            # third: the next pad was not out yet when it was taken.
            facts["why"] = "check failed"
    else:
        facts["hidden"] = add_outlet(updates, out, res, empty, cfg.processing.roi)
        if not updates["station.outlet_zone"]:
            facts["why"] = "over the box"
        elif after is not None:
            facts["check"] = check_outlet(box, after, out["zone"], updates["station.zone"],
                                          res, updates["station.outlet_toward"])
            if not facts["check"]["paper"]:
                facts["why"] = "check failed"
    facts["stretch"] = not facts["why"]
    if res["area_frac"] < SMALL_BOX and (out is not None or facts["why"] != "no paper"):
        # Paper at the box (if only a strip of it), and little of the box
        # showing: it stands under the pad, peeping out beside it. Whatever
        # became of the stretch, the settings of that sliver are no good to
        # anyone.
        facts["refused"] = "hardly shows"
        return res, None, facts
    if not facts["stretch"]:
        # Without the stretch the pad's lane is not known, and nothing can
        # be told apart from a pad lying there but a box of about the size
        # shown: the settings are those of that box.
        updates.update(base)
        updates["station.outlet_zone"] = []
        updates["station.outlet_toward"] = []
    return res, updates, facts


def save_pictures(out_dir: Path, empty, box, res, updates) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "setup_empty.jpg"), empty)
    cv2.imwrite(str(out_dir / "setup_box.jpg"), box)
    img = box.copy()
    fh, fw = img.shape[:2]
    if res.get("found"):
        ww, wh = res["size"]
        sx, sy = fw / float(ww), fh / float(wh)
        mask = cv2.resize(res["mask"].astype(np.uint8) * 255, (fw, fh),
                          interpolation=cv2.INTER_NEAREST)
        tint = img.copy()
        tint[mask > 0] = (60, 200, 60)
        img = cv2.addWeighted(img, 0.6, tint, 0.4, 0)
        zx, zy, zw, zh = updates["station.zone"]
        cv2.rectangle(img, (int(zx * fw), int(zy * fh)),
                      (int((zx + zw) * fw) - 1, int((zy + zh) * fh) - 1), (170, 180, 70), 2)
        cv2.putText(img, "PACKING ZONE (boxes are looked for in here)",
                    (int(zx * fw) + 4, int(zy * fh) + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (170, 180, 70), 1, cv2.LINE_AA)
        if updates.get("station.outlet_zone"):
            ox, oy, ow, oh = updates["station.outlet_zone"]
            cv2.rectangle(img, (int(ox * fw), int(oy * fh)),
                          (int((ox + ow) * fw) - 1, int((oy + oh) * fh) - 1), (60, 200, 240), 2)
            cv2.putText(img, "PAD OUTLET", (int(ox * fw) + 4, int((oy + oh) * fh) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 200, 240), 1, cv2.LINE_AA)
    path = out_dir / "setup_result.jpg"
    cv2.imwrite(str(path), img)
    return path


def show_ascii(res: dict, frame_shape, updates: Optional[dict]) -> None:
    fh, fw = frame_shape[:2]
    cols, rows = asciiview.grid_size()
    mask = cv2.resize(res["mask"].astype(np.uint8) * 255, (fw, fh),
                      interpolation=cv2.INTER_NEAREST)
    zone_px = None
    if updates:
        zx, zy, zw, zh = updates["station.zone"]
        zone_px = (int(zx * fw), int(zy * fh), int(zw * fw), int(zh * fh))
    ww, wh = res["size"]
    x, y, w, h = res["bbox"]
    sx, sy = fw / float(ww), fh / float(wh)
    box = (int(x * sx), int(y * sy), int(w * sx), int(h * sy))
    for line in asciiview.render(mask, (fh, fw), cols, rows, zone_px=zone_px,
                                 boxes=[box]):
        print("  " + line)
    print(f"  {_DIM}@#: the box   |-|: its outline   :.: the packing zone{_RESET}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", "-c", default="config/config.yaml")
    ap.add_argument("--source", help="use a video file instead of the camera")
    ap.add_argument("--empty-at", type=float, default=None,
                    help="with --source: seconds into the video of the empty spot")
    ap.add_argument("--box-at", type=float, default=None,
                    help="with --source: seconds into the video of the box")
    ap.add_argument("--outlet-at", type=float, default=None,
                    help="with --source: seconds into the video after a new pad "
                         "has come out (step 3); omit to skip step 3")
    ap.add_argument("--frames", type=int, default=20,
                    help="frames averaged per picture (default 20)")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="do not ask; save the result")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    interactive = not args.yes and sys.stdin.isatty()

    def ask(prompt: str) -> None:
        if interactive:
            input(f"\n  {_BOLD}{prompt}{_RESET} ")

    _h("Packing-station setup")
    print("  Three pictures: the empty packing spot with the pad lying there,\n"
          "  an empty box on it, and the box with the next pad.\n"
          "  Stop the counter first if it is running (the camera can only be\n"
          "  used by one program):  sudo systemctl stop boxcounter")
    try:
        grab = Grabber(cfg, args.source)
    except Exception as exc:
        _bad(f"could not open the camera ({exc}).")
        print("  Is the counter still running? Only one program can use the\n"
              "  camera: stop it (Ctrl-C in its window, or\n"
              "  sudo systemctl stop boxcounter) and run the setup again.")
        return 1
    try:
        _h("Step 1 of 3 — the EMPTY spot")
        print("  Clear the rollers in front of the machine: no box, no hands —\n"
              "  and no other box waiting next to the spot, in any of the three\n"
              "  pictures. Leave the pad lying there as it comes out of the\n"
              "  machine — and keep that same pad for step 2.")
        ask("Press Enter when the spot is empty...")
        print("  Taking the picture — keep your hands out of view...")
        empty = grab.median(args.frames, args.empty_at)
        if empty is None:
            _bad("no picture from the camera.")
            return 1
        _ok("got it")

        _h("Step 2 of 3 — an EMPTY BOX on the spot")
        print("  Put an empty box exactly where it stands while it is packed,\n"
              "  flaps the way they normally are, the SAME pad lying into it the\n"
              "  way it does when you pack. Then step back.\n"
              "  Take a BIG box for this, clearly wider than the pad. The setup\n"
              "  measures the station, not the box: afterwards boxes of every\n"
              "  size count, also small ones that stand under the pad.")
        ask("Press Enter when the box is in place and your hands are away...")
        print("  Taking the picture...")
        box = grab.median(args.frames, args.box_at)
        if box is None:
            _bad("no picture from the camera.")
            return 1
        _ok("got it")

        outlet_img = None
        _h("Step 3 of 3 — the next pad")
        print("  Leave the box where it is. Pull the pad out of the machine and\n"
              "  put it ASIDE (not in the box, not on the rollers), and let the\n"
              "  machine push out the next one. Then step back.")
        if interactive:
            ans = input(f"\n  {_BOLD}Press Enter when the new pad lies still "
                        f"(or type s and Enter to skip)...{_RESET} ").strip().lower()
            if ans != "s":
                print("  Taking the picture...")
                outlet_img = grab.median(args.frames)
        elif args.outlet_at is not None:
            outlet_img = grab.median(args.frames, args.outlet_at)
        if outlet_img is not None:
            _ok("got it")
        else:
            print("  skipped")
    finally:
        grab.stop()

    res, updates, facts = measure(empty, box, outlet_img, cfg)
    out_dir = Path(cfg.output.data_dir)
    if outlet_img is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "setup_outlet.jpg"), outlet_img)
    _h("What the camera sees")
    if facts["refused"] == "no box":
        save_pictures(out_dir, empty, box, res, {"station.zone": [0, 0, 1, 1]})
        _bad("I can't see a box: the two pictures look the same.")
        print("  - Is the camera pointing at the packing spot?\n"
              "  - Was the box really on the spot for the second picture?\n"
              "  - Was it a small box, standing UNDER the pad? Then the camera\n"
              "    cannot see it. Do the setup with a big box, clearly wider\n"
              "    than the pad; small boxes will count afterwards.\n"
              f"  - Pictures saved in {out_dir}/ (setup_empty.jpg, setup_box.jpg).")
        return 1
    if facts["refused"] == "hardly shows":
        save_pictures(out_dir, empty, box, res, {"station.zone": [0, 0, 1, 1]})
        _bad(f"the box hardly shows: only {res['area_frac']:.0%} of the picture.")
        print("  Most of it is probably under the pad. Do the setup again with a\n"
              "  BIG box, clearly wider than the pad. The setup measures the\n"
              "  station, not the box: afterwards boxes of every size count —\n"
              "  small ones that stand under the pad too.\n"
              f"  Pictures saved in {out_dir}/ (setup_empty.jpg, setup_box.jpg).")
        return 1

    frac = res["area_frac"]
    stretch = facts["stretch"]
    show_ascii(res, box.shape, updates)
    print()
    _ok(f"box found: it fills {frac:.0%} of the picture")
    if not stretch and frac < 0.04:
        _warn("that is small — the camera may be too far away to see pads go in.\n"
              "        Lower the camera or zoom in if you can.")
    if res["edges"] and stretch:
        _ok(f"it runs out of the picture at the {' and '.join(res['edges'])} edge: that is\n"
            "        fine, boxes may be bigger than the picture")
    elif res["edges"]:
        _warn(f"the box touches the {' and '.join(res['edges'])} edge of the picture.\n"
              "        It still counts, but turn or raise the camera so the whole\n"
              "        box (with its flaps) is in view if you can.")
    else:
        _ok("the whole box is in view")
    if frac > 0.85 and not stretch:
        _warn("the box fills almost the whole picture — raise the camera a little\n"
              "        so there is a margin of rollers around the box.")
    if updates["station.box_color"] == "brown":
        _ok(f"cardboard colour recognised ({res['brown_frac']:.0%} of the box)")
    else:
        _warn(f"only {res['brown_frac']:.0%} of the box looks cardboard-brown to the "
              "camera, so\n        colour will not be used to tell boxes from other "
              "things (box_color: any).")
    if res["changed_frac"] > 2.5 * frac + 0.05:
        _warn("other parts of the picture changed too between the two pictures\n"
              "        (someone walking by, lights). If the result looks wrong,\n"
              "        run the setup again.")

    # Pads: at the machine if the camera sees the paper where it comes out,
    # otherwise per reach into the box.
    if facts["why"] == "no paper":
        _warn("I cannot see paper between the machine and the box. To count pads\n"
              "        at the machine, the camera must see the pad where it comes\n"
              "        out, with some rollers between the machine and the box (a\n"
              "        hand's width at least: not the box right against the machine).\n"
              "        Pads will be counted per reach into the box (less exact).")
    elif facts["why"] == "over the box":
        _warn("the paper found lies over the box, not between the machine and\n"
              "        the box. Put the box so that the pad comes out into its\n"
              "        MIDDLE — cardboard showing on both sides of the pad — with no\n"
              "        other box next to it, and run the setup again.\n"
              "        Pads will be counted per reach into the box for now.")
    elif facts["why"] == "check failed":
        _warn("the stretch between machine and box does not show paper in both\n"
              "        pictures — was the next pad out when you pressed Enter? Run\n"
              "        the setup again to retry. Pads will be counted per reach for now.")
    else:
        _ok(f"paper found between the machine and the box ({facts['out']['frac']:.0%} of the "
            "picture):\n        that stretch is watched for pads coming out")
        if cfg.station.count_pads:
            _ok("pads will be counted at the machine: every pad pulled out counts once")
        else:
            _warn("pads are not counted: station.count_pads is off in the config")
        if not facts["goes_on"]:
            _warn("the first picture does not show the pad going on from that\n"
                  "        stretch towards the box. If pads are not counted right\n"
                  "        afterwards, run the setup again: the pad lying over the\n"
                  "        empty rollers in step 1, the box of step 2 with the pad\n"
                  "        coming out into its middle, no other box next to it.")
        if facts["check"] is not None and not facts["check"]["tells_apart"]:
            print("        (The two pads look alike to the camera there. That is\n"
                  "        fine as long as the rollers show for a moment between\n"
                  "        one pad and the next.)")
    if not stretch:
        _warn("without that stretch the settings are those of THIS box: only boxes\n"
              f"        of about its size will count ({updates['station.min_box_frac']:.0%} to "
              f"{updates['station.max_box_frac']:.0%} of the picture), and\n"
              "        none that stands under the pad.")

    picture = save_pictures(out_dir, empty, box, res, updates)
    print(f"\n  Pictures saved: {picture} (the box in green, the packing zone\n"
          f"  and the pad outlet as rectangles), setup_empty.jpg, setup_box.jpg")

    _h("Settings for this station")
    for key, value in updates.items():
        print(f"  {key:<24} {value}")
    if stretch:
        under = ("stands under the pad and is found each time the pad is\n   pulled out"
                 if cfg.station.boxes_under_pad and cfg.station.count_pads else
                 "stands under the pad and is not counted\n   (station.boxes_under_pad "
                 "or count_pads is off in the config)")
        print(f"  {_DIM}(one setup for boxes of every size: a box is found beside the pad\n"
              f"   if at least {updates['station.min_box_frac']:.0%} of the picture shows of it there; a smaller\n"
              f"   one {under}){_RESET}")
    else:
        print(f"  {_DIM}(min/max box size are fractions of the picture; smaller boxes\n"
              f"   down to {updates['station.min_box_frac']:.0%} of the picture still count){_RESET}")

    if interactive:
        answer = input(f"\n  {_BOLD}Save these to {cfg_path}? [Y/n]{_RESET} ").strip().lower()
        if answer not in ("", "y", "yes"):
            print("  Not saved.")
            return 0
    backup, changes = apply_to_file(cfg_path, updates, add=True)
    try:
        load_config(cfg_path)
    except Exception as exc:                      # never leave a broken config
        backup_text = backup.read_text()
        cfg_path.write_text(backup_text)
        _bad(f"the new settings did not validate ({exc}); config restored.")
        return 1
    _ok(f"saved to {cfg_path} (previous version kept as {backup.name})")
    for c in changes:
        print(f"        {c}")
    _h("Next")
    print("  Start the counter and pack a box (if it runs as a service:\n"
          "  sudo systemctl start boxcounter):\n\n"
          "      python3 -m boxcounter\n\n"
          "  The line starting with 'now:' says what it sees: 'waiting for a\n"
          "  box', 'box at the station: 2 pads, 14 s', and the line 'last:' says\n"
          "  what it decided last ('a pad was taken from the machine').\n"
          "  If something is off:  python3 tools/station_report.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
