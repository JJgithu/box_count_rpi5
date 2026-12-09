"""Synthetic packing station modelled on the real one (Storopack PAPERplus
over a roller conveyor), laid out as the camera on the arm above the machine
really sees it:

    top of the picture     the box, its far side cut off by the picture edge;
                           the packer stands beyond it and reaches in from
                           the top
    middle                 rollers (upright bars), the blue rail
    bottom                 the top of the paper machine; the pad comes out
                           from under its edge

- The pad is a long strip of kraft paper, nearly a third of the picture
  wide. It runs from the machine UP across the rail and the rollers, over
  the near wall of the box and far into the box: from the camera it hides
  about half of the box, and paper on cardboard hardly differs in colour.
- Between the machine and the box the pad lies on grey rollers and the blue
  rail: that stretch is where a pad can be told from no pad.
- The packer grabs the end lying in the box, pulls the whole pad out of the
  machine and stuffs it down. A moment later the machine pushes out the next
  one, which slides up across the rollers into the box by itself, over the
  paper already in there.
- A box sliding in or out drags the free end of the pad sideways; near the
  machine the paper hardly moves.

- Boxes come in every size. A big one runs out of the picture at the top (or
  on three sides); the pad lies into it and hides the middle of it. A small
  one stands on the rollers in full view — and UNDER the pad: the pad is
  wider than the box and longer, so that as long as a pad lies there the
  camera hardly sees the box at all. It shows only while the pad is pulled
  out, until the machine has pushed out the next one.

    python3 tools/make_real_station_video.py --out data/real_test.mp4 --pads 3 2 4

Prints the ground truth (boxes, pads per box, pack seconds per box) and
writes the three setup pictures next to the video (empty spot, empty box,
box with the next pad), as tools/station_setup.py would take them.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_station_video import _ease, _pad_texture, _paste  # noqa: E402

W, H = 640, 480
OUTLET_X, OUTLET_Y = 352, 352        # the pad comes out from under the machine's edge
ROLLER_BOTTOM = 298
RAIL = (298, 322)
MACHINE_TOP = 338
BOX_TOP = -24                        # the far side of the box is out of the picture
KRAFT = np.array([1.0, 0.94, 0.80], np.float32)   # paper as this camera shows it


def _background(rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((H, W, 3), np.float32)
    img[:] = (150, 149, 125)                               # concrete floor
    blotch = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 30)
    img += (blotch * 50)[..., None]
    # rollers: upright metal bars, floor seen in the gaps, darker to the right
    img[0:ROLLER_BOTTOM] = (44, 46, 42)
    pitch, width = 44, 30
    for x0 in range(-8, W, pitch):
        for dx in range(width):
            x = x0 + dx
            if 0 <= x < W:
                shade = 78 + 112 * np.sin(np.pi * (dx + 0.5) / width)
                img[0:ROLLER_BOTTOM, x] = (shade + 2, shade, shade - 14)
    fall = 1.0 - 0.35 * np.clip((np.arange(W) - 330) / 310.0, 0.0, 1.0)
    img[0:ROLLER_BOTTOM] *= fall[None, :, None]
    img[RAIL[0]:RAIL[1]] = (109, 47, 16)                    # blue rail
    # the machine: light housing, the slot the paper comes out of, its logo
    poly = np.array([(196, MACHINE_TOP), (468, MACHINE_TOP), (548, H), (118, H)], np.int32)
    cv2.fillConvexPoly(img, poly, (202, 182, 160))
    cv2.rectangle(img, (244, MACHINE_TOP), (460, MACHINE_TOP + 18), (112, 104, 96), -1)
    for i, x in enumerate(range(270, 430, 20)):
        cv2.rectangle(img, (x, 430), (x + 12, 452), (58, 50, 44), -1)
    cv2.rectangle(img, (292, 396), (352, 404), (150, 70, 30), -1)
    img += rng.normal(0, 3, (H, W, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def _hang_texture(w: int, h: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """A pad as it lies from the machine into the box. Row h-1 is at the
    outlet, row 0 is its free end: full width where it leaves the machine,
    narrower and ragged at the end."""
    tex, mask = _pad_texture(w, h, rng)
    tex = np.clip(tex.astype(np.float32) * KRAFT, 0, 255).astype(np.uint8)
    body = np.zeros_like(mask)
    body[int(0.30 * h):, int(0.04 * w):int(0.96 * w)] = True
    body[int(0.08 * h):int(0.30 * h), int(0.12 * w):int(0.88 * w)] = True
    return tex, mask | body


def _blob_texture(w: int, h: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    tex, mask = _pad_texture(w, h, rng)
    return np.clip(tex.astype(np.float32) * KRAFT, 0, 255).astype(np.uint8), mask


def _draw_box(frame: np.ndarray, x: int, bw: int, bh: int, color, contents,
              y: int = BOX_TOP) -> None:
    """Open box from above, body's left edge at x, far edge at y; flaps
    folded down."""
    b, g, r = color
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (b, g, r), -1)
    rim = 9
    inner = (max(0, b - 40), max(0, g - 50), max(0, r - 58))        # shaded walls
    cv2.rectangle(frame, (x + rim, y + rim), (x + bw - rim, y + bh - rim), inner, -1)
    floor = (max(0, b - 22), max(0, g - 28), max(0, r - 32))
    wall = 26 if min(bw, bh) >= 160 else max(6, int(0.16 * min(bw, bh)))
    cv2.rectangle(frame, (x + rim + wall, y + rim + wall),
                  (x + bw - rim - wall, y + bh - rim - wall + 6), floor, -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (b + 12, g + 14, r + 14), 2)
    for (tex, mask, px, py) in contents:
        _paste(frame, tex, mask, x + px, y + py)


def _draw_hang(frame: np.ndarray, hang: dict) -> None:
    tex, mask = hang["tex"], hang["mask"]
    full, w = mask.shape
    L = int(min(full, hang["len"]))
    if L <= 0:
        return
    # What has come out so far: the free end (row 0) leads, the last row
    # shown is at the outlet — or, while the pad is being pulled out, as far
    # from it as it has been pulled.
    y_end = OUTLET_Y - int(hang["pull"])
    band = 10
    for r0 in range(0, L, band):
        r1 = min(L, r0 + band)
        dist = (L - 0.5 * (r0 + r1)) / float(full)          # 0 at the outlet .. 1 at the end
        dx = hang["dx"] + hang["shear"] * dist ** 1.5
        _paste(frame, tex[r0:r1], mask[r0:r1], int(round(OUTLET_X - w / 2 + dx)),
               y_end - L + r0)


def _draw_body(frame: np.ndarray, cx: float, depth: float) -> None:
    """The packer leaning in at the top edge: dark clothes."""
    cx = int(cx)
    cv2.ellipse(frame, (cx, int(depth) - 118), (150, 118), 0, 0, 360, (31, 30, 34), -1)


def _draw_arm(frame: np.ndarray, hand: Tuple[float, float], shoulder_x: float) -> None:
    hx, hy = int(hand[0]), int(hand[1])
    cv2.line(frame, (int(shoulder_x), -60), (hx, hy - 26), (42, 38, 36), 44)     # sleeve
    cv2.ellipse(frame, (hx, hy - 6), (24, 28), 0, 0, 360, (112, 148, 196), -1)   # hand
    cv2.ellipse(frame, (hx + 19, hy - 13), (8, 13), 150, 0, 360, (108, 142, 190), -1)


def _render(bg: np.ndarray, st: dict, bw: int, bh: int) -> np.ndarray:
    frame = bg.copy()
    for b in st.get("others") or ():         # boxes waiting, or put aside
        _draw_box(frame, b["x"], b["w"], b["h"], b["color"], b.get("contents", []), b["top"])
    if st["box"] is not None:
        b = st["box"]
        _draw_box(frame, b["x"], b.get("w", bw), b.get("h", bh), b["color"], b["contents"],
                  b.get("top", BOX_TOP))
    if st["hang"] is not None:
        _draw_hang(frame, st["hang"])
    if st.get("lean") is not None:
        # a forearm in a dark sleeve across the paper, right at the machine
        j = st["lean"]
        cv2.rectangle(frame, (OUTLET_X - 190 + j, OUTLET_Y - 46),
                      (OUTLET_X + 78 + j, OUTLET_Y - 4), (42, 38, 36), -1)
        cv2.ellipse(frame, (OUTLET_X + 96 + j, OUTLET_Y - 25), (26, 20), 0, 0, 360,
                    (112, 148, 196), -1)
    if st["body"] is not None:
        _draw_body(frame, st["body"][0], st["body"][1])
    if st["hand"] is not None:
        bx = st["body"][0] if st["body"] is not None else OUTLET_X
        if st["carry"] is not None:
            tex, mask = st["carry"]
            hx, hy = st["hand"]
            _paste(frame, tex, mask, int(hx - mask.shape[1] / 2), int(hy - mask.shape[0] / 2 + 8))
        _draw_arm(frame, st["hand"], bx + 40)
    return frame


def generate_real_station_video(path: Optional[str], pads_per_box=(3, 2), fps: int = 20,
                                seed: int = 11, box_size=(318, 270),
                                gap_s: float = 0.9, settle_s: float = 0.8,
                                end_s: float = 0.8, hold_s: float = 0.3,
                                box_gap_s: float = 1.5, emerge_delay_s: float = 0.4,
                                emerge_s: float = 0.6, packer: bool = True,
                                packer_at_start: bool = False,
                                packer_leaves: bool = False,
                                rearrange: bool = False, grab_high: bool = False,
                                brush: bool = False, stay_hand: bool = False,
                                noise_sigma: float = 2.0,
                                lead_s: float = 2.5, setup_dir: Optional[str] = None,
                                box_top: Optional[int] = None,
                                boxes: Optional[list] = None,
                                pad_width: Optional[Tuple[int, int]] = None,
                                stray_pull: bool = False, stray_wait_s: float = 7.0,
                                fold_aside: bool = False, fold_s: float = 0.8,
                                slide_s: float = 1.0, lean: bool = False,
                                lean_s: float = 0.6, queue: bool = False,
                                queue_gap: int = 30, queue_delay_s: float = 1.5,
                                bystander: Optional[tuple] = None) -> dict:
    """Write the video (path None: only the setup pictures); return the truth.

    gap_s: pause between pads (hand out of the box). settle_s / end_s: pause
    after the box stops / before it is pushed on. box_gap_s: the spot stays
    empty this long between boxes. emerge_delay_s / emerge_s: how long after
    a pad is pulled out the next one starts coming, and how long it takes
    (0 delay: the outlet is never bare). packer: the packer leans into view
    at the top edge while packing. packer_at_start: already there while the
    counter learns the empty spot. packer_leaves: steps out of view between
    boxes. rearrange: after its pads, the packer reaches into each box once
    more and pushes the last pad to another place — not a pad. grab_high:
    the pad is grabbed right at the machine (the hand covers the stretch
    between machine and box) instead of by its end in the box. brush: once
    per box the packer pushes the lying pad aside without taking it — not a
    pad. stay_hand: the hand never leaves the box between pads.

    box_top: where the far edge of the box is in the picture (default: 24 px
    above the top edge — the box runs out of the picture). With a small
    box_size and e.g. box_top = 246 - height the box stands in full view,
    its near edge where the big box has its own. boxes: a size for every box
    of the video, [(width, height), ...] or [(width, height, top), ...] — one
    entry per box of pads_per_box — instead of the one box_size (the setup
    pictures are taken with box_size / box_top). pad_width: (min, max) width
    of the pads in pixels; by default a pad is at most 0.6 of the box wide,
    so it always lies INTO the box. Give e.g. (168, 196) with a small box and
    the pad lies OVER the whole box and hides it. stray_pull: between boxes,
    while the spot is empty, the packer pulls the pad out and takes it away
    (for something else) — not a box, and not a pad of any box; the next box
    comes stray_wait_s later. fold_aside: the packer does not stuff the pad
    straight into the box but pulls it out to one side, bunches it up there
    for fold_s seconds — beside the box, in full view, while the machine may
    already be pushing out the next pad — and then puts it in. slide_s: how
    long a box takes to slide in, and to slide out. lean: between boxes,
    while the spot is empty, someone's forearm lies across the paper right at
    the machine for lean_s seconds (dark sleeve: the stretch looks bare
    there, though the pad never moves) — no pad taken, and no box.

    queue: the next box does not come from out of sight once the one before
    has left: it slides up behind it while that one is being packed (from
    queue_delay_s after it stopped), waits queue_gap pixels short of it —
    beside the pad's path — and moves on to the spot when that is free.
    bystander: (x, width, height, top) — a box pushed in beside the pad's
    path before the first box comes, its left edge at x, that stands there
    until the last one has left: put aside, never packed, not a box of the
    count.
    """
    rng = np.random.default_rng(seed)
    prng = random.Random(seed)
    bg = _background(rng)
    noise = [rng.normal(0, noise_sigma, (H, W, 1)).astype(np.int16) for _ in range(8)]
    bw, bh = box_size
    btop = BOX_TOP if box_top is None else int(box_top)
    sizes = []                                  # (width, height, top) of every box
    for k in range(len(pads_per_box)):
        if boxes is None:
            sizes.append((bw, bh, btop))
        else:
            e = tuple(boxes[k])
            sizes.append((int(e[0]), int(e[1]), int(e[2]) if len(e) > 2 else btop))
    park_x = OUTLET_X - bw // 2 - 6
    near_y = btop + bh                          # the box's edge towards the machine
    # (bw, bh, btop, park_x and near_y are those of the box being packed:
    # run_box sets them for every box)

    def S(sec: float) -> int:
        return max(1, int(round(sec * fps)))

    def new_hang() -> dict:
        if pad_width is not None:
            w = prng.randint(int(pad_width[0]), int(pad_width[1]))
        else:
            w = int(min(prng.randint(168, 196), 0.6 * bw))
        full = OUTLET_Y - prng.randint(26, 100)             # its end lies far in the box
        tex, mask = _hang_texture(w, full, rng)
        return {"tex": tex, "mask": mask, "len": 0.0, "dx": float(prng.randint(-7, 7)),
                "shear": 0.0, "pull": 0.0}

    def full_len(h: dict) -> int:
        return h["mask"].shape[0]

    first = new_hang()
    first["len"] = float(full_len(first))
    body_x = OUTLET_X + 4.0
    state = {"box": None, "hang": first, "hand": None, "carry": None,
             "body": (body_x, 26.0) if (packer and packer_at_start) else None}
    if queue or bystander is not None:
        state["others"] = []
    # (queue) the next box on its way to where it waits
    coming = {"box": None, "delay": 0, "i": 0, "n": 0, "x0": 0.0, "x1": 0.0}
    frames: List[dict] = []
    emerge = {"delay": 0}
    body = {"x": body_x, "target": body_x, "phase": 0.0}

    def snap() -> dict:
        h = state["hang"]
        return {
            "box": None if state["box"] is None else dict(
                x=state["box"]["x"], color=state["box"]["color"],
                contents=list(state["box"]["contents"]),
                n=state["box"]["n"], parked=state["box"]["parked"],
                w=state["box"]["w"], h=state["box"]["h"], top=state["box"]["top"]),
            "hang": None if h is None else dict(h),
            "hand": state["hand"], "carry": state["carry"], "body": state["body"],
            "lean": state.get("lean"),
            "others": [dict(b) for b in state.get("others") or ()],
        }

    def tick() -> None:
        """Things that go on by themselves: the machine, the packer's sway."""
        h = state["hang"]
        if h is None:
            if emerge["delay"] > 0:
                emerge["delay"] -= 1
            if emerge["delay"] == 0:
                state["hang"] = new_hang()
        elif h["len"] < full_len(h) and h["pull"] == 0:
            h["len"] = min(float(full_len(h)), h["len"] + full_len(h) / max(1, S(emerge_s)))
        nb = coming["box"]
        if nb is not None:
            if coming["delay"] > 0:
                coming["delay"] -= 1
            elif coming["i"] < coming["n"]:
                if coming["i"] == 0:
                    state["others"].append(nb)       # it comes into view
                coming["i"] += 1
                nb["x"] = int(_ease(coming["x0"], coming["x1"], coming["i"] / coming["n"]))
        if state["body"] is not None:
            body["phase"] += 1.0 / fps
            if prng.random() < 0.25 / fps:              # shifts weight now and then
                body["target"] = body_x + prng.uniform(-14, 14)
            body["x"] += 0.08 * (body["target"] - body["x"])
            sway = 2.5 * np.sin(2 * np.pi * body["phase"] / 2.3)
            state["body"] = (body["x"] + sway, state["body"][1])

    def emit(n: int, fn=None) -> None:
        for i in range(n):
            tick()
            if fn is not None:
                fn(i, n)
            frames.append(snap())

    def wait(sec: float) -> None:
        emit(S(sec))

    def rest_point() -> Tuple[float, float]:
        return (body["x"] + 26.0, -44.0)

    def move_hand(p0, p1, sec: float) -> None:
        def f(i, n):
            state["hand"] = (_ease(p0[0], p1[0], (i + 1) / n),
                             _ease(p0[1], p1[1], (i + 1) / n) + (i % 2))
        emit(S(sec), f)

    def step_in() -> None:
        def f(i, n):
            state["body"] = (body["x"], _ease(-20, 26, (i + 1) / n))
        state["body"] = (body["x"], -20.0)
        emit(S(0.6), f)

    def step_out() -> None:
        def f(i, n):
            state["body"] = (body["x"], _ease(26, -20, (i + 1) / n))
        emit(S(0.6), f)
        state["body"] = None

    def wait_for_pad() -> dict:
        h = state["hang"]
        while h is None or h["len"] < full_len(h):
            emit(1)
            h = state["hang"]
        return h

    def slide_box(x0: float, x1: float, sec: float, drag: float) -> None:
        """The box slides along the rollers. Its wall drags the free end of
        the pad sideways for a moment; near the machine the paper hardly
        moves. Afterwards the pad lies a little differently."""
        h = state["hang"]
        dx0 = h["dx"] if h is not None else 0.0
        dx1 = dx0 + prng.uniform(-3, 3)
        rest = prng.uniform(-6, 6)

        def f(i, n):
            state["box"]["x"] = int(_ease(x0, x1, (i + 1) / n))
            hh = state["hang"]
            if hh is not None:
                t = (i + 1) / n
                hh["dx"] = dx0 + (dx1 - dx0) * t
                hh["shear"] = (drag * np.sin(np.pi * min(1.0, t / 0.7)) if t < 0.7 else 0.0) \
                    + rest * t
        emit(S(sec), f)

    def pack_pad(box: dict, last: bool = True) -> None:
        h = wait_for_pad()
        tip_y = OUTLET_Y - full_len(h)
        grab = (OUTLET_X + h["dx"] + prng.randint(-8, 8),
                OUTLET_Y - 52.0 if grab_high else min(near_y - 40.0, tip_y + 80.0))
        start = state["hand"] if state["hand"] is not None else rest_point()
        move_hand(start, grab, 0.45)
        emit(S(0.2), lambda i, n: state.__setitem__("hand", (grab[0] + (i % 2), grab[1])))
        # pull the whole pad out of the machine and bunch it into the box
        tex, mask = _blob_texture(min(prng.randint(104, 136), max(40, bw - 30)),
                                  min(prng.randint(80, 104), max(30, bh - 26)), rng)
        tx = prng.randint(14, max(15, bw - 14 - mask.shape[1]))
        ty0 = min(52, max(8, bh - 17 - mask.shape[0]))
        ty = prng.randint(ty0, max(ty0 + 1, bh - 16 - mask.shape[0]))
        target = (box["x"] + tx + mask.shape[1] / 2, btop + ty + mask.shape[0] / 2 - 8)
        out = OUTLET_Y - near_y + 40.0               # until its tail is in the box
        # (fold_aside: pulled out to one side of the box first)
        to = aside = target
        if fold_aside:
            to = aside = (OUTLET_X + prng.choice([-1, 1]) * prng.randint(150, 172),
                          min(H - 150.0, max(70.0, target[1] + prng.randint(-10, 40))))

        def pull(i, n):
            f = (i + 1) / n
            h["pull"] = out * f * f
            state["hand"] = (_ease(grab[0], to[0], f), _ease(grab[1], to[1], f) + (i % 2))
        emit(S(0.4), pull)
        state["hang"] = None
        emerge["delay"] = S(emerge_delay_s) if emerge_delay_s > 0 else 0
        if fold_aside:
            state["carry"] = (tex, mask)

            def fold(i, n):
                a = 2 * np.pi * (i + 1) / max(2, S(0.3))
                state["hand"] = (aside[0] + 9 * np.sin(a), aside[1] + 6 * np.cos(1.7 * a))
            emit(S(fold_s), fold)
            move_hand(state["hand"], target, 0.3)
            state["carry"] = None
        box["contents"].append((tex, mask, tx, ty))
        emit(S(hold_s), lambda i, n: state.__setitem__(
            "hand", (target[0] + (i % 3) - 1, target[1])))
        if stay_hand and not last:
            return                              # waits in the box for the next pad
        move_hand(target, rest_point(), 0.4)
        state["hand"] = None

    def pull_away() -> None:
        """Take the pad away while no box stands at the spot."""
        h = wait_for_pad()
        grab = (OUTLET_X + h["dx"], OUTLET_Y - full_len(h) + 60.0)
        move_hand(rest_point(), grab, 0.45)
        emit(S(0.15), lambda i, n: state.__setitem__("hand", (grab[0] + (i % 2), grab[1])))
        out = OUTLET_Y + 60.0                        # until its tail is out of the picture

        def pull(i, n):
            f = (i + 1) / n
            h["pull"] = out * f * f
            state["hand"] = (grab[0], _ease(grab[1], -60.0, f))
        emit(S(0.5), pull)
        state["hang"] = None
        emerge["delay"] = S(emerge_delay_s) if emerge_delay_s > 0 else 0
        state["hand"] = None

    def brush_pad() -> None:
        """Push the lying pad aside and let go: it swings back. Not a pad."""
        h = wait_for_pad()
        at = (OUTLET_X + h["dx"] + 30, max(40.0, OUTLET_Y - 0.6 * full_len(h)))
        move_hand(rest_point(), at, 0.45)
        s0 = h["shear"]

        def push(i, n):
            f = (i + 1) / n
            h["shear"] = s0 - 46 * np.sin(np.pi * f)
            state["hand"] = (at[0] - 30 * np.sin(np.pi * f), at[1] + (i % 2))
        emit(S(0.7), push)
        h["shear"] = s0 + prng.uniform(-5, 5)
        move_hand(state["hand"], rest_point(), 0.4)
        state["hand"] = None

    def rearrange_pad(box: dict) -> None:
        """Push the last pad somewhere else in the box: a reach, but no pad."""
        tex, mask, tx, ty = box["contents"][-1]
        at = (box["x"] + tx + mask.shape[1] / 2, btop + ty + mask.shape[0] / 2 - 8)
        move_hand(rest_point(), at, 0.45)
        nx = min(max(15, bw - 14 - mask.shape[1]), max(14, tx + prng.choice([-1, 1]) * 30))
        ty0 = min(52, max(8, bh - 17 - mask.shape[0]))
        ny = min(max(ty0 + 1, bh - 16 - mask.shape[0]), max(ty0, ty + prng.randint(-16, 16)))
        box["contents"][-1] = (tex, mask, nx, ny)
        to = (box["x"] + nx + mask.shape[1] / 2, btop + ny + mask.shape[0] / 2 - 8)
        move_hand(at, to, 0.3)
        emit(S(0.3), lambda i, n: state.__setitem__("hand", (to[0] + (i % 3) - 1, to[1])))
        move_hand(to, rest_point(), 0.4)
        state["hand"] = None

    def run_box(n_pads: int) -> float:
        nonlocal bw, bh, btop, park_x, near_y
        bw, bh, btop = sizes[len(truth_pads) - 1]
        park_x = OUTLET_X - bw // 2 - 6
        near_y = btop + bh
        nb = coming["box"]
        if nb is not None:
            # (queue) it is waiting beside the pad's path, or still on its
            # way there: from there on to the spot
            while coming["delay"] > 0 or coming["i"] < coming["n"]:
                emit(1)
            state["others"].remove(nb)
            coming["box"] = None
            box = {"x": nb["x"], "color": nb["color"], "contents": [],
                   "n": len(truth_pads) - 1, "parked": False, "w": bw, "h": bh, "top": btop}
            state["box"] = box
            t_in = len(frames)
            slide_box(box["x"], park_x, 0.6 * slide_s, drag=46.0)
        else:
            color = (84 + prng.randint(-6, 6), 124 + prng.randint(-6, 6),
                     152 + prng.randint(-6, 6))
            box = {"x": -bw - 40, "color": color, "contents": [],
                   "n": len(truth_pads) - 1, "parked": False, "w": bw, "h": bh, "top": btop}
            state["box"] = box
            t_in = len(frames)
            slide_box(-bw - 40, park_x, slide_s, drag=46.0)
        box["parked"] = True
        if queue and len(truth_pads) < len(pads_per_box):
            w2, h2, top2 = sizes[len(truth_pads)]
            x1 = park_x - int(queue_gap) - w2
            if x1 > -w2 + 20:                        # (some of it shows while it waits)
                coming.update(
                    box={"x": -w2 - 40, "w": w2, "h": h2, "top": top2, "contents": [],
                         "color": (84 + prng.randint(-6, 6), 124 + prng.randint(-6, 6),
                                   152 + prng.randint(-6, 6))},
                    delay=S(queue_delay_s), i=0, n=S(slide_s), x0=float(-w2 - 40),
                    x1=float(x1))
        if settle_s > 0:
            wait(settle_s)
        for k in range(n_pads):
            pack_pad(box, last=(k == n_pads - 1))
            if brush and k == 0 and n_pads > 1 and not stay_hand:
                wait(0.6)
                brush_pad()
            if gap_s > 0 and k < n_pads - 1:
                wait(gap_s)
        if rearrange and n_pads:
            wait(max(gap_s, 0.9))
            rearrange_pad(box)
        if end_s > 0:
            wait(end_s)
        t_out = len(frames)
        box["parked"] = False
        slide_box(box["x"], W + 40, slide_s, drag=52.0)
        state["box"] = None
        return (t_out + S(0.5) - (t_in + S(0.5))) / fps

    truth_pads: List[int] = []
    truth_secs: List[float] = []
    wait(lead_s)                                    # the counter learns the spot
    aside = None
    if bystander is not None:
        ax, aw, ah, atop = (int(v) for v in bystander)
        afrom = -aw - 40 if ax + aw / 2 < OUTLET_X else W + 40
        aside = {"x": afrom, "w": aw, "h": ah, "top": atop, "contents": [],
                 "color": (84 + prng.randint(-6, 6), 124 + prng.randint(-6, 6),
                           152 + prng.randint(-6, 6))}
        state["others"].append(aside)
        emit(S(1.0), lambda i, n: aside.__setitem__(
            "x", int(_ease(afrom, ax, (i + 1) / n))))
        wait(1.0)
    if packer and state["body"] is None:
        step_in()
        wait(0.8)
    for i, n in enumerate(pads_per_box):
        truth_pads.append(n)
        truth_secs.append(round(run_box(n), 2))
        if packer and packer_leaves and i < len(pads_per_box) - 1:
            step_out()
            wait(max(0.3, box_gap_s - 1.2))
            step_in()
        else:
            wait(box_gap_s)
        if stray_pull and i < len(pads_per_box) - 1:
            pull_away()
            wait(stray_wait_s)
        if lean and i < len(pads_per_box) - 1:
            wait_for_pad()
            wait(0.6)
            emit(S(lean_s), lambda k, n: state.__setitem__("lean", (k % 3) - 1))
            state["lean"] = None
            wait(2.0)
    if packer and state["body"] is not None:
        step_out()
    if aside is not None:
        wait(1.0)
        emit(S(1.0), lambda i, n: aside.__setitem__(
            "x", int(_ease(ax, afrom, (i + 1) / n))))
        state["others"].remove(aside)
    wait(4.0)

    if setup_dir:
        # The three pictures of tools/station_setup.py: the empty spot with
        # the pad lying there, an empty box under that same pad, and the box
        # with the next pad.
        Path(setup_dir).mkdir(parents=True, exist_ok=True)
        bw, bh = box_size
        btop = BOX_TOP if box_top is None else int(box_top)
        park_x = OUTLET_X - bw // 2 - 6
        srng = np.random.default_rng(seed + 1000)
        pad_a = dict(frames[0]["hang"])
        color = (84, 124, 152)
        base = {"box": None, "hang": pad_a, "hand": None, "carry": None, "body": None,
                "others": []}
        with_box = dict(base, box={"x": park_x, "color": color, "contents": [],
                                   "n": 0, "parked": True, "w": bw, "h": bh, "top": btop},
                        hang=dict(pad_a, shear=5.0))
        tex_b, mask_b = _hang_texture(int(pad_a["mask"].shape[1] * 0.96),
                                      int(pad_a["mask"].shape[0] * 0.9), srng)
        pad_b = {"tex": tex_b, "mask": mask_b, "len": float(mask_b.shape[0]), "dx": 5.0,
                 "shear": -4.0, "pull": 0.0}
        after = dict(with_box, hang=pad_b)
        for name, st in (("setup_empty", base), ("setup_box", with_box),
                         ("setup_outlet", after)):
            f = _render(bg, st, bw, bh).astype(np.int16) + noise[0]
            cv2.imwrite(str(Path(setup_dir) / f"{name}.png"), np.clip(f, 0, 255).astype(np.uint8))

    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not out.isOpened():
            raise RuntimeError(f"Cannot open video writer for {path}")
        for fi, st in enumerate(frames):
            frame = _render(bg, st, bw, bh)
            gain = 1.0 + rng.uniform(-0.01, 0.01)
            f = frame.astype(np.int16) * gain + noise[fi % len(noise)]
            out.write(np.clip(f, 0, 255).astype(np.uint8))
        out.release()
    # What every frame shows, for checking the picture taken of each box:
    # which box stands at the spot (-1: none) and whether it stands still
    # there, how far it is from where it stands while it is packed (pixels),
    # how many pads are in it, whether a hand is in the picture (more than
    # its fingertips at the edge), and whether a pad lies from the machine
    # over the box.
    info = []
    for st in frames:
        b, h = st["box"], st["hang"]
        tip = None if h is None else OUTLET_Y - h["pull"] - min(h["mask"].shape[0], h["len"])
        info.append({"box": b["n"] if b else -1, "parked": bool(b and b["parked"]),
                     "off": abs(b["x"] - (OUTLET_X - b["w"] // 2 - 6)) if b else 0,
                     "pads_in": len(b["contents"]) if b else 0,
                     "hand": st["hand"] is not None and st["hand"][1] > 0,
                     "pad_over_box": (b is not None and h is not None and h["len"] > 0
                                      and tip < b["top"] + b["h"])})
    return {"boxes": len(truth_pads), "pads": truth_pads, "pack_seconds": truth_secs,
            "frames": len(frames), "fps": fps, "frame_info": info}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/real_station_test.mp4")
    ap.add_argument("--pads", type=int, nargs="+", default=[3, 2, 4],
                    help="pads put into each box, e.g. --pads 3 2 4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    out_dir = str(Path(args.out).parent)
    truth = generate_real_station_video(args.out, pads_per_box=tuple(args.pads),
                                        fps=args.fps, seed=args.seed, setup_dir=out_dir)
    print(f"Wrote {args.out}: {truth['frames']} frames at {truth['fps']} fps")
    print(f"Setup pictures in {out_dir}/ (setup_empty.png, setup_box.png, setup_outlet.png)")
    print(f"TRUTH: {truth['boxes']} boxes, pads per box {truth['pads']}, "
          f"pack seconds {truth['pack_seconds']}")
    print(f"\nTry it:\n  python3 -m boxcounter --source {args.out} --no-web")
    return 0


if __name__ == "__main__":
    sys.exit(main())
