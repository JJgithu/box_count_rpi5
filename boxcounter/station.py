"""Packing-station counter (counting.mode: station).

Built for a box that STOPS in front of the paper machine, gets filled with
pads, and leaves — slid along the rollers in either direction, or lifted off.
There is no counting line and no travel direction to configure: the camera
only has to see the packing spot.

Per frame, at a reduced resolution (station.work_width), with no ML:

1. Background. A picture of the EMPTY spot is learned when the counter starts
   and kept up to date: slow lighting drift is followed, things left lying
   still for a long time are absorbed, and the spot behind a box that was
   already standing there at start-up (a "ghost" once that box is taken away)
   is recognised and repaired.

2. Foreground = pixels whose colour differs from the empty spot (shadows on
   the rollers excluded). Motion = pixels that changed over the last couple
   of frames. "Still" = no motion for still_seconds.

3. A box is looked for only inside the packing zone, among foreground that
   is still and (box_color: brown) cardboard-coloured. All such pieces at
   the spot together are ONE box — an arm across it or the paper hanging
   into it often cuts it in pieces — if they are big enough and stay for
   confirm_seconds. What was at the spot before the box arrived (the packer
   standing against it) is left out, thin strips are dropped, and what
   reaches in from the picture edge like an arm is cut off, not held
   against the box. Hands and arms alone are never boxes: they do not stay
   still and they are smaller than a box.

4. Pads. Where the machine's outlet has been measured (setup step 3), pads
   are counted there: the paper just below the outlet is watched, and the
   pad hanging there gone — or a DIFFERENT crumpled pad hanging there — is
   one pad taken, credited to the box at the station. The same pad hanging
   a little differently (dragged along by a box, brushed by a hand) is
   recognised by its creases and not counted. Without the outlet, every
   REACH — movement over the box, then the box going quiet again — is
   checked: if enough of the inside of the box looks different than just
   before the reach, a pad went in.

5. When most of the box's spot is empty again for depart_seconds — or more
   than half of it for a full second — the box has left and is counted,
   with its pads and its pack time (box set down -> box gone). A box nudged
   during packing is followed to its new position as long as it still
   overlaps where it was.

6. A picture of every box (photos). While a box stands at the spot the
   counter keeps looking for the moment that shows it best, and what it
   holds when the box leaves is handed over with the count:
   - nothing lying over the box and nothing moving in it (where pads are
     counted at the machine: the stretch there is bare, so no pad lies from
     the machine across the box) — or, failing that, nothing lying over it
     and only a hand on its way out. That is the last look at the open box
     before the machine pushes the next pad over it;
   - otherwise the box at rest with the next pad lying over it;
   - otherwise (pushed on the instant the last pad was in) the least busy
     of its last moments in place — one with nothing lying over the box,
     if there was one.
   A picture from before the box's last pad was taken does not show that
   pad and is dropped. One from before hands were at work in the box for a
   while is put aside: it is used only if nothing better followed and the
   box was gone a moment later (the hands had come for the box). No picture
   is taken once the box itself is on the move; one that was only shoved a
   little and stands again is photographed where it stands. The next pad
   sliding in over the box moves a lot too, but changes nothing in the box:
   that is told apart by the paper appearing on the stretch just before —
   and by where it moves: only in the pad's path.

7. A box UNDER the pad (boxes_under_pad). A box narrower than the pad, or
   only a little wider, stands under it and hardly shows: nothing box-sized
   is left and right of the pad, so 3. never sees it. It does show while
   the pad is pulled out, until the machine has pushed out the next one. So
   whenever the stretch is bare and no box is known — and for as long as
   the next pad is still on its way — the spot is looked at as it is:
   something cardboard-coloured standing still there, uncovered by the pad
   going, is a box. From then on it is taken to stand under the pad; it is
   looked at again at every pad pulled. It has left when its spot shows
   bare rollers while the pad is away, or when a box is seen sliding out
   from under the pad to the side of the picture, or the next one in under
   it from there: along the rollers a box cannot get under the pad or out
   from under it unseen. A box a little wider than the pad shows on both
   sides of the pad's path all the time: the rollers back in both places,
   and it has left. Its time starts when it was seen sliding in.
   A big box is never meant to go this way — it is followed far better the
   usual way. One that comes while no pad lies there (a machine that waits
   for a pedal) has only just stopped when it is first looked at and does
   not show whole yet: so nothing is taken from here that is still moving
   along or still coming in at the side of the picture, and — with
   cardboard on both sides of the pad's path and no pad on its way —
   nothing that has not stood for a moment. Should a box in plain view
   stand where one was taken from here all the same (it shows well on both
   sides of the pad, pad or no pad), it is handed to the usual way — or,
   if it came later than the one taken from here, that one is counted as
   having left and this one is found as a box of its own.

8. Where pads are counted at the machine, the box being packed is the one
   the pad comes out into: a box standing beside the pad's path (the next
   one queueing up, one put aside) is not a box at the station — and not a
   part of the one being packed either: what stood beside the pad's path
   before that box came, or came to stand there once it was made sure of,
   is kept out of its outline. Nor is what was being looked at beside the
   pad's path the same thing as a box that then comes to stand in the path
   next to it: that one is looked at afresh, with its own clock.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple, Union

import cv2
import numpy as np

from .config import StationConfig
from .counter import CountEvent

log = logging.getLogger(__name__)

Rect = Tuple[int, int, int, int]

_K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

_CAND_GAP_S = 1.0          # a candidate may vanish this long (hand passing over)
_GEOMETRY_EVERY_S = 0.5    # how often a quiet box's outline is re-checked
_GEOMETRY_KEEP = 0.9       # outline only re-measured once coverage falls below
_EARLY_FILL_S = 1.0        # a box's "before" picture is completed this long
_BACKDATE_MAX_S = 10.0     # pack time may start at most this long before
                           # the box was confirmed
_MOVED_KEEP = 0.75         # after a reach, less of the box's spot covered than
                           # this = the box itself was moved, not a pad added
_LEAVE_DROP = 0.05         # coverage this far below its best = leaving
_HURRIED_MIN_S = 0.5       # hand busy this long before the box moved = a reach
_OUTLET_PRE_S = 6.0        # a pad pulled off this long before the box was set
                           # down still belongs to it (pulled first, then the
                           # box slid under it) — unless it was already
                           # counted for the box before
_OUTLET_MERGE_S = 0.3      # outlet changes this close together are one pad
                           # (torn off, then the machine pushes out the next)
_OUTLET_BACK_S = 6.0       # a pad counted as taken that is seen hanging there
                           # after all, within this, is taken back
_OUTLET_WAIT_S = 3.0       # a box that leaves while a pad is still coming out
                           # waits at most this long for it to be counted
_SHIFT_MIN_RESPONSE = 0.25 # phase-correlation peak needed to call it a shove
                           # (the silhouette must also fit better there)
_INSIDE_HOLD = 3.0         # movement over the inside of the box (as a multiple
                           # of reach_end_motion) that keeps an open reach open
_ARRIVE_S = 1.5            # a box slides in and stops within this; what was
                           # at the spot longer before, or turns up later, is
                           # not part of it
_HALF_GONE = 0.5           # less of the box's spot covered than this for
_HALF_GONE_S = 1.0         # this long = gone too (something else stayed
                           # behind where it stood: the packer, the next pad)
_WATCH_SAME = 0.5          # outlet window: match above this = the same pad
_WATCH_OTHER = 0.3         # ... below this = clearly a different pad
_END_SHARE = 0.3           # the part of the stretch right at the machine,
                           # where no box ever stands, is this much of it
_PAPER_ON = 0.35           # this much of the stretch paper-coloured = paper there
_PAPER_OFF = 0.2           # ... less than this = bare
_PAPER_GONE_S = 0.2        # no paper on the stretch this long = the pad was taken
_PAPER_BACK_S = 0.2        # paper on the stretch this long = a pad lies there
_PHOTO_CALM_S = 0.3        # nothing moving over the box this long = a moment
                           # worth a picture
_PHOTO_CLEAR_S = 0.6       # (photos: calm) ... and this long before a picture
                           # with nothing lying over the box is trusted to
                           # show no hand resting in it either
_PHOTO_EVERY_S = 0.2       # a calm box is photographed again this often
_PHOTO_IN_PLACE = 0.75     # ... and only with this much of its spot covered
_PHOTO_CALM_FRAC = 0.003   # "nothing moving": less of the picture than this
                           # moving over the box (a third of a hand)
_PHOTO_REACH_FRAC = 0.02   # "hands at work in the box": this much moving
                           # (a pad being pulled or stuffed; an arm that is
                           # only leaving moves less) ...
_PHOTO_REACH_PEAK = 0.3    # ... or this share of the most that moved lately,
                           # whichever is more: a hand on its way out moves
                           # far less than the pad it has just put in
_PHOTO_PEAK_S = 2.0        # ("lately": fading over about this long)
_PHOTO_SETTLE_S = 1.0      # a box shoved a little that has stood still again
                           # this long has a new place (pictures go on)
_PHOTO_REACH_BOX = 0.5     # ... (a box under the pad, smaller than a hand:
                           # this share of its outline moving)
_PHOTO_GRAB_S = 1.0        # hands at work in the box, and the box gone
                           # within this: they had come for the box
_PHOTO_PUSH_S = 0.5        # a hand seen this shortly before the box itself
                           # was pushed on was coming, not going
_PHOTO_REACH_S = 0.2       # ... for this long = the box was changed
_PHOTO_SLIDE_S = 3.0       # the next pad is over the box within this of its
                           # first showing at the machine
_PHOTO_RING_S = 0.15       # besides, a frame is kept this often,
_PHOTO_RING_N = 12         # this many of them (the last two seconds or so), for
                           # the box that leaves without a calm moment
_PHOTO_PAD_IN_S = 0.5      # a pad pulled out of the machine is in the box this
                           # long after the stretch went bare, at the earliest
_PHOTO_OUT = 0.4           # hands at work beside the pad's path while the next
                           # pad slides in: this share of _PHOTO_REACH_FRAC
                           # moving there (the pad itself moves only in its path,
_PHOTO_PATH = 1.7          # which is this wide: 1 = the stretch)
_UNDER_MIN_FRAC = 0.012    # a box under the pad shows at least this much of
                           # the picture once the pad is pulled away
_UNDER_STILL_S = 0.12      # ... standing still this long (the pad just pulled
                           # and the hands are moving)
_UNDER_SEE_S = 0.1         # ... and seen this long = a box
_UNDER_OPEN_S = 0.1         # the stretch bare this long before the spot is
                           # looked at (the pad's tail has passed by then)
_UNDER_CLOSE_S = 1.0        # ... and the spot is looked at this long into the
                           # next pad coming out: until it has got there,
                           # what stood still before it came is not that pad
_UNDER_SURE_S = 0.3        # ... and, where cardboard shows on both sides of
                           # the pad's path while no pad is on its way yet,
                           # standing where it was first seen for this
                           # long: a big box that has only just stopped
                           # does not show whole at once. (Also: a box in
                           # plain view for this long where one under the
                           # pad is taken to stand is that box, see 7.)
_UNDER_PLAIN_S = 2.5       # a box that shows beside the pad as well is found
                           # the usual way within a second; only one still
                           # not taken after this long is taken from here
_UNDER_MIN_PACK_S = 1.0    # a box seen under a pad that was pulled out is a
                           # box: it counts after this short a stay already
_UNDER_BARE = 0.6          # this much of its outline showing rollers ...
_UNDER_GONE_S = 0.3         # ... for this long while the pad is away = it left
_UNDER_LIKE = 0.5           # ... and looking like the rollers around it (how
                           # far apart the two may be, 0 = the same, 1 = nothing
                           # in common): a dark sleeve or a sheet of paper over
                           # the box is not cardboard-coloured either
_UNDER_SEEN_S = 1.0         # a box whose spot is found empty left no later
                           # than this after it was last seen
_UNDER_BAND = 1.2          # the pad's path is this wide (1 = the stretch):
                           # what moves beside it is not the pad
_UNDER_PASS = 0.4          # something box-like beside the pad, this much of
                           # the box's own size and on the move ...
_UNDER_PASS_S = 0.08       # ... for this long = a box sliding in or out
_UNDER_GAP_S = 0.2         # ... (not seen for this long: it is over)
_UNDER_NEAR = 16           # (pixels of the reduced picture) ... and seen this
                           # close to the pad's path only in part: it came
                           # out from under the pad, or went in under it
_UNDER_IN_S = 600.0        # a box seen sliding in up to this long before the
                           # pad was first pulled: its time starts there
_UNDER_GLIMPSE = 0.3       # where the next pad follows so fast that a box is
                           # uncovered for an instant only, with a hand in
                           # it, and is never seen whole: this much of the
                           # smallest box, seen in at least
_UNDER_GLIMPSE_N = 3       # this many frames before the pad lay there again,
                           # will do — IF a box was seen sliding in under
                           # the pad just before


def rect_iou(a: Rect, b: Rect) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def expand_rect(r: Rect, m: int, width: int, height: int) -> Rect:
    x, y, w, h = r
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(width, x + w + m), min(height, y + h + m)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def foreground(img: np.ndarray, bg_f: np.ndarray, bg8: np.ndarray,
               threshold: int, suppress_shadows: bool
               ) -> Tuple[np.ndarray, np.ndarray]:
    """(raw, shadow-free) boolean foreground masks of img vs the background.

    A shadow darkens all three colour channels by about the same factor; a
    brown box on grey rollers changes them very unequally. A pixel darker
    than the background by a near-uniform factor is therefore a shadow."""
    # (cv2.split + cv2.max/min: numpy reductions over the 3-channel axis are
    # several times slower, and this runs on every frame.)
    c0, c1, c2 = cv2.split(cv2.absdiff(img, bg8))
    raw = cv2.max(cv2.max(c0, c1), c2) > threshold
    if not suppress_shadows:
        return raw, raw
    r0, r1, r2 = cv2.split(cv2.divide(img.astype(np.float32) + 1.0, bg_f + 1.0))
    rmin = cv2.min(cv2.min(r0, r1), r2)
    rmax = cv2.max(cv2.max(r0, r1), r2)
    shadow = (rmax < 0.97) & (rmin > 0.30) & ((rmax - rmin) < 0.15 * rmax)
    return raw, raw & ~shadow


def brown_mask(img: np.ndarray) -> np.ndarray:
    """Cardboard / kraft-paper coloured pixels. Deliberately broad (including
    red-shifted browns) so it survives warehouse lighting and white balance."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 35) | (h >= 170)) & (s >= 35) & (v >= 35)


def snapshot(gray_crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Brightness plus local structure (brightness / its neighbourhood).

    The neighbourhood is about a fifth of the box across. A soft shadow (the
    packer leaning over the box) dims a whole neighbourhood evenly, so its
    structure is unchanged and it is not mistaken for a pad; a pad is smaller
    than that and stands out from its surroundings."""
    g = gray_crop.astype(np.float32)
    sigma = max(6.0, 0.2 * min(g.shape[:2]))
    base = cv2.GaussianBlur(g, (0, 0), sigma)
    return g, g / (base + 10.0)


def _creases(img: np.ndarray) -> np.ndarray:
    """The fine structure of the paper (creases, folds) without its broad
    light and shade: what makes one crumpled pad different from the next."""
    g = img.astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 4.0)


def same_pad(a: np.ndarray, b: np.ndarray) -> float:
    """How well picture b of the paper at the outlet matches picture a,
    allowing for the paper having slipped a few pixels: 1 = the same crumpled
    pad, around 0 = a different one."""
    h, w = a.shape[:2]
    my, mx = max(2, min(6, h // 5)), max(2, min(6, w // 5))
    if (h - 2 * my) * (w - 2 * mx) < 16 or b.shape[:2] != (h, w):
        return 1.0
    if float(a.std()) < 4.0 or float(b.std()) < 4.0:
        # nothing to match on (a bare, even surface): compare brightness
        return 1.0 if float(np.mean(cv2.absdiff(a, b))) < 8.0 else 0.0
    ca, cb = _creases(a), _creases(b)
    return float(cv2.matchTemplate(cb, ca[my:h - my, mx:w - mx], cv2.TM_CCOEFF_NORMED).max())


def pad_target(zone: List[float], outlet: List[float],
               toward: Optional[List[float]] = None) -> Tuple[float, float]:
    """Where the box is, seen from the stretch of paper between machine and
    box (a point, as fractions of the picture): the pad runs towards it.

    - What the setup measured (station.outlet_toward) if it was saved: a
      point straight on from the stretch, on the side its box stood.
    - Else, where the zone is everything on the box side of the machine, it
      ends at the machine's end of the stretch: the box is on the other
      side, straight on from the stretch. (The middle of such a zone is the
      middle of the picture, and says nothing about where the box is.)
    - Else the middle of the zone: a zone around the box, as older setups
      saved it."""
    if toward is not None and len(toward) == 2:
        return float(toward[0]), float(toward[1])
    zx, zy, zw, zh = zone
    ox, oy, ow, oh = outlet
    cx, cy = ox + ow / 2.0, oy + oh / 2.0
    ends = sorted([
        (abs((zy + zh) - (oy + oh)), (cx, (zy + oy) / 2.0)),          # machine below
        (abs(oy - zy), (cx, (oy + oh + zy + zh) / 2.0)),              # ... above
        (abs((zx + zw) - (ox + ow)), ((zx + ox) / 2.0, cy)),          # ... on the right
        (abs(ox - zx), ((ox + ow + zx + zw) / 2.0, cy)),              # ... on the left
    ], key=lambda e: e[0])
    if ends[0][0] <= 0.012 and ends[1][0] > 0.03:
        return ends[0][1]
    return zx + zw / 2.0, zy + zh / 2.0


def outlet_windows(zone: List[float], ww: int, wh: int,
                   toward: Tuple[float, float]) -> Tuple[Rect, Rect, Rect]:
    """From the outlet zone to pixel rectangles at size ww x wh.

    The outlet zone (fractions of the picture, measured by the setup) is the
    stretch of paper between the machine and the box: there the pad lies on
    rollers and rail, so a pad can be told from no pad by its colour, and no
    box ever stands there. `toward` is where the box is (fractions): the pad
    runs from the far end of the zone towards it, whichever way the camera
    is turned.

    Returns
    - the zone itself (left out of everything about the BOX),
    - the watch window: the middle of the paper, in the part of the stretch
      nearest the machine. That is where the paper moves least when its free
      end is dragged about, so the same pad still looks the same there;
    - the presence strip: the middle of the paper along nearly the whole
      stretch — is there paper at all."""
    ox, oy, ow, oh = zone
    x0, y0 = int(ox * ww), int(oy * wh)
    x1 = min(ww, int(round((ox + ow) * ww)))
    y1 = min(wh, int(round((oy + oh) * wh)))
    w, h = max(4, x1 - x0), max(4, y1 - y0)
    tx, ty = toward[0] * ww, toward[1] * wh
    cx, cy = x0 + w / 2.0, y0 + h / 2.0
    if abs(ty - cy) >= abs(tx - cx):               # the pad runs up/down the picture
        aw = max(6, int(round(0.6 * w)))
        ax = x0 + (w - aw) // 2
        ph = max(6, int(round(0.8 * h)))
        mouth = (ax, y0 + (h - ph) // 2, aw, ph)
        ch = max(6, int(round(0.65 * h)))
        edge = int(round(0.05 * h))
        watch = (ax, (y1 - edge - ch) if ty < cy else (y0 + edge), aw, ch)
    else:                                          # ... or across it
        ah = max(6, int(round(0.6 * h)))
        ay = y0 + (h - ah) // 2
        pw = max(6, int(round(0.8 * w)))
        mouth = (x0 + (w - pw) // 2, ay, pw, ah)
        cw = max(6, int(round(0.65 * w)))
        edge = int(round(0.05 * w))
        watch = ((x1 - edge - cw) if tx < cx else (x0 + edge), ay, cw, ah)

    def clamp(r: Rect) -> Rect:
        rx, ry, rw, rh = r
        rw, rh = min(rw, ww), min(rh, wh)
        return (max(0, min(ww - rw, rx)), max(0, min(wh - rh, ry)), rw, rh)

    return (x0, y0, w, h), clamp(watch), clamp(mouth)


def outlet_end(zone: List[float], ww: int, wh: int,
               toward: Tuple[float, float]) -> Rect:
    """The end of the stretch right at the machine: the middle of the paper,
    the third of its length nearest the machine. The far part of the stretch
    is where a box may come to stand — closer to the machine than the box of
    the setup did — and cardboard is paper-coloured. Right at the machine no
    box stands: there paper is paper."""
    (x0, y0, w, h), _, mouth = outlet_windows(zone, ww, wh, toward)
    mx, my, mw, mh = mouth
    tx, ty = toward[0] * ww, toward[1] * wh
    cx, cy = x0 + w / 2.0, y0 + h / 2.0
    if abs(ty - cy) >= abs(tx - cx):
        eh = max(3, int(round(_END_SHARE * h)))
        off = int(round(0.05 * h))
        ey = (y0 + h - off - eh) if ty < cy else (y0 + off)
        return (mx, max(0, min(wh - eh, ey)), mw, eh)
    ew = max(3, int(round(_END_SHARE * w)))
    off = int(round(0.05 * w))
    ex = (x0 + w - off - ew) if tx < cx else (x0 + off)
    return (max(0, min(ww - ew, ex)), my, ew, mh)


def outlet_lane(zone: List[float], ww: int, wh: int,
                toward: Tuple[float, float], share: float = 0.7) -> Rect:
    """The pad's lane: from the stretch between machine and box on towards
    the box, as far as the picture goes, the middle 70% of the paper wide.
    The pad lies there — on the rollers while the spot is empty, over the
    wall of the box and far into it while one is packed — and every new pad
    lies a little differently. So what shows in the lane is paper, never
    box: a box is what stands left and right of it.

    (share: how wide, as a part of the stretch. 0.7 is the lane — what is
    surely paper; more than 1 is the pad's whole path with some room: what
    is outside that is surely not the pad.)"""
    ox, oy, ow, oh = zone
    x0, y0 = int(ox * ww), int(oy * wh)
    x1 = min(ww, int(round((ox + ow) * ww)))
    y1 = min(wh, int(round((oy + oh) * wh)))
    w, h = max(4, x1 - x0), max(4, y1 - y0)
    tx, ty = toward[0] * ww, toward[1] * wh
    cx, cy = x0 + w / 2.0, y0 + h / 2.0
    if abs(ty - cy) >= abs(tx - cx):
        lw = max(4, int(round(share * w)))
        start = x0 + (w - lw) // 2                 # (cut at the picture edge,
        lx = max(0, start)                         # not pushed inwards)
        lw = max(1, min(start + lw, ww) - lx)
        return (lx, 0, lw, y0) if ty < cy else (lx, y1, lw, wh - y1)
    lh = max(4, int(round(share * h)))
    start = y0 + (h - lh) // 2
    ly = max(0, start)
    lh = max(1, min(start + lh, wh) - ly)
    return (0, ly, x0, lh) if tx < cx else (x1, ly, ww - x1, lh)


def paper_share(col: np.ndarray) -> float:
    """How much of this strip between machine and box is paper-coloured.
    Paper is kraft-coloured; the rollers, the rail, the floor and the machine
    it lies on are not. (How creased it is does not matter: a pad can be
    quite smooth in places.)"""
    return float(np.count_nonzero(brown_mask(col))) / max(1, col.shape[0] * col.shape[1])


def paper_look(col: np.ndarray, gray: Optional[np.ndarray] = None) -> bool:
    """Does this strip clearly show paper (for the setup's check)."""
    return paper_share(col) >= 0.5


def changed_mask(a: Tuple[np.ndarray, np.ndarray],
                 b: Tuple[np.ndarray, np.ndarray], threshold: int) -> np.ndarray:
    ga, sa = a
    gb, sb = b
    d = np.abs(ga - gb)
    return (d > threshold) & ((np.abs(sa - sb) > 0.12) | (d > 2 * threshold))


def _pads(n: int) -> str:
    return f"{n} pad" if n == 1 else f"{n} pads"


def _as_u8(mask: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(mask, dtype=np.uint8)


@dataclass
class _PadOut:
    """One pad taken from the machine (outlet counting)."""
    start: float                    # the hand reached the outlet
    end: float                      # the next pad hung still again
    credited: Optional[int] = None  # session id it was counted for
    # the pictures it made out of date, should it be taken back:
    # [(box, (shot_open, shot_leave, shot_rest, shot_old, photo_after, open_stale))]
    photo_undo: Optional[list] = None


@dataclass
class _Candidate:
    """Something still, box-sized, in the zone — not yet confirmed."""
    bbox: Rect
    area: int
    first_t: float
    last_t: float
    cx0: float
    cy0: float
    label: int = -1                 # component index this frame; -1 = unseen
    rejected_until: float = -1.0
    reason: str = ""
    # How the box looked before anyone reached into it, built pixel by pixel
    # from the first moment each part was seen still: parts a hand covered
    # at first fill in as soon as the hand moves on.
    early: Optional[np.ndarray] = None       # work-frame grey
    early_known: Optional[np.ndarray] = None  # which pixels are filled in
    busy: bool = False              # a hand moved over it while unconfirmed
    seen: Optional[np.ndarray] = None    # everywhere it has been seen still
                                         # (a hand hides different parts of
                                         # the box at different moments)
    in_path: Optional[bool] = None  # it stands in the pad's path (None: not
                                    # known — pads not counted at the machine,
                                    # or first seen while a box was packed)

    def age(self, t: float) -> float:
        # (+1 µs: frame times are sums of 1/fps, and 9 frames at 15 fps must
        # count as the full 0.6 s, not 0.5999999)
        return t - self.first_t + 1e-6


@dataclass
class _Session:
    """One box at the station."""
    sid: int
    start_t: float                  # relative seconds: box set down
    last_present_t: float
    bbox: Rect = (0, 0, 1, 1)
    fp: Optional[np.ndarray] = None     # footprint, bbox-local bool
    fp_area: int = 1
    outer: Rect = (0, 0, 1, 1)
    act_mask: Optional[np.ndarray] = None   # outer-local bool
    act_area: int = 1
    interior: Rect = (0, 0, 1, 1)
    fp_int: Optional[np.ndarray] = None     # interior-local bool
    fp_int_area: int = 1
    interior_stale: bool = False            # outline grew; re-measure when quiet
    core: Optional[np.ndarray] = None       # bbox-local: the box minus its rim
    core_area: int = 1
    ref_exclude: Optional[np.ndarray] = None  # interior-local: ignore in the
                                              # next comparison (a hand that
                                              # was in the before-picture)
    low_since: Optional[float] = None
    half_since: Optional[float] = None
    pads: int = 0
    reaches: int = 0
    in_reach: bool = False
    on_frames: int = 0
    reach_start_t: float = 0.0
    quiet_since: Optional[float] = None
    ref: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ref_outer: Optional[np.ndarray] = None   # grey crop of outer, same moment
    ref_t: float = 0.0
    geo_t: float = 0.0
    cov: float = 1.0
    act: float = 0.0
    inside: float = 0.0      # movement over the whole inside rectangle
    busy: float = 0.0        # act, or the inside still clearly moving
    # (t, coverage, busy, interior crop, outer crop, outer foreground) for
    # each frame of a reach: the reach is judged on its quietest frame, not on
    # whatever frame the quiet period happened to end on (which may already
    # show the next reach's hand coming in).
    hist: Deque = field(default_factory=lambda: deque(maxlen=90))
    recent_act: Deque = field(default_factory=lambda: deque(maxlen=3))
    # The picture of this box (photos): (t, frame) of the best moments
    # since its last pad. shot_open: at rest, nothing lying over it.
    # shot_leave: after that, nothing lying over it and only a little
    # moving (a hand on its way out). shot_rest: at rest, the next pad
    # lying over it (or not known). shot_old: (t, frame, why, which, when
    # it was put aside) of the one put aside because hands were at work in
    # the box after it, or a pad went in.
    # shot_ring: (t, movement, coverage, frame, nothing lying over it) of its
    # last moments in place.
    shot_open: Optional[Tuple[float, np.ndarray]] = None
    shot_leave: Optional[Tuple[float, np.ndarray]] = None
    shot_rest: Optional[Tuple[float, np.ndarray]] = None
    shot_old: Optional[Tuple[float, np.ndarray, str, str, float]] = None
    open_stale: bool = False                # a lot moved in the box after shot_open
    shot_ring: Deque = field(default_factory=lambda: deque(maxlen=_PHOTO_RING_N))
    calm_since: Optional[float] = None
    stirs: Deque = field(default_factory=lambda: deque(maxlen=3))
    strong_since: Optional[float] = None    # hands at work in the box since
    strong_cov: float = 1.0
    strong_pad: bool = False                # ... or the next pad, sliding in
    stir_peak: float = 0.0                  # the most that moved lately
    stir_t: float = 0.0
    was_clear: bool = False
    sliding_since: Optional[float] = None   # paper showed at the machine: the
    slid: bool = False                      # next pad slides in over the box
    out_since: Optional[float] = None       # ... and hands at work beside its path
    cov_top: float = 0.0                    # the most of its spot it covered
    cov_bbox: Rect = (0, 0, 0, 0)           # ... with this outline
    move_since: Optional[float] = None      # the box itself on the move since
    settle_since: Optional[float] = None    # ... a little, and still again since
    settle_cov: float = 1.0                 # ... covering this much of its spot then
    # A box under the pad (see the module text, 7): it only shows while the
    # pad is pulled away.
    hidden: bool = False
    born_t: float = 0.0                     # when it was found
    seen_t: float = 0.0                     # when it was last actually seen
    gone_since: Optional[float] = None      # its spot shows rollers since
    sides_gone: Optional[float] = None      # ... where it showed beside the pad, since
    resee: Optional[Tuple[float, Rect]] = None   # it shows a different outline since
    cover_since: Optional[float] = None     # hands over it (the pad away) since
    waited: bool = False                    # the usual way had its time to find it
    plain_since: Optional[float] = None     # it shows well on both sides of the pad since
    plain_seen: float = 0.0                 # ... (when it was last seen before that)
    photo_after: float = -1e9        # when its last pad was taken
    reach_t: float = -1e9            # when hands last went to work in it


class StationMonitor:
    """Counts boxes at a packing station, the pads put in each, and the time."""

    def __init__(self, cfg: StationConfig, roi: List[float],
                 frame_shape: Tuple[int, int], debug: bool = False,
                 photos: Union[bool, str] = False):
        self.cfg = cfg
        # photos: also pick one picture of every box as it stood packed and
        # hand it over with the count (CountEvent.photo). True or "open" =
        # the last moment nothing lay over the box, even if a hand was still
        # leaving it; "calm" = only moments with nothing moving at the box.
        if photos not in (False, True, "open", "calm"):
            raise ValueError(f"photos must be False, True, 'open' or 'calm', got {photos!r}")
        self.photos = photos
        self._photo_open = bool(photos) and photos != "calm"
        fh, fw = frame_shape[:2]
        self.fw, self.fh = fw, fh
        scale = min(1.0, cfg.work_width / float(fw))
        self.ww = max(32, int(round(fw * scale)))
        self.wh = max(24, int(round(fh * scale)))
        self.sx = fw / float(self.ww)        # work -> full-frame factors
        self.sy = fh / float(self.wh)

        rx, ry, rw, rh = roi
        x0, y0 = int(round(rx * self.ww)), int(round(ry * self.wh))
        x1 = min(self.ww, int(round((rx + rw) * self.ww)))
        y1 = min(self.wh, int(round((ry + rh) * self.wh)))
        self.roi: Rect = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
        self.roi_mask = np.zeros((self.wh, self.ww), bool)
        self.roi_mask[y0:y1, x0:x1] = True
        self.roi_area = float(self.roi[2] * self.roi[3])

        zx, zy, zw, zh = cfg.zone
        self.zone = (zx * self.ww, zy * self.wh,
                     (zx + zw) * self.ww, (zy + zh) * self.wh)
        self.zone_mask = np.zeros((self.wh, self.ww), bool)
        self.zone_mask[max(0, int(zy * self.wh)):int(round((zy + zh) * self.wh)),
                       max(0, int(zx * self.ww)):int(round((zx + zw) * self.ww))] = True
        self.zone_mask &= self.roi_mask
        self.min_area = cfg.min_box_frac * self.roi_area
        self.max_area = cfg.max_box_frac * self.roi_area
        self._calm_px = _PHOTO_CALM_FRAC * self.ww * self.wh
        self._reach_px = _PHOTO_REACH_FRAC * self.ww * self.wh
        # Where pads come out of the machine. Excluded from everything about
        # the BOX (the paper hanging there is not the box), and watched on
        # its own when pads are counted at the outlet.
        self.outlet: Optional[Rect] = None
        self.outlet_mask: Optional[np.ndarray] = None
        toward = (zx + zw / 2.0, zy + zh / 2.0)
        if cfg.outlet_zone:
            # (which way the pad runs: towards the box — see pad_target)
            toward = pad_target(cfg.zone, cfg.outlet_zone, cfg.outlet_toward)
            self.outlet, self.watch, self.mouth = outlet_windows(
                cfg.outlet_zone, self.ww, self.wh, toward)
            self.mouth_end = outlet_end(cfg.outlet_zone, self.ww, self.wh, toward)
            x0, y0, w_, h_ = self.outlet
            self.outlet_mask = np.zeros((self.wh, self.ww), bool)
            self.outlet_mask[y0:y0 + h_, x0:x0 + w_] = True
            if cfg.pad_method in ("auto", "outlet"):
                lx, ly, lw, lh = outlet_lane(cfg.outlet_zone, self.ww, self.wh, toward)
                self.outlet_mask[max(0, ly):ly + lh, max(0, lx):lx + lw] = True
        # Where the outlet is known, pads are counted there: every pad the
        # machine hands over is one pad, however it is stuffed into the box
        # and however much of the box the hanging paper hides. Without it
        # (or with pad_method: reach) pads are counted per reach into the box.
        self.pad_mode = "outlet" if (cfg.pad_method in ("auto", "outlet")
                                     and self.outlet is not None) else "reach"
        # The pad's path from the machine to the picture edge, and what is
        # beside it. The box being packed stands where the pad comes out;
        # a box under the pad can stand in the packing zone and in the pad's
        # path through it.
        self.under = (self.pad_mode == "outlet" and cfg.count_pads
                      and cfg.boxes_under_pad)
        self.spot_mask: Optional[np.ndarray] = None
        self.side_mask: Optional[np.ndarray] = None
        self.edge_mask: Optional[np.ndarray] = None
        self.band_mask: Optional[np.ndarray] = None
        self.lane_mask: Optional[np.ndarray] = None
        self.path_mask: Optional[np.ndarray] = None
        self._small_px = _UNDER_MIN_FRAC * self.ww * self.wh
        self._band_side = 0.0
        self._band_half = 0.0
        self._path_c = 0.0
        self._upright = True
        if self.pad_mode == "outlet" and cfg.count_pads:
            band = np.zeros((self.wh, self.ww), bool)
            bx, by, bw_, bh_ = outlet_lane(cfg.outlet_zone, self.ww, self.wh, toward,
                                           share=_UNDER_BAND)
            band[max(0, by):by + bh_, max(0, bx):bx + bw_] = True
            lane = np.zeros((self.wh, self.ww), bool)
            lx, ly, lw, lh = outlet_lane(cfg.outlet_zone, self.ww, self.wh, toward)
            lane[max(0, ly):ly + lh, max(0, lx):lx + lw] = True
            stretch = np.zeros((self.wh, self.ww), bool)
            ox, oy, ow, oh = self.outlet
            stretch[oy:oy + oh, ox:ox + ow] = True
            self.band_mask = band
            self.lane_mask = lane
            # (what the path shows on ONE side of a pad lying in it: the
            # strip between the pad and the edge of the path, see _accept)
            pad = np.zeros((self.wh, self.ww), bool)
            px_, py_, pw_, ph_ = outlet_lane(cfg.outlet_zone, self.ww, self.wh, toward,
                                             share=1.0)
            pad[max(0, py_):py_ + ph_, max(0, px_):px_ + pw_] = True
            self._band_side = 0.5 * np.count_nonzero(band & ~pad & self.zone_mask)
            self.spot_mask = (self.zone_mask | (lane & self.roi_mask)) & ~stretch
            self.side_mask = self.zone_mask & ~band & ~stretch
            # how far a point is from the middle of the pad's path
            ys, xs = np.mgrid[0:self.wh, 0:self.ww]
            upright = (abs(toward[1] * self.wh - (oy + oh / 2.0))
                       >= abs(toward[0] * self.ww - (ox + ow / 2.0)))
            self._upright = bool(upright)
            # The pad as wide as it comes, lying askew, with the blur of its
            # movement, all the way from the machine to the picture edge:
            # for telling hands from the pad sliding in.
            wide = np.zeros((self.wh, self.ww), bool)
            wx, wy, ww_, wh_ = outlet_lane(cfg.outlet_zone, self.ww, self.wh, toward,
                                           share=_PHOTO_PATH)
            wide[max(0, wy):wy + wh_, max(0, wx):wx + ww_] = True
            if upright:                          # ... and on through the stretch
                wide[oy:oy + oh, max(0, wx):wx + ww_] = True
            else:
                wide[max(0, wy):wy + wh_, ox:ox + ow] = True
            self.path_mask = wide
            if upright:                          # the pad runs up/down the picture
                self._path_c = ox + ow / 2.0
                self._off_path = np.abs(xs - self._path_c).astype(np.float32)
                self._band_half = 0.5 * _UNDER_BAND * ow
            else:
                self._path_c = oy + oh / 2.0
                self._off_path = np.abs(ys - self._path_c).astype(np.float32)
                self._band_half = 0.5 * _UNDER_BAND * oh
            # ... and the outer ends of what is beside it: where a box
            # sliding along the rollers comes into view and goes out of it
            edge = np.zeros((self.wh, self.ww), bool)
            sy_, sx_ = np.nonzero(self.side_mask)
            if sx_.size:
                if upright:
                    edge[:, :int(sx_.min()) + 2] = True
                    edge[:, int(sx_.max()) - 1:] = True
                else:
                    edge[:int(sy_.min()) + 2, :] = True
                    edge[int(sy_.max()) - 1:, :] = True
            self.edge_mask = edge & self.side_mask
        self.debug = debug
        self._next_sid = 1
        self._clear()

    # -- state -------------------------------------------------------------

    def _clear(self) -> None:
        self.bg_f: Optional[np.ndarray] = None
        self.bg8: Optional[np.ndarray] = None
        self._learn: List[np.ndarray] = []
        self._grays: Deque[np.ndarray] = deque(maxlen=3)
        self._gray_ts: Deque[float] = deque(maxlen=3)
        self._motion_dt = 1.0 / 15.0             # seconds the movement test spans
        self.last_motion: Optional[np.ndarray] = None
        self.fg_since: Optional[np.ndarray] = None
        self.sessions: List[_Session] = []
        self.candidates: List[_Candidate] = []
        self._t0: Optional[float] = None
        self._tr = 0.0
        self._global_since: Optional[float] = None
        self._frame_no = 0
        self.note = ""                       # last decision, for the panel
        self._stable: Optional[np.ndarray] = None
        self._boxlike: Optional[np.ndarray] = None
        self._arm_seen = False
        self._why = ""                       # why what is at the spot is no box
        self._why_since = 0.0
        self._why_logged = ""
        # outlet counting
        self.pad_events: List[_PadOut] = []
        self._o_ref: Optional[np.ndarray] = None    # the paper as it last hung still
        self._o_ref_t = 0.0
        self._o_paper_now = False                   # paper on the stretch, this frame
        self._o_whole_bare = False                  # no paper on any part of it
        self._o_gone_t = 0.0                        # when the stretch last went bare
        self._o_prev = None                         # (picture, t, event) of the pad counted last
        self._o_undo: Optional[_PadOut] = None      # the one pad that still holds photo_undo
        self._o_present = False                     # a pad hangs from the outlet
        self._o_seen_any = False
        self._o_paper_since: Optional[float] = None
        self._o_bare_since: Optional[float] = None
        self._o_burst = False
        self._o_burst_start = 0.0
        self._o_on = 0
        self._o_quiet_since: Optional[float] = None
        self._o_recent: Deque[float] = deque(maxlen=3)
        self._finishing: List[Tuple[_Session, float]] = []
        self._left: Optional[Tuple[float, np.ndarray]] = None   # the last box that left
        self.last_reach: Optional[dict] = None
        self._dbg = None
        self._frame: Optional[np.ndarray] = None    # the camera frame being looked at
        # boxes under the pad
        self._brown: Optional[np.ndarray] = None    # cardboard-coloured, this frame
        self._u_card: Optional[np.ndarray] = None   # cardboard standing still at the spot
        # (since, outline, last seen, outline at first sight)
        self._u_cand: Optional[Tuple[float, Rect, float, Rect]] = None
        # ... and the last look at it with nothing lying over it: (when, frame)
        self._u_shot: Optional[Tuple[float, np.ndarray]] = None
        self._u_empty_since: Optional[float] = None     # the spot seen empty since
        # a box taken for one under the pad that turned out to stand in
        # plain view: (since when it stood there, when it was handed over,
        # its outline)
        self._handover: Optional[Tuple[float, float, Rect]] = None
        self._cardlike: Optional[np.ndarray] = None  # ... and not the empty spot
        # something box-like moving beside the pad, for every frame of the
        # run going on: (t, how far from the pad's path on average, how big,
        # at the outer end of the view, right at the pad's path, where along
        # the pad's path: from, to)
        self._side_run: List[tuple] = []
        self._side_t0: Optional[float] = None
        self._side_gap = 0
        # the last time a box was seen sliding IN from the outer end of the
        # view and under the pad: (from, to, biggest, where along the pad's
        # path: from, to)
        self._side_in: Optional[Tuple[float, float, int, int, int]] = None
        # a box that shows beside the pad as well, first seen uncovered at
        # (when, outline): left to the usual way for a while
        self._u_wait: Optional[Tuple[float, Rect]] = None
        self._small: Optional[np.ndarray] = None    # the reduced picture, this frame
        self._u_bare_t = -1e9                       # when the stretch last went bare
        self._u_bare_end = -1e9                     # ... and when it was last seen bare
        self._u_whole_t = -1e9                      # ... bare from end to end
        self._u_glimpse: Optional[Tuple[float, int, Rect, np.ndarray, float]] = None
        self._last_end_t = -1e9                     # when the last box left

    def reset(self) -> None:
        """Camera restarted: the old picture of the spot can't be trusted."""
        for s in self.sessions:
            log.warning("Box %d abandoned (camera restart), not counted", s.sid)
        self._clear()

    @property
    def learned(self) -> bool:
        return self.bg_f is not None

    def _set_background(self, bg: np.ndarray) -> None:
        self.bg_f = bg.astype(np.float32)
        self.bg8 = np.clip(self.bg_f + 0.5, 0, 255).astype(np.uint8)

    def _crop(self, img: np.ndarray, r: Rect) -> np.ndarray:
        x, y, w, h = r
        return img[y:y + h, x:x + w]

    def to_full(self, r: Rect) -> Rect:
        x, y, w, h = r
        return (int(round(x * self.sx)), int(round(y * self.sy)),
                int(round(w * self.sx)), int(round(h * self.sy)))

    # -- per frame ---------------------------------------------------------

    def update(self, frame: np.ndarray, t: float) -> List[CountEvent]:
        """Process one full-resolution BGR frame taken at time t (seconds).
        Returns the boxes that finished (left the station) this frame.
        With photos on, the frame itself is kept for a while (it may become
        the picture of a box): do not draw on it or reuse its memory."""
        cfg = self.cfg
        if self._t0 is None:
            self._t0 = t
        tr = t - self._t0
        self._tr = tr
        self._frame_no += 1
        self._frame = frame

        if frame.shape[1] != self.ww or frame.shape[0] != self.wh:
            small = cv2.resize(frame, (self.ww, self.wh), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        small = cv2.GaussianBlur(small, (3, 3), 0)
        self._small = small
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self._grays.append(gray)
        self._gray_ts.append(tr)
        self._motion_dt = tr - self._gray_ts[0]

        if self.bg_f is None:
            self._learn.append(small)
            if len(self._learn) >= cfg.learn_frames:
                self._set_background(np.median(np.stack(self._learn), axis=0))
                self._learn = []
                self.last_motion = np.full((self.wh, self.ww), tr, np.float64)
                self.fg_since = np.full((self.wh, self.ww), tr, np.float64)
                log.info("Learned the empty packing spot from %d frames",
                         cfg.learn_frames)
            return []

        motion = cv2.absdiff(gray, self._grays[0]) > cfg.motion_threshold
        motion = cv2.dilate(_as_u8(motion), _K3).astype(bool) & self.roi_mask
        self.last_motion[motion] = tr
        still = (tr - self.last_motion) >= cfg.still_seconds

        fg_raw, fg = foreground(small, self.bg_f, self.bg8,
                                cfg.diff_threshold, cfg.suppress_shadows)
        fg_raw &= self.roi_mask
        fg = cv2.morphologyEx(_as_u8(fg), cv2.MORPH_OPEN, _K3).astype(bool)
        fg &= self.roi_mask
        if self.outlet_mask is not None:
            if self.pad_mode == "outlet" and cfg.count_pads:
                self._outlet_update(tr, frame, small, motion)
            # The paper is never part of a box: not on the stretch between
            # machine and box, and not in the pad's lane through the box.
            # (Its movement is not masked: the box's own reach measure
            # already leaves it out, and a hand at the paper must still keep
            # a reach open and keep the box's first picture clean.)
            fg &= ~self.outlet_mask
        self.fg_since[~fg] = tr
        stable = fg & still
        self._stable = stable
        # What can be (part of) a box: in brown mode only cardboard-coloured
        # foreground. The packer's dark clothes right next to the box, the
        # grey floor showing where someone stood before — none of that is.
        brown = brown_mask(small) if (cfg.box_color == "brown" or self.under) else None
        self._brown = brown
        cardlike = (fg & cv2.dilate(_as_u8(brown), _K5).astype(bool)
                    if brown is not None else None)
        boxlike = cardlike if cfg.box_color == "brown" else fg
        self._boxlike = boxlike
        self._cardlike = cardlike
        if self.under:
            self._under_observe(tr, motion)

        events: List[CountEvent] = []
        for s in list(self.sessions):
            if s.hidden:
                ev = self._update_hidden(s, tr, motion)
            else:
                ev = self._update_session(s, tr, small, gray, fg, motion, stable)
            if ev is not None:
                events.append(ev)
        for s, deadline in list(self._finishing):
            # Waiting for the last pad of a box that has already left.
            if not self._o_burst or tr >= deadline:
                self._finishing.remove((s, deadline))
                ev = self._count_box(s)
                if ev is not None:
                    events.append(ev)
        self._update_candidates(tr, small, gray, fg, stable, motion)
        if self.under and not self.sessions:
            self._under_look(tr)
        self._maintain_background(tr, small, fg_raw, still)
        if self.debug:
            self._dbg = (fg, stable, motion)
        return events

    # -- sessions ----------------------------------------------------------

    def _set_interior(self, s: _Session) -> None:
        # The inside of the box, where pads land: its outline shrunk past the
        # spread flaps and the rim. Deliberately the whole rectangle, not just
        # the box-coloured part: the pad hanging from the machine covers part
        # of the box from the camera's point of view, and a pad stuffed under
        # it is only visible as the hanging pad being torn off and replaced.
        x, y, w, h = s.bbox
        ins = int(round(self.cfg.interior_inset_frac * min(w, h)))
        iw, ih = max(4, w - 2 * ins), max(4, h - 2 * ins)
        s.interior = (x + (w - iw) // 2, y + (h - ih) // 2, iw, ih)
        s.fp_int = np.ones((ih, iw), bool)
        s.fp_int_area = iw * ih
        s.interior_stale = False

    def _set_geometry(self, s: _Session, bbox: Rect, fp: np.ndarray,
                      keep_interior: bool = False) -> None:
        x, y, w, h = (int(v) for v in bbox)
        s.bbox = (x, y, w, h)
        s.fp = np.ascontiguousarray(fp, dtype=bool)
        s.fp_area = max(1, int(np.count_nonzero(s.fp)))
        m = max(3, int(0.08 * max(w, h)))
        s.outer = expand_rect(s.bbox, m, self.ww, self.wh)
        ox, oy, ow, oh = s.outer
        act = np.zeros((oh, ow), np.uint8)
        act[y - oy:y - oy + h, x - ox:x - ox + w] = s.fp
        # Reaches are measured on the box itself, a little inside its edge:
        # the paper hanging from the machine right next to the box sways and
        # grows, and that motion must not hold a reach open.
        s.act_mask = cv2.erode(act, _K5).astype(bool)
        if np.count_nonzero(s.act_mask) < 0.3 * s.fp_area:
            s.act_mask = act.astype(bool)        # thin outline: keep it whole
        s.act_area = max(1, int(np.count_nonzero(s.act_mask)))
        if keep_interior and s.fp_int is not None:
            # Mid-reach: keep comparing the same rectangle; it is re-measured
            # at the next quiet moment.
            s.interior_stale = True
        else:
            self._set_interior(s)
        # The core of the box: whether the BOX moved is judged on this, so a
        # torn-off pad or a flap at the edge of the outline cannot make every
        # reach look like a shove.
        k = max(1, int(0.12 * min(w, h)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        core = cv2.erode(_as_u8(s.fp), ker).astype(bool)
        s.core = core if np.count_nonzero(core) >= 0.2 * s.fp_area else s.fp
        s.core_area = max(1, int(np.count_nonzero(s.core)))
        s.ref_exclude = None
        s.hist.clear()

    def _update_session(self, s: _Session, tr: float, small: np.ndarray,
                        gray: np.ndarray, fg: np.ndarray, motion: np.ndarray,
                        stable: np.ndarray) -> Optional[CountEvent]:
        cfg = self.cfg
        x, y, w, h = s.bbox
        s.cov = float(np.count_nonzero(fg[y:y + h, x:x + w] & s.fp)) / s.fp_area
        ox, oy, ow, oh = s.outer
        s.act = float(np.count_nonzero(
            motion[oy:oy + oh, ox:ox + ow] & s.act_mask)) / s.act_area
        # The inside of the box as a whole, including where the paper hanging
        # from the machine covers it (left out of act). A hand tearing a pad
        # off there and carrying it into the box moves a lot of it; the
        # hanging pad swaying moves only its edges. This only keeps a reach
        # open — it never starts one.
        ix, iy, iw, ih = s.interior
        s.inside = float(np.count_nonzero(motion[iy:iy + ih, ix:ix + iw])) / max(1, iw * ih)
        s.busy = max(s.act, s.inside / _INSIDE_HOLD)
        s.recent_act.append(s.busy)

        if tr - s.start_t > cfg.max_session_seconds:
            log.warning("Box %d has been at the station for over %.0f s; "
                        "treating it as part of the background, not counted",
                        s.sid, cfg.max_session_seconds)
            self.note = "gave up on an object that never left the spot"
            self.sessions.remove(s)
            region = np.zeros((self.wh, self.ww), bool)
            region[y:y + h, x:x + w] = s.fp
            self.bg_f[region] = small[region]
            self.bg8 = np.clip(self.bg_f + 0.5, 0, 255).astype(np.uint8)
            return None

        if s.cov >= cfg.present_cover:
            s.last_present_t = tr
        if s.cov < _HALF_GONE:
            if s.half_since is None:
                s.half_since = tr
        else:
            s.half_since = None
        half_gone = s.half_since is not None and tr - s.half_since >= _HALF_GONE_S
        if s.cov < cfg.depart_cover or half_gone:
            if s.low_since is None:
                s.low_since = tr
            if tr - s.low_since >= cfg.depart_seconds or half_gone:
                # Gone. Counted right away: on a conveyor the next box can be
                # on the spot a second later and must start its own session.
                if s.in_reach and cfg.count_pads and self.pad_mode == "reach":
                    self._settle_hurried_reach(s)
                log.info("Box %d left the spot", s.sid)
                return self._finish(s)
        else:
            s.low_since = None

        if cfg.count_pads and self.pad_mode == "reach":
            self._reach_fsm(s, tr, gray, fg)
        else:
            # Pads are counted at the outlet; "hand in box" is just for show.
            s.in_reach = s.act >= cfg.reach_start_motion
            if self.pad_mode == "outlet":
                s.pads = self._outlet_pads_for(s, tr) * cfg.pieces_per_visit
        if self.photos:
            self._photo_step(s, tr, motion)
        if not s.in_reach:
            self._refresh_geometry(s, tr, gray, stable)
        return None

    def _finish(self, s: _Session) -> Optional[CountEvent]:
        self.sessions.remove(s)
        if self.photos:
            self._photo_not_its_pad(s)
        # (What was seen before this one left — a box sliding in under the
        # pad, one waited for — was not the next box.)
        self._last_end_t = max(self._last_end_t, s.last_present_t)
        self._u_cand = self._u_glimpse = self._u_wait = self._u_shot = None
        was = np.zeros((self.wh, self.ww), bool)
        x, y, w, h = s.bbox
        was[y:y + h, x:x + w] = s.fp
        self._left = (s.last_present_t, was)         # where it stood, until when
        if (self.pad_mode == "outlet" and self.cfg.count_pads and self._o_burst
                and s.start_t - _OUTLET_PRE_S <= self._o_burst_start <= s.last_present_t):
            # A pad was being taken as the box left (the packer pushed it on
            # straight after the last pad): wait for the outlet to settle so
            # that pad is counted for this box.
            self._finishing.append((s, self._tr + _OUTLET_WAIT_S))
            return None
        return self._count_box(s)

    def _count_box(self, s: _Session) -> Optional[CountEvent]:
        cfg = self.cfg
        if self.pad_mode == "outlet" and cfg.count_pads:
            n = 0
            for e in self.pad_events:
                if e.credited is None and self._outlet_window(s, e):
                    e.credited = s.sid
                    n += 1
            s.pads = n * cfg.pieces_per_visit
        dur = max(0.0, s.last_present_t - s.start_t)
        # (a box found under the pad and packed with a pad may be quick; one
        # that got no pad at all must have stood there like any other)
        need = (min(cfg.min_pack_seconds, _UNDER_MIN_PACK_S) if s.hidden and s.pads > 0
                else cfg.min_pack_seconds)
        if dur < need:
            log.info("Not counted: something stood at the spot only %.1f s "
                     "(station.min_pack_seconds is %.1f)", dur, cfg.min_pack_seconds)
            self.note = f"not counted: at the spot only {dur:.1f} s"
            for e in self.pad_events:
                if e.credited == s.sid:          # its pads go to the box that follows
                    e.credited = None
            return None
        self._last_end_t = max(self._last_end_t, s.last_present_t)
        if (cfg.count_pads and cfg.expected_pieces > 0
                and s.pads != cfg.expected_pieces):
            log.warning("Box left with %d pads, expected %d",
                        s.pads, cfg.expected_pieces)
        ev = CountEvent(ts=time.time(), track_id=s.sid, bbox=self.to_full(s.bbox),
                        area=float(s.fp_area * self.sx * self.sy), direction=0,
                        pieces=s.pads if cfg.count_pads else None,
                        pack_seconds=dur)
        log.info("Box counted: %s, packed in %.1f s (%d reaches)",
                 _pads(s.pads), dur, s.reaches)
        if self.photos:
            ev.photo, ev.photo_note, shot_t = self._photo_pick(s)
            if ev.photo is None:
                log.info("No picture of this box: it was never seen in place")
            else:
                log.info("Picture of the box: %s (taken %.1f s before it left)",
                         ev.photo_note, max(0.0, s.last_present_t - shot_t))
        self.note = (f"box counted: {_pads(s.pads)}, packed in {dur:.1f} s"
                     if cfg.count_pads else f"box counted: packed in {dur:.1f} s")
        return ev

    # -- a box under the pad ------------------------------------------------------

    def _under_observe(self, tr: float, motion: np.ndarray) -> None:
        """What this frame shows of a box that stands under the pad: the
        cardboard standing still at the spot (only while the pad is away),
        and whether something box-like is on the move beside the pad."""
        # 1. The spot as it is, while no pad lies between machine and box —
        #    and while the next one is coming out but has not got there yet:
        #    what has stood still since before it came is not that pad.
        self._u_card = None
        still = None
        plain = any(not s.hidden for s in self.sessions)     # a box in plain view
        if not self._o_paper_now:
            if self._o_bare_since is not None:
                self._u_bare_t = self._o_bare_since
            self._u_bare_end = tr
            if self._o_whole_bare:
                self._u_whole_t = tr
            if not plain:
                still = (tr - self.last_motion) >= _UNDER_STILL_S
        elif (self._o_paper_since is not None
                and tr - self._o_paper_since <= _UNDER_CLOSE_S
                # (a pad that was seen coming: the stretch was bare for a
                # moment, until just now — not one that lay there all along)
                and self._u_bare_end - self._u_bare_t >= _UNDER_OPEN_S - 1e-6
                and self._o_paper_since - self._u_bare_end <= 0.25 and not plain):
            still = ((self.last_motion < self._o_paper_since)
                     & ((tr - self.last_motion) >= _UNDER_STILL_S))
        if still is not None:
            card = _as_u8(self._brown & self.spot_mask & still)
            self._u_card = cv2.morphologyEx(card, cv2.MORPH_OPEN, _K3)

        # 2. Beside the pad's path. A box that stands under the pad cannot
        #    get there, or away, without crossing this part of the picture.
        if plain:
            self._side_run, self._side_t0 = [], None
            return
        hid = next((s for s in self.sessions if s.hidden), None)
        side = self._cardlike & self.side_mask
        # (as big as a good part of the box that stands there; with none
        # known, as the smallest box — a hand alone is smaller)
        need = (max(_UNDER_PASS * hid.fp_area, 0.5 * self._small_px) if hid is not None
                else self._small_px)
        thin = 0.7 * self._small_px ** 0.5       # a strip is the pad's edge, not a box
        if self._side_run:
            # (what is already being followed, down to less of it: a box
            # going in under the pad, or out of the picture, shows less and
            # less)
            need, thin = 0.6 * need, 0.6 * thin
        moving, at_end = None, False
        # (how close to the pad's path counts as "right at it": as close as
        # anything beside it can show at all)
        near = self._band_half + _UNDER_NEAR
        if hid is not None:
            # (Not the box itself where it stands. Its outline and no more:
            # beside a box half as wide as the view, every pixel of room
            # counts for seeing it go.)
            x, y, w, h = expand_rect(hid.bbox, 3, self.ww, self.wh)
            a0, a1 = (x, x + w) if self._upright else (y, y + h)
            near = max(near, max(abs(a0 - self._path_c), abs(a1 - self._path_c)) + _UNDER_NEAR)
            # ... and no more than half of what the view can show beside
            # this box at all, level with it, on its roomier side: beside a
            # box nearly as wide as the view there is little room left.
            room = self.side_mask.copy()
            room[y:y + h, x:x + w] = False
            bx, by, bw, bh = hid.bbox
            if self._upright:
                room[:by], room[by + bh:] = False, False
                one = int(np.count_nonzero(room[:, :int(self._path_c)]))
            else:
                room[:, :bx], room[:, bx + bw:] = False, False
                one = int(np.count_nonzero(room[:int(self._path_c)]))
            cap = 0.5 * max(one, int(np.count_nonzero(room)) - one)
            need = max(0.5 * self._small_px, min(need, cap))
            if self._side_run:
                need = max(0.3 * self._small_px, min(need, 0.6 * cap))
        if np.count_nonzero(side) >= min(need, self._small_px):
            if hid is not None:
                side = side.copy()
                side[y:y + h, x:x + w] = False
            m = cv2.morphologyEx(_as_u8(side), cv2.MORPH_OPEN, _K3)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            x0, y0, rw, rh = self.roi
            for i in range(1, n):
                bx, by, bw, bh = (int(v) for v in stats[i, :4])
                if min(bw, bh) < thin:
                    continue
                piece = labels == i
                # (What is cut off by the outer end of the view is a box
                # coming into the picture, or going out of it: followed from
                # the size of the smallest box on — and one already being
                # followed down to its last sliver — so that it is seen
                # there in part.)
                least = need
                ends = bool(np.any(piece & self.edge_mask))
                if ends:
                    least = min(need, (0.3 if self._side_run else 1.0) * self._small_px)
                if stats[i, cv2.CC_STAT_AREA] < least:
                    continue
                if bx <= x0 or by <= y0 or bx + bw >= x0 + rw or by + bh >= y0 + rh:
                    piece = self._without_arms(piece)      # an arm reaching in
                    if piece is None or np.count_nonzero(piece) < least:
                        continue
                # ... and on the move: a box standing beside the pad is in
                # plain view and found the usual way.
                if np.count_nonzero(piece & motion) >= 0.1 * np.count_nonzero(piece):
                    moving = piece if moving is None else (moving | piece)
                    # (at the outer end as it was found: cutting an "arm"
                    # off a box half out of view takes it off that end)
                    at_end = at_end or ends
        if moving is not None:
            off = self._off_path[moving]
            ys, xs = np.nonzero(moving)
            along = ys if self._upright else xs
            self._side_run.append((tr, float(off.mean()), int(off.size), at_end,
                                   bool(off.min() <= near),
                                   int(along.min()), int(along.max()) + 1))
            if len(self._side_run) > 240:        # (something keeps moving there)
                del self._side_run[:-180]
            self._side_gap = 0
            self._side_t0 = self._side_run[0][0]
            arrival = self._side_arrival()
            if arrival is not None:
                self._side_in = arrival
        elif self._side_run:
            self._side_gap += 1
            # (a frame or two may fail the test — or a few more at the
            # camera's full frame rate: the same time)
            if self._side_gap > 2 and tr - self._side_run[-1][0] >= _UNDER_GAP_S - 1e-6:
                self._side_run, self._side_t0 = [], None

    def _without_arms(self, piece: np.ndarray) -> Optional[np.ndarray]:
        """_strip_arms for a small box: judged on its outline filled in. From
        above an open box is a rim around something darker, with gaps where
        its inside is in shadow — an arm is solid. Without this a small box
        half out of the picture has no part fat enough to pass for a box."""
        cnts, _ = cv2.findContours(_as_u8(piece), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros(piece.shape, np.uint8)
        cv2.drawContours(solid, cnts, -1, 1, cv2.FILLED)
        kept = self._strip_arms(solid.astype(bool))
        return None if kept is None else (piece & kept)

    def _side_seen(self) -> Optional[Tuple[bool, int]]:
        """The run of something box-like moving beside the pad, if it is a
        BOX sliding under the pad or out from under it: (it ended coming
        towards the pad, its biggest size) — else None. Such a run
        - goes on for a moment (two frames at the very least),
        - was at the outer end of the view on its way, showing only in part
          there — where a box comes into the picture and goes out of it —
          and
        - was right at the pad's path showing only in part: coming out from
          under the pad, or going in under it.
        A pad being bunched up beside the box, an arm, a box waiting beside
        the pad or taken away from there, someone walking by further up: all
        of them move there too, and none of them does all three."""
        run = self._side_run
        if len(run) < 2 or run[-1][0] - run[0][0] < _UNDER_PASS_S - 1e-6:
            return None
        top = max(r[2] for r in run)
        # (a pad bunched up beside the box may touch the outer end of the
        # view too — whole, not cut off by it)
        if not any(r[3] and r[2] <= 0.8 * top for r in run):
            return None
        if not any(r[4] and r[2] <= 0.8 * top for r in run):
            return None
        # Which way it went is judged on how the run ended: where one box is
        # pushed out by the next, it starts with a box leaving and ends with
        # one coming.
        tail = [r for r in run if r[0] >= run[-1][0] - 0.4]
        k = max(1, len(tail) // 2)
        first = float(np.median([r[1] for r in tail[:k]]))
        last = float(np.median([r[1] for r in tail[-k:]]))
        return (len(tail) >= 2 and last < first - 1.5), top

    def _side_passage(self, tr: float, s: _Session) -> bool:
        """A box is sliding out from under the pad, or the next one in under
        it, at the place of this box."""
        if self._side_seen() is None:
            return False
        run = self._side_run
        lo, hi = min(r[5] for r in run), max(r[6] for r in run)
        x, y, w, h = s.bbox
        b0, b1 = (y, y + h) if self._upright else (x, x + w)
        return min(hi, b1) - max(lo, b0) >= 0.5 * min(hi - lo, b1 - b0)

    def _side_arrival(self) -> Optional[Tuple[float, float, int, int, int]]:
        """The run going on, if it is a box sliding IN under the pad: (since
        when — from where it was furthest out — until, its biggest size,
        where along the pad's path)."""
        seen = self._side_seen()
        if seen is None or not seen[0]:
            return None
        run = self._side_run
        # ... and it went in under the pad at the end
        tail = [r for r in run if r[0] >= run[-1][0] - 0.4]
        if not any(r[4] and r[2] <= 0.8 * seen[1] for r in tail):
            return None
        since = max(run, key=lambda r: r[1])[0]
        return (since, run[-1][0], seen[1],
                min(r[5] for r in tail), max(r[6] for r in tail))

    def _slid_in(self, tr: float, size: float, at: Optional[Rect] = None
                 ) -> Optional[float]:
        """When a box of about this size was last seen sliding in under the
        pad — at the place `at`, if given — since the box before left; or
        None. (Remembered apart from whatever moved beside the pad later.)"""
        last = self._side_in
        if (last is None or last[1] <= self._last_end_t
                or tr - last[1] > _UNDER_IN_S or last[2] < _UNDER_PASS * size):
            return None
        if at is not None:
            x, y, w, h = at
            b0, b1 = (y, y + h) if self._upright else (x, x + w)
            if min(last[4], b1) - max(last[3], b0) < 0.5 * min(last[4] - last[3], b1 - b0):
                return None
        return max(last[0], self._last_end_t)

    def _spot_box(self, card: np.ndarray, near: Optional[Rect] = None,
                  glimpse: bool = False) -> Optional[Tuple[Rect, np.ndarray, int]]:
        """The biggest box-like piece of cardboard standing at the spot:
        (outline rectangle, mask, area), or None. near: the box already known
        there — only what overlaps it, and half the size will do. glimpse:
        a part of a box will do."""
        m = cv2.morphologyEx(card, cv2.MORPH_CLOSE, _K7)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        need = 0.5 * self._small_px if near is not None else self._small_px
        thin = 0.7 * self._small_px ** 0.5       # a strip is a pad's edge, not a box
        if glimpse:
            need, thin = _UNDER_GLIMPSE * self._small_px, 0.5 * thin
        x0, y0, rw, rh = self.roi
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bx, by, bw, bh = (int(v) for v in stats[i, :4])
            if area < need or min(bw, bh) < thin or (best is not None and area <= best[2]):
                continue
            if near is not None and rect_iou((bx, by, bw, bh), near) <= 0.0:
                continue
            piece = labels == i
            # under the pad: a good part of it lies in the pad's path
            if near is None and np.count_nonzero(piece & self.band_mask) < 0.3 * area:
                continue
            # ... and the pad was pulled away over it, or it came since: a
            # pad that lies there all along — an arm in front of it at the
            # machine makes the stretch look bare — has not moved.
            if near is None and (np.count_nonzero(piece & (self.last_motion >= self._u_bare_t - 1.0))
                                 < 0.5 * area):
                continue
            if bx <= x0 or by <= y0 or bx + bw >= x0 + rw or by + bh >= y0 + rh:
                piece = self._without_arms(piece)          # a bare arm resting there
                if piece is None:
                    continue
                area = int(np.count_nonzero(piece))
                ys, xs = np.nonzero(piece)
                if area < need or xs.size == 0:
                    continue
                bx, by = int(xs.min()), int(ys.min())
                bw, bh = int(xs.max()) - bx + 1, int(ys.max()) - by + 1
            best = ((bx, by, bw, bh), piece, area)
        return best

    def _usual_way(self, tr: float, checked: bool = False) -> bool:
        """Something in the pad's path is being found the usual way right
        now (checked: it is up for its check this very frame). A box that
        stands beside the pad's path does not count: it is not the box being
        packed, and never becomes one where it stands."""
        for c in self.candidates:
            if c.label == -1 or (checked and (tr < c.rejected_until
                                              or c.area < self.min_area)):
                continue
            x, y, w, h = c.bbox
            if self.band_mask[y:y + h, x:x + w].any():
                return True
        return False

    @staticmethod
    def _moved_on(was: Rect, now: Rect) -> bool:
        """The outline has moved along since it was first seen: both its
        edges went the same way. (Growing — more of a box showing as pad and
        hands get out of the way — or one edge hidden by a hand is not
        moving.)"""
        for a0, a1, b0, b1 in ((was[0], was[0] + was[2], now[0], now[0] + now[2]),
                               (was[1], was[1] + was[3], now[1], now[1] + now[3])):
            if (b0 > a0 + 2 and b1 > a1 + 2) or (b0 < a0 - 2 and b1 < a1 - 2):
                return True
        return False

    def _under_look(self, tr: float) -> None:
        """No box is known: is one standing at the spot, under the pad? Looked
        for while the pad is away, and until the next one has come."""
        card = self._u_card
        coming = self._o_paper_now                   # the next pad is on its way
        found = part = None
        if self._u_wait is not None and tr - self._u_wait[0] > 120.0:
            self._u_wait = None
        if self._handover is not None and tr - self._handover[1] > _UNDER_PLAIN_S + 1.0:
            self._handover = None
        # The spot seen empty for a moment (no pad lying there, and nothing
        # cardboard- or paper-coloured in the pad's path, still or moving —
        # hands putting a pad into a small box hide the box, but not the
        # pad): whatever was waited for, or seen sliding in under the pad,
        # has gone again.
        if (card is None or coming or self.candidates
                or np.count_nonzero(self._brown & self.spot_mask & self.band_mask)
                >= _UNDER_GLIMPSE * self._small_px):
            self._u_empty_since = None
        elif self._u_empty_since is None:
            self._u_empty_since = tr
        elif tr - self._u_empty_since >= 0.5:
            self._u_wait = None
            if self._side_in is not None and self._side_in[1] < self._u_empty_since:
                self._side_in = None
        if card is not None:
            if not coming and tr - self._u_bare_t < _UNDER_OPEN_S - 1e-6:
                return                               # the pad's tail is still passing
            if self._usual_way(tr, checked=True):
                return               # a box in plain view is being checked the usual way
            if np.count_nonzero(card) >= _UNDER_GLIMPSE * self._small_px:
                found = self._spot_box(card)
                part = found if found is not None else self._spot_box(card, glimpse=True)
            if part is not None:
                # (what was seen of it so far: when last, how often, the most
                # of it, since when)
                g = self._u_glimpse
                if g is None or tr - g[0] > 0.5:
                    g = (tr, 0, part[0], part[1], self._u_bare_t)
                if part[2] < int(np.count_nonzero(g[3])):
                    part = (g[2], g[3], 0)               # keep the bigger
                self._u_glimpse = (tr, g[1] + 1, part[0], part[1], g[4])
        if part is None and (card is None or coming):
            # Nothing shows any more, and the next pad is there. Where it
            # follows at once, a box is uncovered for an instant only, a hand
            # still in it, and was never seen whole: a part of it seen a few
            # times is enough then — if a box was seen sliding in under the
            # pad there since the last one left, and none is being found the
            # usual way.
            g = self._u_glimpse
            if (g is not None and g[1] >= _UNDER_GLIMPSE_N and tr - g[0] <= 0.3
                    and not self._usual_way(tr)
                    and np.count_nonzero(g[3] & self.zone_mask & ~self.band_mask) < self.min_area
                    and self._slid_in(tr, self._small_px, g[2]) is not None):
                self._start_hidden(tr, g[2], g[3], max(g[4], tr - 0.5), "glimpsed")
            elif card is None:
                self._u_cand = self._u_glimpse = self._u_shot = None
            return
        if found is None:
            if self._u_cand is not None and tr - self._u_cand[2] > 0.3:
                self._u_cand = self._u_shot = None
            return
        bbox, comp, area = found
        # ... the same outline for a moment: while the pad and the hands get
        # out of the way, more and more of the box shows. (Not one that
        # moves along: a box still sliding, its flat inside looking still.)
        cand = self._u_cand
        if (cand is None or rect_iou(bbox, cand[1]) < 0.7
                or self._moved_on(cand[3], bbox)):
            self._u_cand = (tr, bbox, tr, bbox)
            self._u_shot = None
            return
        first = cand[0]
        self._u_cand = (first, bbox, tr, cand[3])
        # (Its picture meanwhile: until it is made sure of, the next pad may
        # be back over it — and this was the last look at the open box.)
        if (self.photos and self._photo_open and self._frame is not None
                and self._view_clear(bbox)):
            self._u_shot = (tr, self._frame)
        if tr - first < _UNDER_SEE_S - 1e-6:
            return
        # A box that shows well beside the pad is found the usual way, within
        # a second or so of standing still — judged by what shows beside the
        # pad's whole path: with a pad lying on it, that is all the usual way
        # has to go by. Only if that has not happened a good while after it
        # was first seen uncovered (it is taken for too big, or for an arm)
        # is it taken from here — at a later pad if need be: one uncovering
        # is over sooner than that.
        # (A box cut off by the outer end of the view, where boxes come in,
        # may still be coming in: what shows of it so far says nothing.)
        beside = int(np.count_nonzero(comp & self.zone_mask & ~self.band_mask))
        waited = False
        if (beside >= self.min_area or bool(np.any(comp & self.edge_mask))
                # (... nor is a part of the box that was just left to the
                # usual way, a hand over the rest of it, a box under the pad)
                or (self._handover is not None
                    and rect_iou(bbox, self._handover[2]) > 0.0)):
            if self._u_wait is None or rect_iou(bbox, self._u_wait[1]) < 0.5:
                self._u_wait = (first, bbox)
            if tr - self._u_wait[0] < _UNDER_PLAIN_S - 1e-6:
                return
            waited = True
        elif (not coming and tr - first < _UNDER_SURE_S - 1e-6
              and self._cardlike is not None
              and self._shows_plain(self._cardlike & self.zone_mask)):
            # No pad on its way yet, and cardboard on both sides of the
            # pad's path — not all of it standing still yet: a big box that
            # has only just stopped shows more of itself in a moment. (A
            # box under the pad has rollers beside it, and may be open for
            # no longer than this before hands are over it.)
            return
        if (self._u_whole_t < self._u_bare_t
                and self._slid_in(tr, float(area), bbox) is None):
            # Paper still lies on the far part of the stretch, and no box was
            # seen coming: this may be the pad itself, pulled back a little
            # and left lying. (A box seen sliding in may stand that close to
            # the machine.)
            return
        # (it stood there before the pad was pulled — unless the stretch has
        # been bare for long: then it came about when it was first seen)
        # ... and something was over it for a while after the pad's tail had
        # gone, before it showed like this: hands, putting that pad in.
        self._start_hidden(tr, bbox, comp, max(self._u_bare_t, first - 0.5), "seen",
                           waited, self._u_shot)

    def _start_hidden(self, tr: float, bbox: Rect, comp: np.ndarray, since: float,
                      how: str, waited: bool = False,
                      shot: Optional[Tuple[float, np.ndarray]] = None) -> None:
        """A box stands under the pad. It came when something box-like was
        last seen sliding in beside the pad; if that was not seen, as the pad
        was pulled."""
        self._u_cand = self._u_glimpse = self._u_wait = self._u_shot = None
        came = self._slid_in(tr, float(np.count_nonzero(comp)), bbox)
        start = since if came is None else min(since, came)
        if self._handover is not None:
            # (the box that was left to the usual way a moment ago, and not
            # taken by it: it stood there since it was first found)
            if rect_iou(bbox, self._handover[2]) > 0.0:
                start = min(start, self._handover[0])
            self._handover = None
        box = _Session(sid=self._next_sid, start_t=start, last_present_t=tr,
                       hidden=True, born_t=tr, seen_t=tr, waited=waited)
        self._next_sid += 1
        x, y, w, h = bbox
        self._set_geometry(box, bbox, comp[y:y + h, x:x + w])
        box.cov = 1.0
        box.photo_after = since          # (the pad that uncovered it goes in now)
        if shot is not None and shot[0] >= since + _PHOTO_PAD_IN_S - 1e-6:
            # (seen with nothing lying over it since)
            box.shot_leave = (shot[0], shot[1], False)
        self.sessions.append(box)
        self._side_run, self._side_t0 = [], None
        log.info("Box under the pad, %s as the pad was pulled out (%.0f%% of the view)",
                 how, 100.0 * box.fp_area / self.roi_area)
        self.note = "box found under the pad"

    def _update_hidden(self, s: _Session, tr: float, motion: np.ndarray
                       ) -> Optional[CountEvent]:
        """One frame of a box that stands under the pad."""
        cfg = self.cfg
        if tr - s.start_t > cfg.max_session_seconds:
            log.warning("The box under the pad has been there for over %.0f s: "
                        "taken to have left when it was last seen",
                        cfg.max_session_seconds)
            s.last_present_t = min(tr, s.seen_t + _UNDER_SEEN_S)
            return self._finish(s)
        x, y, w, h = s.bbox
        s.cov, s.in_reach = 1.0, False
        card = self._u_card
        if (card is not None and not self._o_paper_now
                and tr - self._u_bare_t < _UNDER_OPEN_S - 1e-6):
            card = None                          # the pad's tail is still passing
            looked = False
        else:
            looked = card is not None
        seen = covered = False
        was_seen = s.seen_t
        plain = None                 # a box in plain view here: (outline, itself)
        if looked:
            # The pad is away: the box shows, or its spot does.
            found = self._spot_box(card, near=expand_rect(s.bbox, 3, self.ww, self.wh))
            if found is not None:
                seen = True
                s.seen_t = s.last_present_t = tr
                s.gone_since = None
                bbox, comp, _ = found
                if not s.waited and self._shows_plain(comp):
                    plain = (bbox, comp)
                if rect_iou(bbox, s.bbox) >= 0.8:
                    s.resee = None
                elif (self._o_paper_now
                      and bbox[2] * bbox[3] < 0.8 * s.bbox[2] * s.bbox[3]):
                    # (less of it showing while the next pad comes over it
                    # is the pad hiding it, not its outline)
                    s.resee = None
                elif s.resee is None or rect_iou(bbox, s.resee[1]) < 0.7:
                    s.resee = (tr, bbox)
                elif tr - s.resee[0] >= _UNDER_SEE_S - 1e-6:
                    # It shows a different outline now, and steadily: more
                    # of it than at first sight (the pad and the hands were
                    # still in the way), or less (part of what was taken
                    # for it was the pad).
                    bx, by, bw, bh = bbox
                    self._set_geometry(s, bbox, comp[by:by + bh, bx:bx + bw])
                    s.resee = None
            else:
                s.resee = None
                still = (tr - self.last_motion[y:y + h, x:x + w]) >= _UNDER_STILL_S
                bare = int(np.count_nonzero(~self._brown[y:y + h, x:x + w] & still & s.fp))
                if bare >= _UNDER_BARE * s.fp_area and self._like_around(s):
                    if s.gone_since is None:
                        s.gone_since = tr
                    elif tr - s.gone_since >= _UNDER_GONE_S - 1e-6:
                        log.info("Box %d (under the pad) has left: its spot is empty", s.sid)
                        # (When it left was not seen: no later than this, and
                        # not long after it was last seen — a pad pulled out
                        # over the empty spot since is not one of its pads.)
                        s.last_present_t = min(s.gone_since, s.seen_t + _UNDER_SEEN_S)
                        return self._finish(s)
                else:
                    s.gone_since = None
                    covered = True       # neither the box nor the rollers
        else:
            s.gone_since = s.resee = None
        # A box that shows well on both sides of the pad's path is in plain
        # view after all (it had only just stopped when it was taken for one
        # under the pad, and did not show whole): it is left to the usual
        # way, which follows it better. Seen while the pad is away — or
        # with the pad lying: a box under it shows nothing beside it then,
        # a big one its two sides, a moment after it has stopped.
        if not s.waited:
            if plain is None:
                plain = self._standing_plain()
            if plain is None:
                s.plain_since = None
            elif s.plain_since is None:
                s.plain_since, s.plain_seen = tr, was_seen
            elif tr - s.plain_since >= _UNDER_SURE_S - 1e-6:
                return self._hand_over(s, tr, plain[0], plain[1])
        # (The pad away, and not the box showing but something over it —
        # hands, and the pad they put in: the pictures so far no longer show
        # the box as it is. Not if it begins while paper shows at the
        # machine again: what comes over the box then is the next pad.)
        if not (looked and not seen and covered):
            s.cover_since = None
        elif s.cover_since is None:
            if not self._o_paper_now:        # (it does not begin with the next pad)
                s.cover_since = tr
        elif self.photos and tr - s.cover_since >= _PHOTO_REACH_S - 1e-6:
            self._photo_outdate(s, tr, "from before the last reach into the box")
        # A box a little wider than the pad shows on both sides of the pad's
        # path, pad or no pad. The rollers back in both places: it has left.
        # (Beside a box nearly as wide as the view there is little room to
        # see it slide out.)
        if self._sides_bare(s, tr):
            if s.sides_gone is None:
                s.sides_gone = tr
            elif tr - s.sides_gone >= _UNDER_GONE_S - 1e-6:
                log.info("Box %d (under the pad) has left: the rollers show where "
                         "it stood beside the pad", s.sid)
                s.last_present_t = min(tr, max(s.sides_gone, s.seen_t))
                return self._finish(s)
        else:
            s.sides_gone = None
        if not seen:
            # Not in sight: taken to be there, under the pad — until a box is
            # seen sliding out from under the pad there, or the next one in.
            if self._side_passage(tr, s):
                log.info("Box %d (under the pad) left the spot", s.sid)
                s.last_present_t = min(tr, max(self._side_t0, s.seen_t))
                return self._finish(s)
            if not looked:
                s.last_present_t = tr
        s.pads = self._outlet_pads_for(s, tr) * cfg.pieces_per_visit
        if self.photos:
            if (seen or not looked) and not self._side_run:
                self._photo_step(s, tr, motion)
            else:
                # (not of the spot it has just left, bare — nor while
                # something box-like moves beside the pad: this box sliding
                # out from under it, perhaps)
                s.calm_since = None
                s.stirs.clear()
        return None

    def _sides_bare(self, s: _Session, tr: float) -> bool:
        """This box under the pad showed on BOTH sides of the pad's path, and
        the empty spot shows there now, on both. (On one side only it may
        have been the pad, bunched up beside the box before it went in; and
        a box shoved sideways still covers one of the two.)"""
        x, y, w, h = s.bbox
        sides = s.fp & ~self.band_mask[y:y + h, x:x + w]
        if np.count_nonzero(sides) < 0.1 * s.fp_area:
            return False
        empty = self.fg_since[y:y + h, x:x + w] >= tr        # not foreground now
        c = int(round(self._path_c)) - (x if self._upright else y)
        halves = ((sides[:, :max(0, c)], empty[:, :max(0, c)]),
                  (sides[:, max(0, c):], empty[:, max(0, c):])) if self._upright else (
                 (sides[:max(0, c)], empty[:max(0, c)]),
                 (sides[max(0, c):], empty[max(0, c):]))
        for side, bare in halves:
            n = int(np.count_nonzero(side))
            if n < 0.25 * self._small_px or np.count_nonzero(side & bare) < 0.8 * n:
                return False
        return True

    def _standing_plain(self) -> Optional[Tuple[Rect, np.ndarray]]:
        """What stands still and box-like in the pad's path right now, if it
        shows like a box in plain view: (its outline, itself). What stands
        beside the path with rollers between — a box waiting there — does
        not belong to it."""
        if self._stable is None or self._boxlike is None:
            return None
        m = self._stable & self._boxlike & self.zone_mask
        if np.count_nonzero(m & ~self.band_mask) < self.min_area:
            return None
        m8 = cv2.morphologyEx(_as_u8(m), cv2.MORPH_OPEN, _K3)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
        comp = np.zeros((self.wh, self.ww), bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 30:
                continue
            piece = labels == i
            if np.count_nonzero(piece & self.band_mask) >= 30:
                comp |= piece
        if not self._shows_plain(comp):
            return None
        ys, xs = np.nonzero(comp)
        return ((int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                 int(ys.max() - ys.min() + 1)), comp)

    def _hand_over(self, s: _Session, tr: float, bbox: Rect, comp: np.ndarray
                   ) -> Optional[CountEvent]:
        """A box in plain view stands where this box under the pad was taken
        to stand. The same box, if what shows of it beside the pad's path
        was there when this one was found: it goes on the usual way, from
        when it came. If that came later, it is ANOTHER box — and this one
        left unseen, no later than a moment after it was last seen."""
        beside = comp & self.zone_mask & ~self.band_mask
        came = float(np.median(self.fg_since[beside]))
        if came > s.born_t + 1.0:
            log.info("Box %d (under the pad) has left: another box stands in its place",
                     s.sid)
            s.last_present_t = min(tr, s.plain_seen + _UNDER_SEEN_S)
            event = self._finish(s)
            start = came
        else:
            log.info("Box %d shows well beside the pad after all: left to the usual way",
                     s.sid)
            self.sessions.remove(s)
            event, start = None, s.start_t
        # (The usual way has its time now; what is taken there meanwhile
        # came when this box did.)
        self._u_cand = self._u_glimpse = self._u_shot = None
        self._u_wait = (tr, bbox)
        self._handover = (start, tr, bbox)
        return event

    def _shows_plain(self, comp: np.ndarray) -> bool:
        """This much of a box shows beside the pad's path, on both sides of
        it, that the usual way can find and follow it."""
        beside = comp & self.zone_mask & ~self.band_mask
        if np.count_nonzero(beside) < self.min_area:
            return False
        ys, xs = np.nonzero(beside)
        across = xs if self._upright else ys
        one = int(np.count_nonzero(across < self._path_c))
        return min(one, across.size - one) >= 0.25 * self.min_area

    def _like_around(self, s: _Session) -> bool:
        """The spot of this box looks like the rollers around it: it is
        empty. (Not cardboard-coloured is not enough: a dark sleeve, a glove
        or a delivery note lying on the box is not cardboard-coloured
        either — and looks nothing like the rollers.)"""
        x, y, w, h = s.bbox
        comp = np.zeros((self.wh, self.ww), bool)
        comp[y:y + h, x:x + w] = s.fp
        r = max(3, int(0.15 * s.fp_area ** 0.5))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ring = cv2.dilate(_as_u8(comp), k).astype(bool) & ~comp & self.roi_mask
        if np.count_nonzero(ring) < 30:
            return True

        def hist(mask: np.ndarray) -> np.ndarray:
            hh = cv2.calcHist([self._small], [0, 1, 2], _as_u8(mask), [8, 8, 8],
                              [0, 256, 0, 256, 0, 256])
            cv2.normalize(hh, hh, 1.0, 0.0, cv2.NORM_L1)
            return hh

        return cv2.compareHist(hist(comp), hist(ring),
                               cv2.HISTCMP_BHATTACHARYYA) <= _UNDER_LIKE

    # -- the picture of the box -------------------------------------------------

    def _view_clear(self, bbox: Rect) -> bool:
        """No pad lies from the machine over the box (with this outline)
        right now: it would hide part of the box. Only known where pads are
        counted at the machine. The stretch must be bare from end to end —
        unless this box itself stands on the far part of it."""
        if not (self.pad_mode == "outlet" and self.cfg.count_pads
                and not self._o_present and not self._o_paper_now):
            return False
        return self._o_whole_bare or rect_iou(bbox, self.outlet) > 0.0

    def _photo_step(self, s: _Session, tr: float, motion: np.ndarray) -> None:
        """Keep the pictures of this box up to date (see the module text, 6).
        The camera frames themselves are kept, not copies: whoever calls
        update() must not change a frame afterwards."""
        cfg = self.cfg
        if s.low_since is not None or s.cov < cfg.present_cover or self._frame is None:
            s.calm_since = None                  # leaving, or mostly gone
            s.stirs.clear()
            return
        frame = self._frame
        # How much is moving over the box: counted in pixels over its whole
        # outline, the pad's lane included. (Not as a share of the box: a
        # hand is the same size in the picture whether the box is small or
        # fills the view.)
        x, y, w, h = s.bbox
        moving = motion[y:y + h, x:x + w]
        stir = int(np.count_nonzero(moving))
        s.stirs.append(stir)
        clear = self._view_clear(s.bbox)
        if not s.shot_ring or tr - s.shot_ring[-1][0] >= _PHOTO_RING_S - 1e-6:
            s.shot_ring.append((tr, stir, s.cov, frame, clear))
        if clear or (s.sliding_since is not None
                     and tr - s.sliding_since > _PHOTO_SLIDE_S):
            s.sliding_since = None
        elif s.was_clear:
            # Paper shows at the machine: the next pad is on its way over
            # the box. What moves over the box now is that pad.
            s.sliding_since, s.slid = tr, False
        s.was_clear = clear
        sliding = s.sliding_since is not None
        # The box itself on the move (pushed on, lifted off): less of its
        # spot covered than at its best. No picture from then on.
        if s.cov_bbox != s.bbox:
            s.cov_bbox, s.cov_top, s.move_since = s.bbox, s.cov, None
        s.cov_top = max(s.cov_top, s.cov)
        if s.cov >= s.cov_top - _LEAVE_DROP:
            s.move_since = None
        elif s.move_since is None:
            s.move_since = tr
        # ... unless it was only shoved a little and stands again: most of
        # its spot still covered, and no less of it for a while. That is
        # its place now. (Judged on the coverage holding, not on nothing
        # moving: hands and pads go on over a box that stands; a box that
        # is leaving keeps uncovering its spot.)
        if s.move_since is None or s.cov < _PHOTO_IN_PLACE:
            s.settle_since = None
        elif s.settle_since is None or s.cov < s.settle_cov - 0.02:
            s.settle_since, s.settle_cov = tr, s.cov
        elif tr - s.settle_since >= _PHOTO_SETTLE_S - 1e-6:
            s.cov_top, s.move_since, s.settle_since = s.cov, None, None
        in_place = s.cov >= _PHOTO_IN_PLACE and s.move_since is None
        late = tr >= s.photo_after + _PHOTO_PAD_IN_S
        # (What moves, moves further between two pictures at a low frame
        # rate, and shows as more movement: the limit goes with it.)
        base_px = self._reach_px * min(3.0, max(1.0, self._motion_dt * 15.0))
        s.stir_peak = max(float(stir), s.stir_peak * 0.5 ** ((tr - s.stir_t) / _PHOTO_PEAK_S))
        s.stir_t = tr
        reach_px = max(base_px, _PHOTO_REACH_PEAK * s.stir_peak)
        if s.hidden and clear:           # (the pad away: what moves over it is hands)
            reach_px = min(reach_px, _PHOTO_REACH_BOX * s.fp_area)

        # While the next pad slides in over the box it moves a lot, in its
        # path. Hands putting the last pad down move too — also beside the
        # pad's path, where the pad never is.
        if (sliding and in_place and self.path_mask is not None and not s.hidden
                and np.count_nonzero(moving & ~self.path_mask[y:y + h, x:x + w])
                >= _PHOTO_OUT * base_px):
            if s.out_since is None:
                s.out_since = tr
            elif tr - s.out_since >= _PHOTO_REACH_S - 1e-6:
                self._photo_outdate(s, tr, "from before the last reach into the box")
        else:
            s.out_since = None

        if stir >= reach_px:
            # Hands at work in the box (or the next pad sliding in over it).
            s.calm_since = None
            if sliding:
                s.slid = True
            else:
                s.open_stale = True      # (if only for a moment)
            if s.strong_since is None:
                s.strong_since, s.strong_cov, s.strong_pad = tr, s.cov, sliding
            elif (not sliding and tr - s.strong_since >= _PHOTO_REACH_S - 1e-6
                    and s.cov >= s.strong_cov - _LEAVE_DROP
                    and not (s.hidden and self._side_run)):
                # ... for a while, the box staying where it is (not the box
                # itself being pushed on): a pad is being put in, or the
                # paper pushed about. The pictures so far no longer show
                # the box as it is.
                self._photo_outdate(s, tr, "from before the last reach into the box")
            return
        s.strong_since = None

        if max(s.stirs) >= self._calm_px or not in_place:
            s.calm_since = None
            if self._photo_open and clear and in_place and late:
                s.shot_leave = (tr, frame, s.open_stale)
            return
        if s.calm_since is None:
            s.calm_since = tr
        calm = tr - s.calm_since
        if calm < _PHOTO_CALM_S - 1e-6:
            if self._photo_open and clear and late:
                s.shot_leave = (tr, frame, s.open_stale)
            return
        if s.slid:
            s.sliding_since = None       # the pad that slid in lies still now
        if clear:
            # (photos: calm — only once nothing has moved for a good while:
            # a hand resting in the box is not seen as movement)
            if self._photo_open or calm >= _PHOTO_CLEAR_S - 1e-6:
                if s.shot_open is None or tr - s.shot_open[0] >= _PHOTO_EVERY_S - 1e-6:
                    s.shot_open = (tr, frame)
                s.shot_leave, s.open_stale = None, False
        elif s.shot_rest is None or (not s.hidden
                                     and tr - s.shot_rest[0] >= _PHOTO_EVERY_S - 1e-6):
            # (Of a box under the pad the first one after each pad is kept:
            # under the lying pad it looks the same in all of them, and the
            # first is the one furthest from its leaving — which is not seen
            # until it shows beside the pad.)
            s.shot_rest = (tr, frame)

    def _photo_outdate(self, s: _Session, tr: float, why: str,
                       before: Optional[float] = None) -> None:
        """The pictures of this box no longer show it as it is. One is put
        aside. A pad went in (before: when it was taken) — of those from
        before, the newest, a last resort. Or hands went to work in the box
        (before: None) — of all, the best: the open box, else a hand leaving,
        else at rest."""
        gone = []
        for name in ("shot_open", "shot_leave", "shot_rest"):
            shot = getattr(s, name)
            if shot is None or (before is not None and shot[0] >= before):
                continue
            gone.append((name, shot))
            setattr(s, name, None)
        if before is None:
            s.reach_t = tr
        if not gone:
            return
        if before is None:
            name, shot = gone[0]
            if (name == "shot_open" and len(gone) > 1
                    and gone[1][0] == "shot_leave" and gone[1][1][2]):
                name, shot = gone[1]     # (as in _photo_pick)
        else:
            name, shot = max(gone, key=lambda g: g[1][0])
            if s.shot_old is not None and shot[0] <= s.shot_old[0]:
                return
        s.shot_old = (shot[0], shot[1], why, name, tr)

    def _photo_pad(self, start: float, only: Optional[_Session] = None,
                   counted: Optional[float] = None) -> Optional[list]:
        """A pad was taken at `start`: a picture from before does not show
        it. (counted: the moment it is counted by — the hand at the machine,
        a little earlier than the paper gone from the stretch.) Returns what
        is needed to take that back (_photo_unpad)."""
        if not self.photos:
            return None
        boxes = [only] if only is not None else (
            self.sessions + [f[0] for f in self._finishing])
        undo = []
        for s in boxes:
            if only is None and (start if counted is None else counted) > s.last_present_t + 0.2:
                continue                 # (it had left before: not its pad)
            undo.append((s, (s.shot_open, s.shot_leave, s.shot_rest, s.shot_old,
                             s.photo_after, s.open_stale)))
            s.photo_after = max(s.photo_after, start)
            self._photo_outdate(s, start, "from before the last pad went in", before=start)
        return undo

    def _photo_unpad(self, ev: _PadOut) -> None:
        """That pad was not taken after all (the stretch only looked bare):
        the pictures are what they were before — and those taken meanwhile,
        with "nothing lying over the box", were taken with the pad on it."""
        for s, kept in ev.photo_undo or ():
            if s in self.sessions or any(s is f[0] for f in self._finishing):
                (s.shot_open, s.shot_leave, s.shot_rest, s.shot_old, s.photo_after,
                 s.open_stale) = kept
                if s.reach_t > ev.start:
                    # (... but hands were at work in the box meanwhile)
                    self._photo_outdate(s, s.reach_t,
                                        "from before the last reach into the box")
        ev.photo_undo = None

    def _photo_not_its_pad(self, s: _Session) -> None:
        """This box had left before the pad taken last was pulled out (seen
        only now: it stood under the pad): that pad is not one of its pads,
        and its pictures are what they were before it."""
        ev = self._o_undo
        if ev is None or ev.start <= s.last_present_t + 0.2:
            return
        for box, kept in ev.photo_undo or ():
            if box is s:
                (s.shot_open, s.shot_leave, s.shot_rest, s.shot_old, s.photo_after,
                 s.open_stale) = kept

    _PHOTO_NOTES = {"shot_open": "the box at rest, nothing lying over it",
                    "shot_leave": "nothing lying over the box, a hand may still be leaving"}

    def _photo_pick(self, s: _Session) -> Tuple[Optional[np.ndarray], str, float]:
        """The picture of the box that just left: (frame, how it was chosen,
        when it was taken)."""
        rest_note = ("the box at rest, the next pad lying over it"
                     if self.pad_mode == "outlet" and self.cfg.count_pads
                     else "the box at rest")
        # (nothing from after the box was last in its place)
        end = s.last_present_t + 1e-6
        shot_open, leave, rest = (x if x is not None and x[0] <= end else None
                                  for x in (s.shot_open, s.shot_leave, s.shot_rest))
        # A hand seen in the box a moment before the box itself was pushed
        # on, or before a lot began to move over it, was coming for the box,
        # not leaving it. (A lot that began to move while the next pad was
        # on its way over the box was that pad.)
        moved = s.move_since if s.move_since is not None else (
            s.last_present_t if s.hidden else None)
        for since in (moved, None if s.strong_pad else s.strong_since):
            if leave is not None and since is not None and leave[0] >= since - _PHOTO_PUSH_S:
                leave = None
        # (The open box at rest — unless a lot moved in it once more after
        # that moment and a hand was then seen leaving: something was done
        # in the box, and that last look shows it as it left. A hand seen
        # BEFORE a lot moved was coming in, not leaving: the picture taken
        # says which it was.)
        if shot_open is not None and not (leave is not None and leave[2]):
            return shot_open[1], self._PHOTO_NOTES["shot_open"], shot_open[0]
        if leave is not None:
            return leave[1], self._PHOTO_NOTES["shot_leave"], leave[0]
        if rest is not None:
            return rest[1], rest_note, rest[0]
        old = s.shot_old
        gone = s.move_since if s.move_since is not None else s.last_present_t
        if (old is not None and old[0] <= end
                and old[0] >= s.photo_after + _PHOTO_PAD_IN_S - 1e-6
                and gone - old[4] <= _PHOTO_GRAB_S
                and not (s.hidden and s.seen_t < old[4])):
            # Put aside when hands went to work in the box — and the box was
            # gone a moment later: they had come for the box. It shows the
            # box with all its pads. (Hands at work in it for longer may
            # have been putting its last pad in: then its last moments show
            # more. So may the hands over a box under the pad that was not
            # seen again after they came: when it went is not known.)
            return old[1], self._PHOTO_NOTES.get(old[3], rest_note), old[0]
        # No calm moment since the last pad: the box was pushed on the
        # instant the pad was in, or a hand never left it. The least busy of
        # its last moments in place, late enough for the pad to be in it.
        ring = [r for r in s.shot_ring if r[0] <= end]
        if ring:
            # (in place: before the box itself began to move)
            top = max(r[2] for r in ring)
            ring = [r for r in ring if r[2] >= top - _LEAVE_DROP]
            afters = [s.photo_after + _PHOTO_PAD_IN_S, s.photo_after]
            if old is not None and old[4] > s.photo_after:
                if old[0] >= s.photo_after + _PHOTO_PAD_IN_S - 1e-6:
                    # From when hands went to work in it — and nothing from
                    # before: that is the view just turned down above.
                    afters = [min(old[4], end)]
                else:
                    afters.insert(0, old[4])
            for after in afters:
                # ... and of those the last few: the later, the further in
                # the pad is.
                last = [r for r in ring if r[0] >= after][-5:]
                # (with nothing lying over the box, if it was seen that way)
                last = [r for r in last if r[4]] or last
                if last:
                    best = min(reversed(last), key=lambda r: r[1])
                    return (best[3], "no calm moment after the last pad: hands still at work",
                            best[0])
        if old is not None and old[0] <= end:
            return (old[1], "from before the last pad went in" if old[0] < s.photo_after
                    else old[2], old[0])
        if ring:
            best = min(reversed(ring), key=lambda r: r[1])
            return best[3], "from before the last pad went in", best[0]
        return None, "", 0.0

    # -- pads: at the outlet --------------------------------------------------

    @staticmethod
    def _outlet_window(s: _Session, e: _PadOut) -> bool:
        return s.start_t - _OUTLET_PRE_S <= e.start <= s.last_present_t + 0.2

    def _outlet_pads_for(self, s: _Session, tr: float) -> int:
        return sum(1 for e in self.pad_events
                   if e.credited is None and e.start >= s.start_t - _OUTLET_PRE_S)

    def _outlet_update(self, tr: float, frame: np.ndarray, small: np.ndarray,
                       motion: np.ndarray) -> None:
        """Count pads where they come out of the machine. Two signs that the
        pad hanging there was taken, whichever comes first:

        1. The stretch between machine and box no longer shows paper (the
           pad was pulled out and the machine has not pushed out the next).
        2. The paper lies still again but is clearly a DIFFERENT crumpled
           pad than before (the machine pushed the next one out at once).

        The same pad lying a little differently (its end dragged along by a
        box, pushed aside by a hand) is recognised and not counted, and if
        the pad that seemed gone turns out to lie there still (an arm was in
        front of it), the count is taken back."""
        cfg = self.cfg
        # (What a pad keeps for being taken back — boxes and their pictures —
        # is let go of once that can no longer happen: a counted box and its
        # camera frames must not be held on to.)
        if self._o_undo is not None and (
                self._o_prev is None or self._o_prev[2] is not self._o_undo
                or tr - self._o_prev[1] > _OUTLET_BACK_S):
            self._o_undo.photo_undo = None
            self._o_undo = None
        x, y, w, h = self.watch
        mx_, my_, mw_, mh_ = self.mouth
        # (movement anywhere on the stretch: nothing is judged while a new
        # pad is still sliding out)
        ux0, uy0 = min(x, mx_), min(y, my_)
        ux1, uy1 = max(x + w, mx_ + mw_), max(y + h, my_ + mh_)
        mo = (float(np.count_nonzero(motion[uy0:uy1, ux0:ux1]))
              / max(1, (ux1 - ux0) * (uy1 - uy0)))
        self._o_recent.append(mo)
        quiet = float(np.median(self._o_recent)) < 0.015
        # The paper is compared at the camera's full resolution: two
        # different crumpled pads must not look alike by chance.
        fx, fy, fw_, fh_ = self.to_full(self.watch)
        patch = cv2.GaussianBlur(
            cv2.cvtColor(frame[fy:fy + fh_, fx:fx + fw_], cv2.COLOR_BGR2GRAY), (3, 3), 0)

        # Paper or no paper, with some give: a sleeve across half the
        # stretch is not "no paper", and one facet of a new pad's leading
        # end is not yet "paper". Judged on the whole stretch AND on its end
        # right at the machine: a box standing closer to the machine than
        # the one of the setup covers the far part of the stretch with
        # cardboard, which is paper-coloured — the stretch as a whole never
        # looks bare then, its machine end does.
        ex_, ey_, ew_, eh_ = self.mouth_end
        limit = _PAPER_OFF if self._o_paper_now else _PAPER_ON
        whole = paper_share(small[my_:my_ + mh_, mx_:mx_ + mw_])
        paper_now = (whole >= limit
                     and paper_share(small[ey_:ey_ + eh_, ex_:ex_ + ew_]) >= limit)
        self._o_paper_now = paper_now
        # (bare from end to end — not only at the machine, with something
        # paper-coloured still on the far part: a box standing there, or
        # the pad itself, pulled back a little, or an arm across the paper
        # at the machine)
        self._o_whole_bare = whole < _PAPER_OFF

        def taken(start: float, why: str, gone: Optional[float] = None) -> _PadOut:
            ev = _PadOut(start=start, end=tr)
            self.pad_events.append(ev)
            if len(self.pad_events) > 500:
                self.pad_events = self.pad_events[-200:]
            self.note = "a pad was taken from the machine"
            log.info("Outlet: a pad was taken (%s)", why)
            # (for the pictures: from when it was gone from the stretch —
            # hands may have been at it for a while before. Only the pad
            # taken last can be taken back.)
            if self._o_undo is not None:
                self._o_undo.photo_undo = None
            ev.photo_undo = self._photo_pad(start if gone is None else max(start, gone),
                                            counted=start)
            self._o_undo = ev if ev.photo_undo else None
            return ev

        def same_as_before() -> bool:
            """The pad that was counted as taken hangs there after all."""
            prev = self._o_prev
            if (prev is None or prev[0] is None or tr - prev[1] > _OUTLET_BACK_S
                    or same_pad(prev[0], patch) < _WATCH_SAME):
                return False
            ev = prev[2]
            if ev is not None and ev.credited is None and ev in self.pad_events:
                self.pad_events.remove(ev)
                log.info("Outlet: the earlier pad still hangs there — not counted after all")
                for s in [s for s in self.sessions
                          if s.hidden and s.born_t >= ev.start - 0.1]:
                    # ... and what was found "under" it while the stretch
                    # only looked bare was that pad
                    self.sessions.remove(s)
                    log.info("Box %d (under the pad) was the pad itself: no box after all",
                             s.sid)
                self._photo_unpad(ev)
            self._o_prev = None
            return True

        # -- 1. paper at the outlet strip: there / gone -----------------------
        if paper_now:
            self._o_bare_since = None
            if self._o_paper_since is None:
                self._o_paper_since = tr
            if not self._o_present and tr - self._o_paper_since >= _PAPER_BACK_S:
                self._o_present = True
                self._o_ref = None               # not seen lying still yet
                if self._o_seen_any:
                    log.info("Outlet: a new pad came out (the stretch was bare for %.1f s)",
                             self._o_paper_since - self._o_gone_t)
                self._o_seen_any = True
        else:
            self._o_paper_since = None
            if self._o_bare_since is None:
                self._o_bare_since = tr
            if self._o_present and tr - self._o_bare_since >= _PAPER_GONE_S:
                start = min(self._o_bare_since,
                            self._o_burst_start if self._o_burst else self._o_bare_since)
                ev = taken(start, "no paper between machine and box", self._o_bare_since)
                self._o_prev = (self._o_ref, tr, ev)
                self._o_present = False
                self._o_ref = None
                self._o_gone_t = self._o_bare_since

        # -- 2. the paper hanging still: the same pad or another one? ---------
        if not self._o_burst:
            if mo >= 0.04:
                self._o_on += 1
                if self._o_on >= 2:
                    self._o_burst = True
                    self._o_burst_start = tr
                    self._o_quiet_since = None
            else:
                self._o_on = 0
                if (quiet and self._o_present and paper_now
                        and tr - self._o_ref_t >= 1.0):
                    if self._o_ref is None:
                        same_as_before()
                        self._o_ref, self._o_ref_t = patch.copy(), tr
                    elif same_pad(self._o_ref, patch) >= _WATCH_SAME:
                        # follow slow drift (light, paper relaxing)
                        self._o_ref, self._o_ref_t = patch.copy(), tr
            return

        if not quiet:
            self._o_quiet_since = None
            if tr - self._o_burst_start > 60.0:
                # something resting at the outlet for a minute: start over
                self._o_burst = False
                self._o_ref, self._o_prev = None, None
            return
        if self._o_quiet_since is None:
            self._o_quiet_since = tr
        if tr - self._o_quiet_since < cfg.outlet_quiet_seconds:
            return

        # Still again after something moved there.
        self._o_burst = False
        self._o_on = 0
        if not (self._o_present and paper_now):
            return                               # bare outlet: part 1 covers it
        if self._o_ref is None:
            same_as_before()
            self._o_ref, self._o_ref_t = patch.copy(), tr
            return
        sim = same_pad(self._o_ref, patch)
        log.debug("Outlet: still again after %.1f s; match with the pad before %.2f",
                  tr - self._o_burst_start, sim)
        if sim > _WATCH_OTHER or same_as_before():
            # The same pad — or not clearly another one (its end was lifted
            # into a box, say, and it lies differently now): not counted.
            self._o_ref, self._o_ref_t = patch.copy(), tr
            return
        ev = taken(self._o_burst_start, "the next one lies there")
        self._o_prev = (self._o_ref, tr, ev)
        self._o_ref, self._o_ref_t = patch.copy(), tr

    # -- pads: per reach --------------------------------------------------------

    def _take_ref(self, s: _Session, gray: np.ndarray, tr: float) -> None:
        s.ref_exclude = None
        s.ref = snapshot(self._crop(gray, s.interior))
        s.ref_outer = self._crop(gray, s.outer).astype(np.float32)
        s.ref_t = tr

    def _fp_cover_in(self, fg_outer: np.ndarray, at: Rect, s: _Session,
                     dx: int = 0, dy: int = 0) -> float:
        """Share of the footprint, moved by (dx, dy), that is foreground in
        fg_outer (a crop of the frame taken at rect `at`)."""
        x, y, w, h = s.bbox
        ox, oy = x + dx - at[0], y + dy - at[1]
        H, W = fg_outer.shape
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(W, ox + w), min(H, oy + h)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        part = s.fp[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        return float(np.count_nonzero(fg_outer[y0:y1, x0:x1] & part)) / s.fp_area

    def _core_cover_in(self, fg_outer: np.ndarray, at: Rect, s: _Session) -> float:
        x, y, w, h = s.bbox
        ox, oy = x - at[0], y - at[1]
        H, W = fg_outer.shape
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(W, ox + w), min(H, oy + h)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        part = s.core[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        return float(np.count_nonzero(fg_outer[y0:y1, x0:x1] & part)) / s.core_area

    def _box_shift(self, s: _Session, out_img: np.ndarray,
                   fg_outer: np.ndarray) -> Optional[Tuple[int, int]]:
        """Did the whole box slide since the before-picture? (The packer
        shoving it a little.) Returns the shift in pixels, or None.

        Two independent tests must agree: the picture of the box must match
        best at an offset, AND the box's silhouette must actually fit better
        there. A reach that merely changed a lot of the picture can fool the
        first, never the second."""
        if s.ref_outer is None or out_img.shape != s.ref_outer.shape or min(out_img.shape) < 16:
            return None
        cur = out_img.astype(np.float32)
        win = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(s.ref_outer, cur, win)
        mag = (dx * dx + dy * dy) ** 0.5
        if resp < _SHIFT_MIN_RESPONSE or mag < 2.0 or mag > 0.5 * min(s.bbox[2:]):
            return None
        idx, idy = int(round(dx)), int(round(dy))
        here = self._fp_cover_in(fg_outer, s.outer, s)
        there = self._fp_cover_in(fg_outer, s.outer, s, idx, idy)
        if there < here + 0.02:
            return None
        return idx, idy

    def _translate(self, s: _Session, dx: int, dy: int) -> bool:
        """Move the session's geometry with the box. False if it would leave
        the picture."""
        x, y, w, h = s.bbox
        nx, ny = x + dx, y + dy
        if nx < 0 or ny < 0 or nx + w > self.ww or ny + h > self.wh:
            return False
        ref, ref_outer = s.ref, s.ref_outer
        self._set_geometry(s, (nx, ny, w, h), s.fp)
        s.ref, s.ref_outer = ref, None        # contents moved with the box
        return True

    def _change_frac(self, s: _Session, cur: Tuple[np.ndarray, np.ndarray],
                     still_ref: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> float:
        if s.ref is None or s.ref[0].shape != cur[0].shape:
            return 0.0
        ch = changed_mask(s.ref, cur, self.cfg.change_threshold) & s.fp_int
        if s.ref_exclude is not None and s.ref_exclude.shape == ch.shape:
            ch &= ~s.ref_exclude
        if still_ref is not None:
            img, valid = still_ref
            filled = np.where(valid, img, cur[0])
            same_as_before = ~changed_mask(snapshot(filled), cur, self.cfg.change_threshold)
            ch &= ~(same_as_before & valid)
        return float(np.count_nonzero(ch)) / s.fp_int_area

    def _reach_fsm(self, s: _Session, tr: float, gray: np.ndarray,
                   fg: np.ndarray) -> None:
        cfg = self.cfg
        if not s.in_reach:
            if s.act >= cfg.reach_start_motion:
                s.on_frames += 1
                if s.on_frames >= 2:
                    s.in_reach = True
                    s.reach_start_t = tr
                    s.quiet_since = None
                    s.hist.clear()
            else:
                s.on_frames = 0
                # While the box is quiet, keep the "before" picture fresh so
                # paper slowly settling between reaches is not mistaken for a
                # new pad at the next reach.
                if s.busy < cfg.reach_end_motion and tr - s.ref_t >= 0.5:
                    if s.interior_stale:
                        self._set_interior(s)
                    self._take_ref(s, gray, tr)
            return

        s.hist.append((tr, s.cov, s.busy, self._crop(gray, s.interior).copy(),
                       self._crop(gray, s.outer).copy(), self._crop(fg, s.outer).copy()))
        if s.low_since is not None:
            # The box no longer covers its spot: it is leaving. Nothing is
            # judged now — if it really goes, the open reach is settled from
            # the frames before it moved (see _settle_hurried_reach).
            s.quiet_since = None
            return
        if float(np.median(s.recent_act)) < cfg.reach_end_motion:
            if s.quiet_since is None:
                s.quiet_since = tr
            if tr - s.quiet_since >= cfg.quiet_seconds:
                self._end_reach(s, tr, gray, fg)
                return
        else:
            s.quiet_since = None
        if tr - s.reach_start_t > cfg.max_reach_seconds:
            self._end_reach(s, tr, gray, fg)

    def _judge_reach(self, s: _Session, frac: float, moved: bool, tr: float,
                     how: str) -> None:
        cfg = self.cfg
        s.reaches += 1
        if moved:
            verdict = "box moved, not a pad"
        elif frac >= cfg.pad_min_change:
            s.pads += cfg.pieces_per_visit
            verdict = f"+{cfg.pieces_per_visit} pad" + ("s" if cfg.pieces_per_visit > 1 else "")
            self._photo_pad(s.reach_start_t, only=s)
        else:
            verdict = "no pad"
        self.last_reach = {"box": s.sid, "change": round(frac, 3),
                           "verdict": verdict, "t": tr}
        self.note = f"reach: {frac:.0%} of the box changed -> {verdict}"
        log.info("Box %d reach %d%s: %.0f%% of the box changed "
                 "(pad needs %.0f%%) -> %s; %d pads so far",
                 s.sid, s.reaches, how, 100 * frac, 100 * cfg.pad_min_change,
                 verdict, s.pads)

    def _end_reach(self, s: _Session, tr: float, gray: np.ndarray,
                   fg: np.ndarray) -> None:
        s.in_reach = False
        s.on_frames = 0
        # Judge on the quietest frame of the quiet period (latest on ties).
        quiet = [h for h in s.hist
                 if s.quiet_since is not None and h[0] >= s.quiet_since]
        s.quiet_since = None
        if quiet:
            q = min(reversed(quiet), key=lambda h: h[2])
            _, cov, _, int_img, out_img, fg_out = q
        else:
            cov = s.cov
            int_img = self._crop(gray, s.interior)
            out_img = fg_out = None
        if out_img is None or fg_out is None or out_img.shape[:2] != (s.outer[3], s.outer[2]):
            # (frame recorded before the outline grew: use the current one)
            out_img = self._crop(gray, s.outer)
            fg_out = self._crop(fg, s.outer)
        old_outer, old_ref_outer = s.outer, s.ref_outer
        how = ""
        still_ref = None
        far = False
        shift = self._box_shift(s, out_img, fg_out)
        if shift is not None and self._translate(s, *shift):
            # The box was shoved: compare its contents where they are now.
            how = f" (box shoved {shift[0]:+d},{shift[1]:+d} px)"
            cov = self._fp_cover_in(fg_out, old_outer, s)
            got = self._crop_from(out_img.astype(np.float32), old_outer, s.interior)
            still_ref = self._crop_from(old_ref_outer, old_outer, s.interior)
            if got is not None and got[1].all():
                int_img = got[0]
            else:
                # Shoved further than the margin kept around the box: its
                # contents cannot be lined up reliably. Follow it, but do
                # not count this reach as a pad.
                far = True
        frac = self._change_frac(s, snapshot(int_img), still_ref) if not far else 0.0
        core_cov = self._core_cover_in(fg_out, old_outer if how else s.outer, s)
        moved = far or core_cov < _MOVED_KEEP
        self._judge_reach(s, frac, moved, tr, how)
        # The next reach is compared with this same quiet moment — not with
        # the current frame, which may already show the next hand coming in.
        s.ref_exclude = None
        if quiet and not how:
            s.ref = snapshot(int_img)
            s.ref_outer = out_img.astype(np.float32)
            s.ref_t = tr
        elif quiet and not far:
            s.ref = snapshot(int_img)            # contents, lined up
            s.ref_outer = self._crop(gray, s.outer).astype(np.float32)
            s.ref_t = tr
        else:
            self._take_ref(s, gray, tr)
        s.hist.clear()
        if moved and self._stable is not None:
            # Follow the box to where it stands now, straight away: the next
            # reach is usually only a moment off and must be judged there.
            s.cov = cov
            self._refresh_geometry(s, tr, gray, self._stable, force=True)

    def _crop_from(self, img: np.ndarray, at: Rect, r: Rect
                   ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Crop rect r (frame coords) out of img, which was cut from the frame
        at rect `at`. Returns (crop, valid) — valid False where r reaches
        outside img — or None if they do not overlap at all."""
        if img is None:
            return None
        ax, ay = at[0], at[1]
        x, y, w, h = r
        out = np.zeros((h, w), np.float32)
        valid = np.zeros((h, w), bool)
        sx0, sy0 = max(0, x - ax), max(0, y - ay)
        sx1, sy1 = min(img.shape[1], x - ax + w), min(img.shape[0], y - ay + h)
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        dx0, dy0 = sx0 - (x - ax), sy0 - (y - ay)
        out[dy0:dy0 + sy1 - sy0, dx0:dx0 + sx1 - sx0] = img[sy0:sy1, sx0:sx1]
        valid[dy0:dy0 + sy1 - sy0, dx0:dx0 + sx1 - sx0] = True
        return out, valid

    def _settle_hurried_reach(self, s: _Session) -> None:
        """The box started leaving while a reach was still open (the packer
        put the last pad in and pushed the box straight away). Judge the
        reach from the last quiet-ish frame before the box began to move —
        but only if a hand was at work well before that: a "reach" that is
        really just the box starting to slide has nothing to judge."""
        hist = list(s.hist)
        if not hist or s.ref is None:
            return
        # When did the box begin to leave? The last moment it still covered
        # its outline about as well as it did during the reach. (A hand over
        # the box makes the coverage wobble by a percent or two; leaving makes
        # it collapse.)
        base = max(h[1] for h in hist)
        in_place = [i for i, h in enumerate(hist) if h[1] >= base - _LEAVE_DROP]
        if not in_place:
            return
        last = in_place[-1]
        t_moved = hist[last][0]
        if t_moved - s.reach_start_t < _HURRIED_MIN_S:
            return
        before = [h for h in hist[:last + 1] if h[0] <= t_moved - 0.1][-15:]
        if not before:
            return
        best = min(before, key=lambda h: h[2])
        frac = self._change_frac(s, snapshot(best[3].astype(np.float32)))
        self._judge_reach(s, frac, False, best[0], " (as the box left)")
        s.hist.clear()

    def _refresh_geometry(self, s: _Session, tr: float, gray: np.ndarray,
                          stable: np.ndarray, force: bool = False) -> None:
        """Follow a box that was nudged or whose flaps were folded: once it
        no longer covers its recorded outline and has gone still, re-measure.
        A box that still covers its outline keeps it, so paper hanging from
        the machine next to it is never absorbed into the box."""
        if s.low_since is not None or s.cov < self.cfg.present_cover:
            # Leaving, or more than half gone: whatever else lies there (the
            # pad the machine pushed out, say) is not this box. A box that
            # was only nudged still covers most of its old outline.
            return
        if not force and (s.cov >= _GEOMETRY_KEEP or tr - s.geo_t < _GEOMETRY_EVERY_S
                          or s.act >= self.cfg.reach_end_motion):
            return
        s.geo_t = tr
        x, y, w, h = s.bbox
        m = max(4, int(0.5 * max(w, h)))
        wx, wy, ww, wh = expand_rect(s.bbox, m, self.ww, self.wh)
        win = cv2.morphologyEx(
            _as_u8((stable & self._boxlike)[wy:wy + wh, wx:wx + ww]),
            cv2.MORPH_CLOSE, _K7)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
        if n <= 1:
            return
        fpw = np.zeros((wh, ww), bool)
        fpw[y - wy:y - wy + h, x - wx:x - wx + w] = s.fp
        overlap = np.bincount(labels[fpw], minlength=n)
        overlap[0] = 0
        best = int(np.argmax(overlap))
        if best == 0 or overlap[best] < 0.15 * s.fp_area:
            return
        area = int(stats[best, cv2.CC_STAT_AREA])
        if not (self.min_area <= area <= self.max_area):
            return
        bx, by, bw, bh = (int(v) for v in stats[best, :4])
        nb = (bx + wx, by + wy, bw, bh)
        self._set_geometry(s, nb, labels[by:by + bh, bx:bx + bw] == best)
        self._take_ref(s, gray, tr)
        log.info("Box %d outline re-measured (moved or flaps changed)", s.sid)

    # -- candidates --------------------------------------------------------

    def _edge_contact(self, mask: np.ndarray) -> int:
        """How many pixels of the mask lie on the picture edge."""
        x0, y0, rw, rh = self.roi
        x1, y1 = x0 + rw - 1, y0 + rh - 1
        return int(np.count_nonzero(mask[y0, x0:x1 + 1])
                   + np.count_nonzero(mask[y1, x0:x1 + 1])
                   + np.count_nonzero(mask[y0:y1 + 1, x0])
                   + np.count_nonzero(mask[y0:y1 + 1, x1]))

    def _strip_arms(self, piece: np.ndarray) -> Optional[np.ndarray]:
        """Cut off what reaches in from the picture edge like an arm.

        A blob that touches the edge of the picture may be an arm, a box with
        an arm across it, or a box that is simply not completely in view.
        Whatever is clearly fatter than the part crossing the edge is kept;
        thin parts hanging off it that run to the edge are arms and go. If
        nothing fat is left and the blob is arm-sized, it was an arm: None."""
        contact = self._edge_contact(piece)
        if contact == 0:
            return piece
        area = int(np.count_nonzero(piece))
        r = max(2.5, 0.5 * min(1.6 * contact, 0.6 * area ** 0.5))
        dt = cv2.distanceTransform(_as_u8(piece), cv2.DIST_L2, 3)
        core = dt >= r
        if not core.any():
            # Nowhere fatter than where it crosses the edge: an arm — unless
            # it is far too big for one. A box that runs out of the picture,
            # with the pad lying across its middle, shows as two tall strips
            # at the picture edge, each shaped just like an arm.
            return None if area < 0.5 * self.min_area else piece
        near_core = cv2.distanceTransform(_as_u8(~core), cv2.DIST_L2, 3) <= 2.0 * r
        rest = _as_u8(piece & ~near_core)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        if n <= 1:
            return piece
        x0, y0, rw, rh = self.roi
        out = piece.copy()
        for i in range(1, n):
            bx, by, bw, bh = (int(v) for v in stats[i, :4])
            if (bx <= x0 or by <= y0 or bx + bw >= x0 + rw or by + bh >= y0 + rh):
                out[labels == i] = False
        return out

    def _fill_arm_gaps(self, mask: np.ndarray, fg: np.ndarray) -> np.ndarray:
        """An arm lying across the box when its outline is taken leaves a
        slot in it (a sleeve is not cardboard-coloured), and later reaches
        along that same path would go unnoticed. Close slots up to an arm
        wide — only where something is actually there now, so the gap
        between two flaps or the pad outlet stays open."""
        k = int(0.45 * self.min_area ** 0.5) | 1
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return mask
        x0, x1 = max(0, int(xs.min()) - k), min(self.ww, int(xs.max()) + k + 1)
        y0, y1 = max(0, int(ys.min()) - k), min(self.wh, int(ys.max()) + k + 1)
        sub = np.zeros((y1 - y0 + 2 * k, x1 - x0 + 2 * k), np.uint8)
        sub[k:-k, k:-k] = mask[y0:y1, x0:x1]
        closed = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, ker)[k:-k, k:-k].astype(bool)
        out = mask.copy()
        out[y0:y1, x0:x1] |= closed & fg[y0:y1, x0:x1]
        return out

    def _path_pieces(self, pieces: List[Tuple[np.ndarray, int]]
                     ) -> List[Tuple[np.ndarray, int]]:
        """Of the still, box-like blobs at the station, those that make up
        the box the pad comes out into: the ones in the pad's path, and what
        came along with them (the far part of a box an arm lies across).
        What stood beside the pad's path before that box came, or came to
        stand there later, is another box: waiting its turn, or put aside.
        With nothing in the pad's path all are kept — and turned away
        together (_accept, 0)."""
        if self.band_mask is None:
            return pieces
        path = [p for p in pieces if np.count_nonzero(p[0] & self.band_mask) >= 30]
        if not path or len(path) == len(pieces):
            return pieces
        came = float(np.median(np.concatenate([self.fg_since[m] for m, _ in path])))
        kept = []
        for piece in pieces:
            if any(piece is p for p in path):
                kept.append(piece)
            elif abs(float(np.median(self.fg_since[piece[0]])) - came) <= _ARRIVE_S:
                kept.append(piece)
        return kept

    def _box_pieces(self, stable: np.ndarray, protect: np.ndarray
                    ) -> List[Tuple[np.ndarray, int]]:
        """The still, box-like blobs in the packing zone: [(mask, area)].
        Thin strips are dropped first (the flickering edge of someone standing
        next to the box must not tie the box to the picture edge), arms
        reaching in from the edge are cut off."""
        m = _as_u8(stable & self._boxlike & self.zone_mask & ~protect)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K5)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K7)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        speck = max(30.0, 0.05 * self.min_area)
        x0, y0, rw, rh = self.roi
        pieces = []
        self._arm_seen = False
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < speck:
                continue
            piece = labels == i
            bx, by, bw, bh = (int(v) for v in stats[i, :4])
            if bx <= x0 or by <= y0 or bx + bw >= x0 + rw or by + bh >= y0 + rh:
                piece = self._strip_arms(piece)
                if piece is None:
                    self._arm_seen = True
                    continue
                area = int(np.count_nonzero(piece))
                if area < speck:
                    continue
            pieces.append((piece, area))
        return pieces

    def _update_candidates(self, tr: float, small: np.ndarray, gray: np.ndarray,
                           fg: np.ndarray, stable: np.ndarray,
                           motion: np.ndarray) -> None:
        cfg = self.cfg
        protect = np.zeros((self.wh, self.ww), bool)
        for s in self.sessions:
            ox, oy, ow, oh = s.outer
            protect[oy:oy + oh, ox:ox + ow] = True
        pieces = self._box_pieces(stable, protect)

        # Half size is enough to KEEP following a box a hand is partly
        # covering; a new candidate (and any confirmation) needs full size.
        keep_area = 0.5 * self.min_area
        labels = np.zeros((self.wh, self.ww), np.int32)
        found = []
        why = ""
        beside = False               # a piece was left out: it stands beside the path

        def add(label: int, mask: np.ndarray, area: int,
                in_path: Optional[bool] = None) -> None:
            ys, xs = np.nonzero(mask)
            bbox = (int(xs.min()), int(ys.min()),
                    int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            labels[mask] = label
            found.append((label, bbox, area, float(xs.mean()), float(ys.mean()), in_path))

        if self.sessions:
            # A box is being packed: other things at the spot are followed
            # one by one (a piece of that box, or the next box waiting).
            for k, (mask, area) in enumerate(pieces):
                if keep_area <= area <= self.max_area:
                    add(k + 1, mask, area)
        elif pieces:
            # The spot packs one box at a time, so everything box-like that
            # stands still in it is ONE box: an arm across the box, or the
            # paper hanging into it, often cuts it into pieces that would
            # each be too small. (Not a box that waits beside the pad's
            # path, or was put aside there.)
            every = len(pieces)
            pieces = self._path_pieces(pieces)
            beside = len(pieces) < every
            in_path = None if self.band_mask is None else any(
                np.count_nonzero(m & self.band_mask) >= 30 for m, _ in pieces)
            total = sum(a for _, a in pieces)
            if total > self.max_area:
                why = (f"too big to be a box ({100 * total / self.roi_area:.0f}% of the "
                       f"picture, boxes are up to {100 * cfg.max_box_frac:.0f}%)")
            elif total >= keep_area:
                union = pieces[0][0].copy()
                for mask, _ in pieces[1:]:
                    union |= mask
                add(1, union, int(total), in_path)
                if total < self.min_area and not self.candidates:
                    why = (f"too small to be a box ({100 * total / self.roi_area:.0f}% of the "
                           f"picture, boxes are at least {100 * cfg.min_box_frac:.0f}%)")
        if not found and not why and not self.sessions:
            if beside:
                why = "it stands beside the pad's path, not where a box is packed"
            elif self._arm_seen:
                why = "it reaches in from the picture edge like an arm"
            elif cfg.box_color == "brown":
                anything = np.count_nonzero(stable & self.zone_mask)
                if anything >= self.min_area:
                    why = "not cardboard-coloured"
        self._set_why(tr, why)

        for c in self.candidates:
            c.label = -1
        for i, bbox, area, cx, cy, in_path in found:
            best, best_score = None, 0.0
            hidden = False
            for c in self.candidates:
                if c.label != -1:
                    continue
                # A hand over the box hides part of it, so the visible blob
                # shrinks or shifts: accept a weak overlap, or a centre that
                # stays inside the old outline.
                iou = rect_iou(bbox, c.bbox)
                bx, by, bw, bh = c.bbox
                inside = bx <= cx <= bx + bw and by <= cy <= by + bh
                ratio = area / float(max(1, c.area))
                score = iou if iou > 0.3 else (0.31 if inside and 0.3 <= ratio <= 3.0 else 0.0)
                if (score > 0.0 and in_path is not None and c.in_path is not None
                        and in_path != c.in_path):
                    # What stood beside the pad's path — a box put aside
                    # there, waiting — is not the box that has come to stand
                    # IN the path next to it: that one is looked at afresh,
                    # with its own clock and nothing of the other's outline.
                    # (And the other way round: a box in the path whose part
                    # there a hand hides for a moment is hidden, not gone —
                    # what shows of the spot meanwhile is not followed as
                    # something new.)
                    hidden = hidden or c.in_path
                    continue
                if score > best_score:
                    best, best_score = c, score
            if best is None:
                if area < self.min_area or hidden:
                    continue
                self.candidates.append(_Candidate(
                    bbox=bbox, area=area, first_t=tr, last_t=tr, cx0=cx, cy0=cy,
                    label=i, in_path=in_path))
                continue
            best.bbox, best.area, best.last_t, best.label = bbox, area, tr, i
            if best.in_path is None:
                best.in_path = in_path
        for c in self.candidates:
            if c.label != -1:
                comp_now = labels == c.label
                c.seen = comp_now if c.seen is None else (c.seen | comp_now)
        for c in self.candidates:
            if c.label == -1:
                # Not seen as a still blob this frame. If its spot is still
                # mostly covered by something (the box under a moving hand),
                # it is hidden, not gone.
                x, y, w, h = c.bbox
                if np.count_nonzero(fg[y:y + h, x:x + w]) >= 0.6 * w * h:
                    c.last_t = tr
        self.candidates = [c for c in self.candidates
                           if c.label != -1 or tr - c.last_t <= _CAND_GAP_S]

        for c in list(self.candidates):
            if c.label == -1:
                continue
            x, y, w, h = c.bbox
            quiet = (np.count_nonzero(motion[y:y + h, x:x + w])
                     <= cfg.reach_end_motion * w * h)
            if not quiet:
                c.busy = True
            # The box before anyone reached into it, so a pad put in before
            # the box is confirmed is still counted: its very first look,
            # minus whatever was moving in that look (a hand); the gaps are
            # filled in during the first moments if those parts go still.
            # (A pad needs a reach to the machine first, so it cannot be in
            # the box that early.)
            if c.early is None:
                c.early = gray.copy()
                c.early_known = ~cv2.dilate(_as_u8(motion), _K7).astype(bool)
            elif tr - c.first_t <= _EARLY_FILL_S:
                new_px = stable & ~c.early_known
                c.early[new_px] = gray[new_px]
                c.early_known |= new_px
            # Confirm at a quiet moment if there is one (a hand over the box
            # is then not mistaken for part of it), otherwise once the box
            # has stood long enough with hands working over it. A box still
            # sliding along the rollers is never still long enough to get
            # here, and a passing one would not stay min_pack_seconds anyway.
            ready = quiet or c.age(tr) >= cfg.confirm_busy_seconds
            if c.age(tr) < cfg.confirm_seconds or tr < c.rejected_until or not ready:
                continue
            comp = labels == c.label
            size = c.area
            if not quiet and c.seen is not None:
                # Busy: the box is where it has been seen still and still is
                # not empty floor now — also the part a hand is covering at
                # this moment.
                comp = (c.seen | comp) & fg
                size = int(np.count_nonzero(comp))
            if size < self.min_area:
                continue
            if not self.sessions:
                # A box arrives all at once. What was already there before it
                # came — someone standing at the spot, the pad the machine
                # pushed out during the box before — is not part of it.
                arrived = float(np.median(self.fg_since[comp]))
                came = comp & (self.fg_since >= arrived - _ARRIVE_S)
                if np.count_nonzero(came) >= max(self.min_area, 0.5 * size):
                    comp = came
            comp = self._clean_footprint(comp, small)
            comp = self._fill_arm_gaps(comp, fg & self.zone_mask)
            if self.sessions:
                # One box is packed at a time. Anything else that stands still
                # at the spot meanwhile is either a piece of that box (a hand
                # across it splits it in two; part of it was hidden when it was
                # confirmed) — or it waits until that box has left.
                owner = self._overlapping_session(comp)
                if owner is not None:
                    # ... a piece of the box was there since the box came (it
                    # was only hidden). What appeared later — the next pad
                    # hanging out of the machine — is not. Nor is what stood
                    # there before the box came, or what came to stand
                    # BESIDE the pad's path where the rollers still showed
                    # when the box was made sure of: another box, waiting
                    # its turn — judged as a whole, by when the last of it
                    # got there: a box still sliding up covers most of its
                    # place early. (The other half of a box that slides in
                    # slowly comes late too — in the pad's path, across the
                    # lane from the half that was taken as the box.)
                    part = comp & (self.fg_since <= owner.start_t + 2 * _ARRIVE_S)
                    if self.band_mask is not None:
                        part &= self.fg_since >= owner.start_t - _ARRIVE_S
                        if np.count_nonzero(comp & self.band_mask) < 30:
                            part &= self.fg_since <= owner.born_t
                            if (np.percentile(self.fg_since[comp], 90)
                                    > owner.born_t - self.cfg.still_seconds):
                                part &= False
                    if (not owner.hidden
                            and np.count_nonzero(part) >= 0.5 * np.count_nonzero(comp)):
                        self._grow_footprint(owner, part)
                    self.candidates.remove(c)
                continue
            ok, reason = self._accept(comp, int(np.count_nonzero(comp)), small)
            if not ok:
                if reason:
                    if reason != c.reason:
                        log.info("Ignoring an object at the spot: %s", reason)
                    c.rejected_until = tr + 0.5
                    c.reason = reason
                    self.note = f"ignored an object: {reason}"
                else:                       # ghost repaired: forget it
                    self.candidates.remove(c)
                continue
            self.candidates.remove(c)
            self._absorb_fragments(c, comp)
            self._start_session(tr, comp, c, gray)

    def _set_why(self, tr: float, why: str) -> None:
        """Remember why what stands at the spot is not taken as a box, and
        say so in the log once it has stayed that way for a moment."""
        if why != self._why:
            self._why, self._why_since = why, tr
        if why and why != self._why_logged and tr - self._why_since >= 2.0:
            self._why_logged = why
            log.info("Something at the spot is not taken as a box: %s", why)
        elif not why and tr - self._why_since >= 2.0:
            self._why_logged = ""

    def _overlapping_session(self, comp: np.ndarray) -> Optional[_Session]:
        """The session whose box this blob touches or nearly touches."""
        ys, xs = np.nonzero(comp)
        if xs.size == 0:
            return None
        cb = (int(xs.min()), int(ys.min()),
              int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        for s in self.sessions:
            x, y, w, h = s.bbox
            # Touching, or separated only by an arm's width.
            near = expand_rect(s.bbox, max(4, int(0.25 * max(w, h))), self.ww, self.wh)
            if rect_iou(cb, near) > 0.0:
                return s
            # ... or by the pad lying into the box: what stands at the pad's
            # path on its other side, at the same height, is the other half
            # of that box. (Where a box slides in slowly, one half can stand
            # still a moment before the other.)
            if self.band_mask is not None and not s.hidden:
                a0, a1 = (y, y + h) if self._upright else (x, x + w)
                c0, c1 = ((cb[1], cb[1] + cb[3]) if self._upright
                          else (cb[0], cb[0] + cb[2]))
                if (min(a1, c1) - max(a0, c0) >= 0.3 * min(a1 - a0, c1 - c0)
                        and self.band_mask[y:y + h, x:x + w].any()
                        and (comp & self.band_mask).any()):
                    return s
        return None

    def _grow_footprint(self, s: _Session, comp: np.ndarray) -> None:
        """Add a newly seen part of the box to its outline, within reason."""
        x, y, w, h = s.bbox
        whole = np.zeros((self.wh, self.ww), bool)
        whole[y:y + h, x:x + w] = s.fp
        union = whole | comp
        if np.count_nonzero(union) > self.max_area:
            return                       # bigger than any box: not a part
        ys, xs = np.nonzero(union)
        nx, ny = int(xs.min()), int(ys.min())
        nw, nh = int(xs.max()) - nx + 1, int(ys.max()) - ny + 1
        if (nw, nh) == (w, h) and (nx, ny) == (x, y) and np.count_nonzero(union) == s.fp_area:
            return
        ref, ref_outer, excl, hist = s.ref, s.ref_outer, s.ref_exclude, list(s.hist)
        self._set_geometry(s, (nx, ny, nw, nh), union[ny:ny + nh, nx:nx + nw],
                           keep_interior=True)
        # The pad comparison keeps its rectangle and before-picture; the outer
        # crop changed size, so the shove check restarts from the next frame.
        s.ref, s.ref_exclude = ref, excl
        s.ref_outer = None
        s.hist.extend(h[:4] + (None, None) for h in hist)
        log.info("Box %d outline extended (part of it was hidden)", s.sid)

    def _absorb_fragments(self, c: _Candidate, comp: np.ndarray) -> None:
        """A hand across a small box splits it into pieces that were followed
        as separate candidates. Whatever lies on the confirmed box was the box
        all along: take over the earliest clock and "before" picture."""
        for o in list(self.candidates):
            x, y, w, h = o.bbox
            cx, cy = min(x + w // 2, self.ww - 1), min(y + h // 2, self.wh - 1)
            if not comp[cy, cx]:
                continue
            if c.in_path and o.in_path is False:
                continue                 # (it stood beside the pad's path: not this box)
            first = min(c.first_t, o.first_t)
            if o.early is not None:
                # Only a view from the box's first moments is a "before"
                # picture: a piece first seen later may already show a pad.
                if c.early is None:
                    if o.first_t - first <= _EARLY_FILL_S:
                        c.early, c.early_known = o.early, o.early_known
                elif o.first_t - first <= _EARLY_FILL_S:
                    take = o.early_known & (~c.early_known | (o.first_t < c.first_t))
                    c.early[take] = o.early[take]
                    c.early_known |= o.early_known
            c.first_t = first
            c.busy = c.busy or o.busy
            self.candidates.remove(o)

    def _clean_footprint(self, comp: np.ndarray, small: np.ndarray) -> np.ndarray:
        """In brown mode keep only the cardboard (and paper) part of the blob:
        a dark sleeve resting against the box looks "still" in its uniform
        middle and would otherwise become part of the box's outline."""
        if self.cfg.box_color != "brown":
            return comp
        brown = cv2.dilate(_as_u8(brown_mask(small)), _K5).astype(bool)
        keep = _as_u8(comp & brown)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
        if n <= 1:
            return comp
        # Every sizeable cardboard piece, not just the largest: an arm resting
        # across the box (and the pad outlet, which is left out) can cut the
        # box into two halves of about the same size.
        areas = stats[1:, cv2.CC_STAT_AREA]
        big = 1 + np.flatnonzero(areas >= 0.25 * areas.max())
        piece = np.isin(labels, big)
        if np.count_nonzero(piece) < 0.5 * np.count_nonzero(comp):
            return comp
        return cv2.morphologyEx(_as_u8(piece), cv2.MORPH_CLOSE, _K7).astype(bool) & comp

    def _accept(self, comp: np.ndarray, area: int, small: np.ndarray) -> Tuple[bool, str]:
        cfg = self.cfg
        # 0. Where pads are counted at the machine, the box being packed is
        #    the one the pad comes out into. A box standing beside the pad's
        #    path is waiting its turn, or was put aside there.
        #    (Of a box as wide as the picture not much more shows in the
        #    pad's path than of a small one: the share is of a box of usual
        #    size at most. And no more than a third of what shows of the
        #    path on one side of the pad: the pad may come out into one END
        #    of the box, and where little of the path is in view, little of
        #    the box can show in it.)
        if self.band_mask is not None:
            need = max(30.0, min(0.03 * min(area, 3 * self.min_area),
                                 self._band_side / 3.0))
            if np.count_nonzero(comp & self.band_mask) < need:
                return False, "it stands beside the pad's path, not where a box is packed"
        # 1. An arm meets the picture edge with a narrow wrist or forearm.
        #    (Arms across a box were already cut off the pieces; this catches
        #    what is left when the whole thing is one.)
        contact = self._edge_contact(comp)
        if contact > 0 and contact / max(1.0, area ** 0.5) < cfg.arm_contact_ratio:
            stripped = self._strip_arms(comp)
            if stripped is None or np.count_nonzero(stripped) < self.min_area:
                return False, "it reaches in from the picture edge like an arm"
        # 2. The bare spot behind a box that stood here when we started.
        if self._is_ghost(comp, small):
            log.info("Repaired the empty-spot picture where a box stood at start-up")
            self._heal(comp, small)
            return False, ""
        # 3. Cardboard colour.
        if cfg.box_color == "brown":
            px = max(1, int(np.count_nonzero(comp)))
            frac = float(np.count_nonzero(brown_mask(small)[comp])) / px
            if frac < cfg.min_brown_frac:
                return False, (f"not cardboard-coloured ({frac:.0%} brown, "
                               f"needs {cfg.min_brown_frac:.0%})")
        return True, ""

    def _is_ghost(self, comp: np.ndarray, small: np.ndarray) -> bool:
        """True if this "object" is really the empty spot: it now looks like
        its surroundings, while the background picture there does not."""
        area = int(np.count_nonzero(comp))
        r = max(3, int(0.15 * area ** 0.5))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ring = cv2.dilate(_as_u8(comp), k).astype(bool) & ~comp & self.roi_mask
        if np.count_nonzero(ring) < 30:
            return False

        def hist(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
            h = cv2.calcHist([img], [0, 1, 2], _as_u8(mask), [8, 8, 8],
                             [0, 256, 0, 256, 0, 256])
            cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1)
            return h

        ring_now = hist(small, ring)
        d_now = cv2.compareHist(hist(small, comp), ring_now, cv2.HISTCMP_BHATTACHARYYA)
        d_bg = cv2.compareHist(hist(self.bg8, comp), ring_now, cv2.HISTCMP_BHATTACHARYYA)
        return d_now < 0.35 and d_now + 0.15 < d_bg

    def _heal(self, comp: np.ndarray, small: np.ndarray) -> None:
        region = cv2.dilate(_as_u8(comp), _K7).astype(bool)
        self.bg_f[region] = small[region]
        self.bg8 = np.clip(self.bg_f + 0.5, 0, 255).astype(np.uint8)

    def _start_session(self, tr: float, comp: np.ndarray, c: _Candidate,
                       gray: np.ndarray) -> None:
        ys, xs = np.nonzero(comp)
        x, y = int(xs.min()), int(ys.min())
        w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
        # Pack time starts when the box was set down, not when we finished
        # making sure it is a box: the moment its pixels stopped matching the
        # empty spot.
        since = self.fg_since[comp]
        start = float(np.median(since)) if since.size else c.first_t
        start = min(c.first_t, max(start, c.first_t - _BACKDATE_MAX_S))
        # Two boxes cannot stand in the same place: this one was not here
        # before the last one that stood here had left. (A box sliding away
        # slowly is found again a little further on, as if it were a new
        # one: without this it would get the time the old one stood there —
        # and be counted.)
        if self._left is not None and np.count_nonzero(comp & self._left[1]) > 0:
            start = max(start, min(self._left[0], tr))
        # (taken for a box under the pad at first, then seen to stand in
        # plain view: it stood there since then)
        if self._handover is not None:
            hx, hy, hw, hh = self._handover[2]
            if comp[hy:hy + hh, hx:hx + hw].any():
                start = min(start, self._handover[0])
            self._handover = None
        self._u_cand = self._u_glimpse = self._u_wait = self._u_shot = None
        s = _Session(sid=self._next_sid, start_t=start, last_present_t=tr, born_t=tr)
        self._next_sid += 1
        self._set_geometry(s, (x, y, w, h), comp[y:y + h, x:x + w])
        self._take_ref(s, gray, tr)
        s.geo_t = tr
        self.sessions.append(s)
        log.info("Box at the station (%.0f%% of the view)",
                 100.0 * s.fp_area / self.roi_area)
        self.note = "box arrived"
        if self.cfg.count_pads and c.busy and c.early is not None:
            # Hands were already at work on the box while we were making sure
            # it is a box: that is a reach in progress. It will be judged when
            # it ends, against how the box looked when it arrived (parts never
            # seen uncovered are left out of that comparison).
            early = np.where(c.early_known, c.early, gray)
            s.ref = snapshot(self._crop(early, s.interior))
            s.ref_outer = self._crop(early, s.outer).astype(np.float32)
            s.ref_exclude = ~self._crop(c.early_known, s.interior).copy()
            s.in_reach = True
            s.reach_start_t = c.first_t
            s.hist.clear()
            # The hand may already have left the box while it was being
            # recognised: that quiet time counts towards ending this reach
            # (otherwise a quick next pad would be taken as part of it).
            # "Quiet since" = when the last 2% of the box last moved.
            ox, oy, ow, oh = s.outer
            lm = self.last_motion[oy:oy + oh, ox:ox + ow][s.act_mask]
            last = (float(np.percentile(lm, 100.0 * (1.0 - self.cfg.reach_end_motion)))
                    if lm.size else tr)
            s.quiet_since = last if last < tr else None

    # -- background upkeep ---------------------------------------------------

    def _maintain_background(self, tr: float, small: np.ndarray,
                             fg_raw: np.ndarray, still: np.ndarray) -> None:
        cfg = self.cfg
        protect = np.zeros((self.wh, self.ww), bool)
        for s in self.sessions:
            ox, oy, ow, oh = expand_rect(s.outer, 4, self.ww, self.wh)
            protect[oy:oy + oh, ox:ox + ow] = True
        keep_present = protect.copy()
        # Box-sized things at the spot are never folded into the empty-spot
        # picture while they are being looked at — including while one is set
        # aside for a moment (an arm resting on it, say). A box that stays
        # still for long must not vanish just because of that.
        for c in self.candidates:
            x, y, w, h = c.bbox
            protect[y:y + h, x:x + w] = True

        changed = False
        if self._frame_no % 3 == 0:
            # Follow slow lighting drift on the bare spot.
            upd = ~fg_raw & still & ~protect & self.roi_mask
            cv2.accumulateWeighted(small, self.bg_f, 0.05, mask=_as_u8(upd))
            changed = True
        if self._frame_no % 5 == 0:
            # Anything lying still for a long time without being a box (a
            # dropped pad, a tape gun) is furniture now.
            absorb = fg_raw & ((tr - self.last_motion) >= cfg.absorb_seconds) & ~protect
            if absorb.any():
                self.bg_f[absorb] = small[absorb]
                changed = True
        # Most of the view changed for a long time: lights or camera changed.
        # (Measured outside the box being packed and anything being checked:
        # a big box plus the packer is not a lighting change.)
        free = self.roi_mask & ~protect
        if np.count_nonzero(fg_raw & free) > 0.6 * max(1, np.count_nonzero(free)):
            if self._global_since is None:
                self._global_since = tr
            elif tr - self._global_since >= cfg.relearn_seconds:
                log.warning("Most of the picture changed for %.0f s (lights? camera "
                            "moved?) — re-learning the empty spot", cfg.relearn_seconds)
                self.note = "re-learned the empty spot (lighting or camera changed)"
                self.bg_f[~keep_present] = small[~keep_present]
                self._global_since = None
                changed = True
        else:
            self._global_since = None
        if changed:
            self.bg8 = np.clip(self.bg_f + 0.5, 0, 255).astype(np.uint8)

    # -- reporting -----------------------------------------------------------

    def present_session(self) -> Optional[_Session]:
        return self.sessions[0] if self.sessions else None

    def state_text(self) -> str:
        tr = self._tr
        if self.bg_f is None:
            return "learning the empty packing spot — keep it clear"
        s = self.present_session()
        if s is not None:
            where = "under the pad" if s.hidden else "at the station"
            text = f"box {where}: {_pads(s.pads)}, {tr - s.start_t:.0f} s"
            return text + ("  (hand in box)" if s.in_reach else "")
        live = [c for c in self.candidates if c.label != -1]
        checking = [c for c in live if tr >= c.rejected_until]
        if checking:
            c = max(checking, key=lambda c: c.area)
            return f"something stopped at the spot — checking ({c.age(tr):.1f} s)"
        if live:
            c = max(live, key=lambda c: c.area)
            return f"ignoring an object at the spot: {c.reason}"
        if self._why and tr - self._why_since >= 1.0:
            return f"waiting for a box (ignoring what is at the spot: {self._why})"
        return "waiting for a box"

    def live_stats(self) -> dict:
        s = self.present_session()
        out = {"packing_now": s is not None,
               "station_state": self.state_text(),
               "station_note": self.note}
        if s is not None:
            out.update({"current_pieces": s.pads,
                        "current_elapsed_s": round(max(0.0, self._tr - s.start_t), 1),
                        "hand_in": s.in_reach})
        return out

    def overlay(self) -> dict:
        """Geometry for drawing, in full-frame pixels."""
        zx0, zy0, zx1, zy1 = self.zone
        sessions = []
        for s in self.sessions:
            sessions.append({
                "bbox": self.to_full(s.bbox),
                "interior": self.to_full(s.interior),
                "pads": s.pads,
                "elapsed_s": max(0.0, self._tr - s.start_t),
                "hand_in": s.in_reach,
                "hidden": s.hidden,
            })
        cands = []
        for c in self.candidates:
            if c.label == -1:
                continue
            cands.append({"bbox": self.to_full(c.bbox), "age_s": c.age(self._tr),
                          "rejected": self._tr < c.rejected_until})
        return {
            "outlet": self.to_full(self.outlet) if self.outlet else None,
            # whether paper lies on the stretch right now (None: not watched)
            "outlet_paper": (self._o_paper_now if (self.outlet is not None
                                                  and self.pad_mode == "outlet") else None),
            "roi": self.to_full(self.roi),
            "zone": self.to_full((int(zx0), int(zy0), int(zx1 - zx0), int(zy1 - zy0))),
            "sessions": sessions,
            "candidates": cands,
            "learning": self.bg_f is None,
        }

    def debug_view(self) -> Optional[np.ndarray]:
        """What the detector sees: dim background, orange = differs from the
        empty spot, white = differs AND still (box material), red = moving."""
        if self._dbg is None or self.bg8 is None:
            return None
        fg, stable, motion = self._dbg
        img = (self.bg8 // 3).copy()
        img[fg] = (0, 120, 230)
        img[stable] = (235, 235, 235)
        img[motion] = (40, 40, 230)
        for s in self.sessions:
            x, y, w, h = s.bbox
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (80, 220, 80), 1)
        if (self.ww, self.wh) != (self.fw, self.fh):
            img = cv2.resize(img, (self.fw, self.fh), interpolation=cv2.INTER_NEAREST)
        return img
