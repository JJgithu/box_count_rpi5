"""Packing-station mode: boxes stop in front of the paper machine, get filled
with pads, and slide away. Synthetic videos with known ground truth."""

import shutil
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from make_real_station_video import generate_real_station_video  # noqa: E402
from make_station_video import OUTLET_ZONE, generate_station_video  # noqa: E402

from boxcounter.camera import flicker_safe_exposure         # noqa: E402
from boxcounter.config import AppConfig, StationConfig, load_config  # noqa: E402
from boxcounter.configedit import add_missing, set_values   # noqa: E402
from boxcounter.pipeline import Pipeline                    # noqa: E402
from boxcounter.station import StationMonitor               # noqa: E402

FPS = 15          # fewer frames to render and process; the logic is time-based


def run_station(path, cfg=None, roi=(0.0, 0.0, 1.0, 1.0), photos=False):
    """Feed a video through the station monitor; return the count events."""
    cfg = cfg or StationConfig()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    mon, events, i = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if mon is None:
            mon = StationMonitor(cfg, list(roi), frame.shape[:2], photos=photos)
        events += mon.update(frame, i / fps)
    cap.release()
    return events


def check(events, truth, time_tol=2.0):
    assert len(events) == truth["boxes"], (
        f"boxes: counted {len(events)}, truth {truth['boxes']}")
    pads = [e.pieces for e in events]
    assert pads == truth["pads"], f"pads per box {pads} != truth {truth['pads']}"
    for e, t in zip(events, truth["pack_seconds"]):
        assert abs(e.pack_seconds - t) < time_tol, (
            f"pack time {e.pack_seconds:.1f}s vs truth {t:.1f}s")


def station_pipeline_config(video, data_dir) -> AppConfig:
    cfg = AppConfig()
    cfg.counting.mode = "station"
    cfg.camera.source = "video"
    cfg.camera.video_path = str(video)
    cfg.processing.roi = [0.05, 0.0, 0.90, 1.0]
    cfg.output.data_dir = str(data_dir)
    cfg.web.enabled = False
    cfg.gpio.enabled = False
    return cfg


# -- end to end ---------------------------------------------------------------

def test_boxes_pads_and_pack_time_end_to_end(tmp_path):
    """Three boxes through the whole program: database and CSV rows."""
    video = tmp_path / "station.mp4"
    truth = generate_station_video(str(video), pads_per_box=(3, 2, 4), fps=FPS)
    summary = Pipeline(station_pipeline_config(video, tmp_path / "data")).run()
    assert summary["total"] == truth["boxes"]

    rows = sqlite3.connect(tmp_path / "data" / "boxcount.db").execute(
        "SELECT pieces, pack_seconds FROM events ORDER BY id").fetchall()
    assert [r[0] for r in rows] == truth["pads"]
    for (_, secs), t in zip(rows, truth["pack_seconds"]):
        assert abs(secs - t) < 2.0

    csvs = list((tmp_path / "data").glob("events_*.csv"))
    assert len(csvs) == 1
    lines = csvs[0].read_text().strip().splitlines()
    assert lines[0].startswith("box,timestamp,pads,pack_seconds")
    assert [int(l.split(",")[2]) for l in lines[1:]] == truth["pads"]


def test_hands_alone_are_never_counted(tmp_path):
    """A hand resting on the empty rollers for seconds, then leaving: the
    exact thing the line counter used to count as a box."""
    video = tmp_path / "hands.mp4"
    truth = generate_station_video(str(video), pads_per_box=(), fps=FPS,
                                   rest_hand=True)
    assert truth["boxes"] == 0
    assert run_station(video) == []


@pytest.mark.parametrize("kw", [
    dict(seed=7, pads_per_box=(4, 4), gap_s=0.4),          # fast packer
    dict(seed=8, pads_per_box=(3, 5), gap_s=2.0),          # slow packer
    dict(seed=9, pads_per_box=(2, 3), box_size=(150, 110)),  # small box
    dict(seed=10, pads_per_box=(3, 2), box_size=(260, 190)),  # big box
], ids=["fast-packer", "slow-packer", "small-box", "big-box"])
def test_packing_styles_and_box_sizes(tmp_path, kw):
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), fps=FPS, **kw)
    check(run_station(video), truth)


def test_box_standing_there_at_startup_does_not_break_counting(tmp_path):
    """A box already on the spot when the counter starts becomes part of the
    learned picture; once it is taken away the spot must be repaired, not
    turned into a phantom box, and the following boxes count normally."""
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(3, 2), fps=FPS,
                                   seed=13, box_at_start=2)
    check(run_station(video), truth)


def test_shoving_the_box_is_not_a_pad(tmp_path):
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(3, 2), fps=FPS,
                                   seed=23, nudge_px=18)
    check(run_station(video), truth)


def test_empty_handed_reach_is_not_a_pad(tmp_path):
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(3, 2), fps=FPS,
                                   seed=21, empty_reach=True)
    check(run_station(video), truth)


def test_lighting_change_mid_shift(tmp_path):
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(3, 2, 2), fps=FPS,
                                   seed=24, light_step=0.10)
    check(run_station(video), truth)


def test_packer_who_starts_and_finishes_without_pausing(tmp_path):
    """Real packing: the hand goes for the first pad the moment the box
    arrives, and the box is pushed on the moment the last pad is in. There is
    never a quiet moment before the first or after the last pad."""
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(2, 3, 2), fps=FPS,
                                   seed=31, settle_s=0.0, end_s=0.0)
    check(run_station(video), truth)


@pytest.mark.parametrize("kw", [
    dict(seed=32, gap_s=0.3),
    dict(seed=33, gap_s=0.0, stay_hand=True),
], ids=["short-gaps", "never-stops"])
def test_hands_working_nonstop_never_split_or_lose_a_box(tmp_path, kw):
    """A hand across the middle of the box splits it into two pieces, each
    big enough to pass for a small box: it must stay ONE box, and a box that
    never sees a quiet moment must still be counted, with its time."""
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(2, 3, 2), fps=FPS,
                                   settle_s=0.0, end_s=0.0, **kw)
    events = run_station(video)
    assert len(events) == truth["boxes"]
    for e, t in zip(events, truth["pack_seconds"]):
        assert abs(e.pack_seconds - t) < 2.0


@pytest.mark.parametrize("kw", [
    dict(pads_per_box=(3, 2, 4)),
    # the hand pauses at the outlet, inside the zone, and carries the pad
    # through it: that must stay one reach, not a pad "in the air" plus the
    # pad landing
    dict(seed=1, pads_per_box=(3, 2, 4), fps=30),
    # the zone covers the top of a small box and an arm resting across the
    # rest cuts it in two: the arm must not become part of the box
    dict(seed=9, pads_per_box=(2, 3), box_size=(150, 110), fps=30),
], ids=["default", "pause-at-outlet", "small-box"])
def test_outlet_zone_keeps_reach_counting_exact(tmp_path, kw):
    """With the outlet measured (setup step 3), the hanging paper is left out
    of the box; counting per reach stays exact."""
    video = tmp_path / "v.mp4"
    kw = dict(kw)
    kw.setdefault("fps", FPS)
    truth = generate_station_video(str(video), **kw)
    cfg = StationConfig()
    cfg.outlet_zone = list(OUTLET_ZONE)
    cfg.pad_method = "reach"
    check(run_station(video, cfg), truth)


# -- the real station: big hanging pad, packer right at the box ---------------------

def real_station(tmp_path, outlet=True, box_color=None, setup_box=None, roi=None, **kw):
    """Video of the realistic station plus the config the setup tool makes
    from its three pictures. setup_box: the setup is done with another box
    than the ones in the video ({} = the usual big one)."""
    import station_setup
    kw.setdefault("fps", FPS)
    video = tmp_path / "real.mp4"
    truth = generate_real_station_video(
        str(video), setup_dir=None if setup_box is not None else str(tmp_path), **kw)
    if setup_box is not None:
        generate_real_station_video(None, setup_dir=str(tmp_path),
                                    seed=kw.get("seed", 11), **setup_box)
    cfg = station_config(tmp_path, outlet, roi=roi)
    if box_color:
        cfg.box_color = box_color
    return video, truth, cfg


def station_config(tmp_path, outlet=True, pictures=False, roi=None, **setup_kw) -> StationConfig:
    """The settings the setup tool makes from its three pictures in
    tmp_path (pictures: take them first, of the usual big box). The tool's
    own decisions (station_setup.measure), not a copy of them."""
    import station_setup
    if pictures:
        generate_real_station_video(None, setup_dir=str(tmp_path), **setup_kw)
    app = AppConfig()
    if roi is not None:
        app.processing.roi = list(roi)
    empty = cv2.imread(str(tmp_path / "setup_empty.png"))
    box = cv2.imread(str(tmp_path / "setup_box.png"))
    after = cv2.imread(str(tmp_path / "setup_outlet.png"))
    if outlet:
        res, updates, facts = station_setup.measure(empty, box, after, app)
        assert updates is not None, f"the setup refused the box: {facts['refused']}"
        assert facts["stretch"], "the setup must find the paper between machine and box"
        assert updates.get("station.outlet_zone") and updates.get("station.outlet_toward")
        assert facts["check"]["paper"] and facts["check"]["tells_apart"]
    else:
        res = station_setup.analyse(empty, box, app)
        assert res["found"]
        updates = station_setup.propose(res, app)
    cfg = app.station
    for key, value in updates.items():
        if key.startswith("station."):
            setattr(cfg, key.split(".", 1)[1], value)
    return cfg


@pytest.mark.parametrize("kw", [
    dict(seed=1, pads_per_box=(3, 2, 4)),
    # the hand never leaves the box and nothing ever pauses
    dict(seed=19, pads_per_box=(3, 2, 3), stay_hand=True, gap_s=0.0,
         settle_s=0.0, end_s=0.0),
    # pushing the hanging pad aside, re-arranging paper in the box: no pads
    dict(seed=23, pads_per_box=(2, 2, 2), brush=True, rearrange=True),
    # the machine takes its time: the outlet is bare for a while
    dict(seed=11, pads_per_box=(3, 2), emerge_delay_s=1.5, emerge_s=1.0),
    # the pad is grabbed right at the outlet; the next follows at once
    dict(seed=22, pads_per_box=(3, 2), grab_high=True, emerge_delay_s=0.05,
         emerge_s=0.3),
    dict(seed=4, pads_per_box=(2, 3), box_size=(230, 240)),
], ids=["plain", "never-pauses", "brush-and-rearrange", "slow-machine",
        "grabbed-at-outlet", "small-box"])
def test_real_station_pads_counted_at_the_machine(tmp_path, kw):
    """The pad hangs deep into the box and is replaced by the machine on its
    own; the packer stands against the box. Pads are counted where they
    come out: one per pad pulled off, however it is stuffed in."""
    video, truth, cfg = real_station(tmp_path, **kw)
    check(run_station(video, cfg), truth)


@pytest.mark.parametrize("kw", [
    dict(seed=8, pads_per_box=(3, 2, 2), packer_leaves=True),
    dict(seed=15, pads_per_box=(1, 1, 1, 1)),
    dict(seed=7, pads_per_box=(3, 2, 2), packer_at_start=True),
    dict(seed=6, pads_per_box=(3, 2, 2), box_gap_s=0.5),
], ids=["packer-steps-in-and-out", "four-boxes", "packer-there-at-start", "short-gaps"])
def test_real_station_without_the_colour_check(tmp_path, kw):
    """box_color: any. The box runs out of the picture at the top and the pad
    cuts it in two: each half is a tall strip at the picture edge, shaped
    like an arm, and the packer leans in right above it. Every box counts,
    with its pads and its time."""
    video, truth, cfg = real_station(tmp_path, box_color="any", **kw)
    check(run_station(video, cfg), truth)


def test_real_station_a_new_pad_lying_on_the_rollers_is_not_a_box(tmp_path):
    """After a box has left, the pad the machine pushed out lies on the
    rollers where the next box will stand — paper-coloured, still, and as
    big as a small box. It is in the pad's lane: never a box."""
    video, truth, cfg = real_station(tmp_path, seed=23, pads_per_box=(2, 2, 2),
                                     brush=True, rearrange=True, box_gap_s=3.0,
                                     box_color="any")
    check(run_station(video, cfg), truth)


# -- boxes of every size with one setup ---------------------------------------------

PAD = (168, 196)        # a real pad is about this wide, whatever the box
BIG = (318, 270, -24)   # (width, height, top): runs out of the picture at the top


def small(w, h, near=246):
    """A small box in full view, its near edge where the big box has its own:
    it stands UNDER the pad, which is wider and longer."""
    return dict(box_size=(w, h), box_top=near - h, pad_width=PAD)


@pytest.mark.parametrize("kw", [
    dict(seed=3, pads_per_box=(1, 2, 1), **small(150, 96)),
    dict(seed=5, pads_per_box=(2, 3), **small(96, 150)),
    # packed without a pause, the next box following at once
    dict(seed=13, pads_per_box=(2, 2, 1), box_gap_s=0.5, **small(150, 96)),
    # the machine takes its time: the box leaves while no pad lies there
    dict(seed=15, pads_per_box=(1, 2), emerge_delay_s=1.5, emerge_s=1.0, **small(150, 96)),
    # ... or is so quick that the box is uncovered for a few frames only,
    # the hand still in it, and never seen whole
    dict(seed=38, pads_per_box=(1, 2), emerge_delay_s=0.2, emerge_s=0.4, **small(150, 96)),
    # the camera's full frame rate
    dict(seed=3, pads_per_box=(1, 2, 1), fps=30, **small(150, 96)),
    # closer to the machine than the box of the setup stood: on the far part
    # of the stretch of paper
    dict(seed=10, pads_per_box=(1, 2, 1), **small(150, 96, near=280)),
    # big and small boxes in turn
    dict(seed=24, pads_per_box=(2, 1, 3, 1), pad_width=PAD,
         boxes=[BIG, (150, 96, 150), BIG, (110, 110, 136)]),
    dict(seed=26, pads_per_box=(1, 2, 2, 1), pad_width=PAD, box_gap_s=0.6,
         boxes=[(150, 96, 150), (150, 96, 150), BIG, (150, 96, 150)]),
], ids=["small", "small-upright", "no-pause", "slow-machine", "fast-machine",
        "30-fps", "close-to-the-machine", "big-and-small", "small-small-big-small"])
def test_small_boxes_under_the_pad_count_with_the_setup_of_a_big_box(tmp_path, kw):
    """A box narrower than the pad stands under it: as long as a pad lies
    there the camera sees next to nothing of it. It shows each time the pad
    is pulled out — that is when it is found — and it cannot get under the
    pad or away unseen. The setup was done once, with the usual big box."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, **kw)
    check(run_station(video, cfg), truth)


def test_a_pad_taken_away_from_the_empty_spot_is_no_box(tmp_path):
    """Between boxes the packer pulls the pad out and takes it along. The
    spot shows rollers while the pad is away: nothing to count, with small
    boxes around or without."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, seed=22, stray_pull=True,
                                     pads_per_box=(1, 2, 1), **small(150, 96))
    check(run_station(video, cfg), truth)


def test_boxes_under_the_pad_can_be_switched_off(tmp_path):
    video, truth, cfg = real_station(tmp_path, setup_box={}, seed=3,
                                     pads_per_box=(1, 1), **small(150, 96))
    cfg.boxes_under_pad = False
    assert run_station(video, cfg) == []


@pytest.mark.parametrize("kw", [
    dict(seed=41, pads_per_box=(2, 2, 1), fold_aside=True, **small(150, 96)),
    dict(seed=43, pads_per_box=(3, 2), fold_aside=True, emerge_delay_s=0.1, emerge_s=0.3,
         fold_s=1.2, **small(150, 96)),
], ids=["bunched-aside", "bunched-aside-fast-machine"])
def test_a_pad_bunched_up_beside_a_small_box_is_not_a_box_leaving(tmp_path, kw):
    """The pad is wider than a small box, so the packer pulls it out to one
    side and bunches it up there, in full view, before it goes in. That is
    something paper-coloured and box-sized on the move beside the pad — but
    it neither comes out from under the pad nor reaches the side of the
    picture. The box under the pad stays one box, and when it came in is not
    forgotten over it."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, **kw)
    check(run_station(video, cfg), truth)


@pytest.mark.parametrize("kw", [
    dict(seed=39, pads_per_box=(2, 1, 2), **small(250, 160)),
    dict(seed=43, pads_per_box=(1, 1, 1), **small(220, 140)),
], ids=["a-little-wider", "one-pad-each"])
def test_boxes_a_little_wider_than_the_pad(tmp_path, kw):
    """Wider than the pad, but not by much: what shows left and right of the
    lying pad is too little for a box. Such a box is found like one under the
    pad — also with a single pad, which uncovers it just once — and seen
    leaving although it hides the place right beside the pad's path."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, **kw)
    check(run_station(video, cfg), truth)


SHIPPED = (0.05, 0.0, 0.90, 1.0)     # the region the counter looks at, as it ships


@pytest.mark.parametrize("kw", [
    dict(seed=313, pads_per_box=(1, 1, 1, 1), slide_s=0.6, **small(300, 96)),
    dict(seed=319, pads_per_box=(1, 1, 1, 1), slide_s=0.6, **small(280, 120)),
    dict(seed=307, pads_per_box=(1, 1, 1, 1), slide_s=0.6, **small(220, 140)),
    dict(seed=315, pads_per_box=(1, 1, 1, 1), slide_s=1.0, **small(300, 96)),
    dict(seed=314, pads_per_box=(2, 1, 2), slide_s=0.6, fps=30, **small(300, 96)),
], ids=["wide-and-flat", "wide", "as-wide-as-the-pads-path", "sliding-in-a-second", "30-fps"])
def test_boxes_a_little_wider_than_the_pad_in_the_region_that_ships(tmp_path, kw):
    """A box half as wide as the view fills most of what the camera sees
    beside the pad: there is hardly any room left to watch it slide out, or
    the next one in. Each one is a box of its own all the same — it shows on
    both sides of the pad, and when the rollers are back in both places it
    has left. (Some of them show just enough to be found the usual way.)"""
    video, truth, cfg = real_station(tmp_path, setup_box={}, roi=SHIPPED, **kw)
    check(run_station(video, cfg, roi=SHIPPED), truth, time_tol=1.0)


def test_boxes_sliding_slowly_are_counted_once_each(tmp_path):
    """A box that takes two seconds to slide in and out: one half of it
    stands still before the other, and on its way out it stands "still" long
    enough to be found again a little further on. One box each all the same,
    and never one with no pads."""
    video, truth, cfg = real_station(
        tmp_path, setup_box={}, seed=47, pads_per_box=(2, 2, 1), slide_s=2.0,
        pad_width=PAD, boxes=[BIG, (150, 96, 150), BIG])
    check(run_station(video, cfg), truth)


def test_a_box_that_takes_five_seconds_to_slide_in_is_one_box(tmp_path, caplog):
    """Sliding in that slowly, the half of the box that comes first stands
    "still" and is taken as the box before the other half, across the pad's
    lane, has stopped. That half comes late — and is part of the box all
    the same (it is one piece with it, the lane between them left to the
    paper): or the box would seem to leave early, and what is left of it
    would be found as another box with no pads."""
    import logging
    video, truth, cfg = real_station(
        tmp_path, setup_box={}, seed=212, pads_per_box=(3, 2, 2), boxes=[BIG] * 3,
        slide_s=5.0, box_gap_s=0.5)
    with caplog.at_level(logging.INFO, logger="boxcounter.station"):
        events = run_station(video, cfg)
    check(events, truth)
    assert how_found(caplog) == "uuu"


def test_a_box_beside_the_pads_path_is_not_the_box_being_packed(tmp_path):
    """Where pads are counted at the machine, the box being packed is the
    one the pad comes out into. A box standing beside it — waiting, or put
    aside — is not a box at the station, however box-like it is."""
    cfg = station_config(tmp_path, pictures=True, seed=3)
    mon = StationMonitor(cfg, [0.0, 0.0, 1.0, 1.0], (480, 640))
    picture = np.zeros((mon.wh, mon.ww, 3), np.uint8)
    beside = np.zeros((mon.wh, mon.ww), bool)
    beside[20:100, 4:64] = True
    assert not (beside & mon.band_mask).any()
    ok, why = mon._accept(beside, int(beside.sum()), picture)
    assert not ok and "beside the pad's path" in why
    # (per reach, the pad's path is not known: no such rule)
    assert StationMonitor(StationConfig(), [0.0, 0.0, 1.0, 1.0], (480, 640)).band_mask is None


@pytest.mark.parametrize("deep", [50, 100, 123])
def test_a_box_with_the_pad_at_one_end_where_little_of_the_pads_path_is_in_view(deep):
    """The pad comes out into one END of a wide box, and the camera sees only
    a short piece of the pad's path beyond the stretch: all that shows of
    the box in that path is a narrow strip on one side of the pad. It is
    the box the pad comes out into all the same — also a box that stands
    closer to the machine than the box of the setup did."""
    rollers, machine, card = (120, 122, 118), (70, 50, 40), (60, 100, 130)
    pads = ((98, 133, 140), (124, 159, 167))
    cfg = StationConfig()
    cfg.zone, cfg.min_box_frac, cfg.max_box_frac = [0.0, 0.0, 1.0, 0.746], 0.06, 0.98
    cfg.outlet_zone, cfg.outlet_toward = [0.688, 0.229, 0.222, 0.517], [0.799, 0.106]
    mon = StationMonitor(cfg, [0.0, 0.0, 1.0, 1.0], (240, 320))
    assert int(mon.band_mask.any(axis=1).sum()) < 60, "little of the path in view"
    pulls = (7.0, 16.0)

    def picture(t):
        img = np.empty((240, 320, 3), np.uint8)
        img[:], img[176:] = rollers, machine
        if 5.0 <= t < 11.0 or 14.0 <= t < 20.0:
            img[0:deep, 20:300] = card
        if not any(p <= t < p + 0.5 for p in pulls):     # (bare for half a second)
            img[0:179, 220:290] = pads[sum(1 for p in pulls if t >= p) % 2]
        return img

    events = []
    for i in range(1, 26 * 15 + 1):
        events += mon.update(picture(i / 15.0), i / 15.0)
    assert [(e.pieces, round(e.pack_seconds)) for e in events] == [(1, 6), (1, 6)], mon.note


def how_found(caplog):
    """How each box of the run was found, from the log: "u" the usual way
    (it shows beside the pad), "h" under the pad."""
    how = ""
    for message in caplog.messages:
        if message.startswith("Box at the station"):
            how += "u"
        elif message.startswith("Box under the pad"):
            how += "h"
    return how


@pytest.mark.parametrize("kw,found", [
    (dict(seed=71, pads_per_box=(2, 1), emerge_delay_s=6.0, emerge_s=1.0), "uu"),
    (dict(seed=73, pads_per_box=(2, 1), emerge_delay_s=6.0, slide_s=2.0), "uu"),
    (dict(seed=76, pads_per_box=(2, 1, 2), emerge_delay_s=6.0, pad_width=PAD,
          boxes=[BIG, (150, 96, 150), BIG]), "uhu"),
], ids=["slow-machine", "sliding-in-slowly", "big-and-small"])
def test_boxes_that_come_while_no_pad_lies_between_machine_and_box(tmp_path, caplog, kw,
                                                                   found):
    """A machine that pushes out the next pad only after a while (or when a
    pedal is pressed): the box comes to stand on bare rollers, in plain
    view. A big one has only just stopped when it is looked at, and does not
    show whole yet — it must still be found the usual way, not taken for a
    box under the pad (which is followed far less well). A small one is
    found from there all the same."""
    import logging
    video, truth, cfg = real_station(tmp_path, setup_box={}, **kw)
    with caplog.at_level(logging.INFO, logger="boxcounter.station"):
        events = run_station(video, cfg)
    check(events, truth)
    assert how_found(caplog) == found


def test_what_moves_along_is_not_standing_under_the_pad():
    moved = StationMonitor._moved_on
    was = (100, 50, 60, 40)
    assert not moved(was, (100, 50, 60, 40))
    assert not moved(was, (96, 48, 68, 44)), "growing: more of it shows"
    assert not moved(was, (110, 50, 50, 40)), "one edge hidden by a hand"
    assert moved(was, (104, 50, 60, 40)), "sliding along the rollers"
    assert moved(was, (100, 45, 60, 40))


def test_a_big_box_taken_for_one_under_the_pad_is_handed_to_the_usual_way(tmp_path, caplog,
                                                                         monkeypatch):
    """Should a big box be taken for a box under the pad all the same (here:
    the care taken against that is switched off), it shows well on both
    sides of the pad the next moment: it is handed to the usual way, with
    the time it has stood there."""
    import logging
    from boxcounter import station
    monkeypatch.setattr(station, "_UNDER_SURE_S", 0.0)
    monkeypatch.setattr(StationMonitor, "_moved_on", staticmethod(lambda was, now: False))
    video, truth, cfg = real_station(tmp_path, setup_box={}, seed=71, pads_per_box=(2, 1),
                                     emerge_delay_s=6.0, emerge_s=1.0, fps=30)
    with caplog.at_level(logging.INFO, logger="boxcounter.station"):
        events = run_station(video, cfg)
    assert any("left to the usual way" in m for m in caplog.messages), how_found(caplog)
    check(events, truth)
    assert how_found(caplog).endswith("u")


def test_a_big_box_taken_for_one_under_the_pad_is_handed_over_while_the_pad_lies(tmp_path,
                                                                                caplog):
    """The pad is pulled away just before a big box comes, and the machine
    pushes out the next one as the box stops: the box is seen in part, a pad
    on its way, and taken for one under the pad. With the pad lying a box
    under it shows nothing beside the pad; this one shows its two sides as
    soon as it stands. It is handed to the usual way then — not at its
    first pad, and not with the box queueing up beside it for a part."""
    import logging
    video, truth, cfg = real_station(
        tmp_path, setup_box={}, seed=91, pads_per_box=(2, 1, 2), queue=True,
        stray_pull=True, stray_wait_s=0.6, emerge_delay_s=1.0)
    with caplog.at_level(logging.INFO, logger="boxcounter.station"):
        events = run_station(video, cfg)
    assert "h" in how_found(caplog), "the scene: a big box taken for one under the pad"
    assert any("left to the usual way" in m for m in caplog.messages)
    assert len(events) == truth["boxes"]
    for k, (e, pads, seconds) in enumerate(zip(events, truth["pads"], truth["pack_seconds"])):
        assert abs(e.pack_seconds - seconds) < 1.0, f"box {k + 1}: {e.pack_seconds:.1f} s"
        # (a pad pulled away a moment before a box came counts for that box)
        assert pads <= e.pieces <= pads + 1, f"box {k + 1}: {e.pieces} pads"


def test_another_box_where_one_under_the_pad_was_taken_to_stand(tmp_path, caplog):
    """A box in plain view shows where a box under the pad is taken to
    stand. If what shows of it beside the pad was there when that box was
    found, it is the same box, and goes on the usual way from when it came.
    If it came later, it is another box: the one under the pad left unseen
    and is counted, the other is found as a box of its own."""
    import logging
    from boxcounter.station import _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640))
    mon.fg_since = np.zeros((mon.wh, mon.ww), np.float32)
    box = np.zeros((mon.wh, mon.ww), bool)
    box[10:110, 80:270] = True                       # a big box across the pad's path
    box &= mon.zone_mask
    assert mon._shows_plain(box)

    def under_the_pad(born):
        s = _Session(sid=len(mon.sessions) + 7, start_t=born - 1.0, last_present_t=29.0,
                     hidden=True, born_t=born, seen_t=24.0, plain_seen=24.0)
        s.bbox, s.fp, s.fp_area = (150, 40, 50, 40), np.ones((40, 50), bool), 2000
        s.pads = 1
        mon.sessions.append(s)
        return s

    with caplog.at_level(logging.INFO, logger="boxcounter.station"):
        # ... the same box: it stood there when the one "under the pad" was found
        mon.fg_since[box] = 19.5
        same = under_the_pad(born=20.0)
        assert mon._hand_over(same, 30.0, (80, 10, 190, 100), box) is None
        assert same not in mon.sessions and mon._handover[0] == same.start_t
        assert "left to the usual way" in caplog.messages[-1]
        # ... another box: it came ten seconds after that one was found
        mon.fg_since[box] = 30.0
        other = under_the_pad(born=20.0)
        mon._hand_over(other, 31.0, (80, 10, 190, 100), box)
        assert other not in mon.sessions
        assert any("another box stands in its place" in m for m in caplog.messages)
        assert other.last_present_t == pytest.approx(25.0), "a moment after it was last seen"
        assert mon._handover[0] == pytest.approx(30.0), "the other box came then"


@pytest.mark.parametrize("kw", [
    dict(seed=91, pads_per_box=(2, 1, 2), queue=True),
    dict(seed=97, pads_per_box=(2, 2), bystander=(0, 150, 200, 10)),
    dict(seed=99, pads_per_box=(2, 1), bystander=(0, 170, 300, -24)),
    dict(seed=103, pads_per_box=(2, 1, 2), queue=True, pad_width=PAD,
         boxes=[BIG, (150, 96, 150), BIG]),
], ids=["the-next-box-queues-up", "a-box-put-aside", "a-bigger-one-put-aside",
        "queue-of-big-and-small"])
def test_a_box_waiting_beside_the_pads_path_is_left_alone(tmp_path, caplog, kw):
    """The next box slides up behind the one being packed and waits there,
    or a box stands beside the pad's path all along. It is not part of the
    box being packed (which would then never be seen leaving), and it is
    not counted where it stands: every box packed counts once, with its own
    time."""
    import logging
    video, truth, cfg = real_station(tmp_path, setup_box={}, **kw)
    with caplog.at_level(logging.INFO, logger="boxcounter.station"):
        events = run_station(video, cfg)
    # (a small box that waited beside the pad and was then moved under it
    # is found at its first pad: its time starts there)
    check(events, truth, time_tol=2.5 if "boxes" in kw else 1.5)
    assert not any("outline extended" in m for m in caplog.messages)


def test_a_box_put_aside_does_not_lend_its_past_to_the_box_that_comes_next_to_it(tmp_path):
    """A box stands beside the pad's path all along, put aside a hand's width
    from where the boxes are packed. What is followed there is that box —
    not the one that then comes to stand IN the pad's path next to it: that
    one is looked at afresh. (It was taken for the same thing going on: with
    hands at work on the new box straight away it got the other's outline
    as well, was never seen leaving, and every box after it went into the
    same count; and its time began when the other had been put there.)"""
    video, truth, cfg = real_station(
        tmp_path, setup_box={}, roi=SHIPPED, seed=525, pads_per_box=(1, 2, 1), fps=30,
        bystander=(520, 160, 200, 10), **small(250, 160))
    check(run_station(video, cfg, roi=SHIPPED), truth, time_tol=1.0)


@pytest.mark.parametrize("kw", [
    dict(seed=101, pads_per_box=(3, 2), boxes=[(700, 270, -24)] * 2),
    dict(seed=108, pads_per_box=(2, 3), boxes=[(800, 296, -24)] * 2),
    dict(seed=127, pads_per_box=(2, 2), boxes=[(318, 300, -24)] * 2),
], ids=["wider-than-the-picture", "wider-and-deeper", "closer-to-the-machine"])
def test_boxes_bigger_than_the_picture_with_the_setup_of_the_usual_box(tmp_path, kw):
    """A box that runs out of the picture on three sides, or reaches closer
    to the machine than the box of the setup did (it then stands on the far
    part of the stretch of paper, and cardboard is paper-coloured): counted
    like any other, pads and all."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, **kw)
    check(run_station(video, cfg), truth)


@pytest.mark.parametrize("kw", [
    dict(seed=51, pads_per_box=(1, 2), **small(150, 96)),
    dict(seed=52, pads_per_box=(2, 2)),
], ids=["small-boxes", "big-boxes"])
def test_an_arm_across_the_paper_at_the_machine_is_no_pad_and_no_box(tmp_path, kw):
    """Between boxes someone leans on the machine, a dark sleeve across the
    paper right where it comes out. The stretch looks bare there — but the
    pad never moved: no pad was taken, and the pad lying on the rollers is
    not a box that showed up under it."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, lean=True, **kw)
    check(run_station(video, cfg), truth)


def test_real_station_with_the_region_of_interest_that_ships(tmp_path):
    """config.yaml leaves out a strip at both sides of the picture: setup and
    counting with that region, small boxes and big ones."""
    roi = (0.05, 0.0, 0.90, 1.0)
    video, truth, cfg = real_station(
        tmp_path, setup_box={}, roi=roi, seed=24, pads_per_box=(2, 1, 2), pad_width=PAD,
        boxes=[BIG, (150, 96, 150), BIG])
    check(run_station(video, cfg, roi=roi), truth)


@pytest.mark.parametrize("stretch,box_mid", [
    ([0.12, 0.53, 0.28, 0.20], (0.26, 0.25)),      # the machine far to the left
    ([0.62, 0.53, 0.28, 0.20], (0.76, 0.25)),      # ... far to the right
    ([0.30, 0.10, 0.20, 0.12], (0.40, 0.60)),      # at the top, off the middle
    ([0.70, 0.60, 0.14, 0.26], (0.35, 0.73)),      # at the right, low down
], ids=["left", "right", "top", "side"])
def test_the_pad_runs_towards_the_box_wherever_the_machine_is(stretch, box_mid):
    """With the stretch found, the zone is the whole box side of the
    machine: its middle is the middle of the picture and says nothing about
    where the box is. Which way the pad runs is what the setup measured
    (outlet_toward) — and without that, what the zone itself says: it ends
    at the machine's end of the stretch."""
    import station_setup
    from boxcounter.station import outlet_end, outlet_lane
    roi = [0.0, 0.0, 1.0, 1.0]
    zone = station_setup.station_zone(stretch, [box_mid[0] - 0.1, box_mid[1] - 0.1, 0.2, 0.2],
                                      roi)
    want_end = outlet_end(stretch, 320, 240, box_mid)
    lx, ly, lw, lh = outlet_lane(stretch, 320, 240, box_mid)
    want_lane = np.zeros((240, 320), bool)
    want_lane[max(0, ly):ly + lh, max(0, lx):lx + lw] = True
    for toward in ([box_mid[0], box_mid[1]], []):
        cfg = StationConfig()
        cfg.zone, cfg.outlet_zone, cfg.outlet_toward = zone, stretch, toward
        mon = StationMonitor(cfg, roi, (480, 640))
        assert mon.mouth_end == want_end, f"saved direction {toward}"
        assert (mon.lane_mask == want_lane).all(), f"saved direction {toward}"


def test_setup_tool_wants_a_box_that_shows_beside_the_pad(tmp_path):
    """Done with a box that stands under the pad, the setup has nothing to
    measure: it must say so (and ask for a big box), not save nonsense."""
    import station_setup
    generate_real_station_video(None, setup_dir=str(tmp_path), seed=3, **small(150, 96))
    res, updates, facts = station_setup.measure(
        cv2.imread(str(tmp_path / "setup_empty.png")),
        cv2.imread(str(tmp_path / "setup_box.png")),
        cv2.imread(str(tmp_path / "setup_outlet.png")), AppConfig())
    assert updates is None and facts["refused"] in ("no box", "hardly shows")


def test_setup_tool_keeps_the_settings_of_its_box_without_the_stretch(tmp_path, monkeypatch):
    """The station-wide settings (boxes anywhere on the box side, of any
    size) rely on the pad's lane being known. Where the stretch of paper
    cannot be used — not found, or not confirmed by the picture of the next
    pad — the settings must be those of the box shown, as before."""
    import station_setup
    generate_real_station_video(None, setup_dir=str(tmp_path), seed=3)
    app = AppConfig()
    empty, box, after = (cv2.imread(str(tmp_path / f"setup_{name}.png"))
                         for name in ("empty", "box", "outlet"))
    res, good, facts = station_setup.measure(empty, box, after, app)
    assert facts["stretch"] and good["station.zone"][:3] == [0.0, 0.0, 1.0]
    assert good["station.max_box_frac"] == 0.98 and len(good["station.outlet_toward"]) == 2
    plain = station_setup.propose(res, app)

    def same_as_plain(updates):
        assert all(updates[k] == plain[k] for k in
                   ("station.zone", "station.min_box_frac", "station.max_box_frac"))
        assert updates["station.outlet_zone"] == [] and updates["station.outlet_toward"] == []

    # the picture of the next pad does not show paper on the stretch
    monkeypatch.setattr(station_setup, "check_outlet",
                        lambda *a, **k: {"paper": False, "tells_apart": False})
    res, updates, facts = station_setup.measure(empty, box, after, app)
    assert not facts["stretch"] and facts["why"] == "check failed"
    same_as_plain(updates)
    monkeypatch.undo()
    # no paper between machine and box at all
    monkeypatch.setattr(station_setup, "find_outlet", lambda *a, **k: None)
    res, updates, facts = station_setup.measure(empty, box, after, app)
    assert not facts["stretch"] and facts["why"] == "no paper"
    same_as_plain(updates)


def setup_pictures(box, pad_dx=0, pad_width=180, next_pad=True, seed=3, pad_out=False,
                   others=()):
    """The three pictures of the setup, drawn with the simulator's parts:
    the empty spot with the pad lying there, a box (x, width, height, top)
    under that pad, and the box with the next pad (next_pad False: taken
    before the machine pushed it out). pad_dx: the pad comes out that many
    pixels right of the middle of the machine. pad_out: the pad is so long
    that it runs out of the picture at the far edge. others: more boxes
    (x, width, height, top) standing there in all three pictures."""
    import make_real_station_video as sim
    rng = np.random.default_rng(seed)
    bg = sim._background(rng)

    def pad(width, length, dx):
        tex, mask = sim._hang_texture(width, length, rng)
        return {"tex": tex, "mask": mask, "len": float(mask.shape[0]), "dx": float(dx),
                "shear": 0.0, "pull": 0.0}

    x, w, h, top = box
    length = sim.OUTLET_Y + (30 if pad_out else -60)
    first = pad(pad_width, length, pad_dx)
    beside = [{"x": ox, "w": ow, "h": oh, "top": otop, "color": (84, 124, 152),
               "contents": []} for ox, ow, oh, otop in others]
    base = {"box": None, "hang": first, "hand": None, "carry": None, "body": None,
            "others": beside}
    stands = {"x": x, "color": (84, 124, 152), "contents": [], "n": 0, "parked": True,
              "w": w, "h": h, "top": top}
    later = pad(int(0.96 * pad_width), length - 30, pad_dx + 5) if next_pad else None
    return tuple(sim._render(bg, st, w, h) for st in
                 (base, dict(base, box=stands), dict(base, box=stands, hang=later)))


def test_setup_tool_refuses_a_small_box_that_peeps_out_on_one_side_of_the_pad():
    """A box under the pad that shows on one side only: the sliver is found
    as "the box" and the whole pad lies over it. Its settings — a strip for
    a zone, boxes from 2% of the picture — must not be saved either."""
    import station_setup
    empty, box, after = setup_pictures((230, 180, 150, 96), pad_width=160)
    for third in (after, None):
        res, updates, facts = station_setup.measure(empty, box, third, AppConfig())
        assert res["found"] and res["area_frac"] < station_setup.SMALL_BOX
        assert updates is None and facts["refused"] == "hardly shows", facts


def test_setup_tool_with_a_box_wider_than_the_region_the_counter_looks_at():
    """The setup is best done with a big box. Of one wider than the region
    of interest, the part outside that region is cardboard "outside the
    box's outline" as well: it must not be taken for the stretch of paper."""
    import station_setup
    app = AppConfig()
    app.processing.roi = [0.05, 0.0, 0.9, 1.0]
    empty, box, after = setup_pictures((0, 640, 330, -24), pad_width=168)
    res, updates, facts = station_setup.measure(empty, box, after, app)
    assert facts["stretch"], facts["why"]
    zx, zy, zw, zh = updates["station.outlet_zone"]
    assert 0.3 < zx and zx + zw < 0.8 and zy > 0.6, "the paper, in front of the machine"
    assert updates["station.max_box_frac"] == 0.98


def test_setup_tool_says_so_when_the_third_picture_was_taken_too_early():
    """Step 3 before the machine has pushed out the next pad: no paper lies
    on the stretch in that picture. That is not "the camera cannot see the
    paper" (it did, in step 2) — the tool must ask for the step again."""
    import station_setup
    empty, box, after = setup_pictures((193, 318, 270, -24), next_pad=False)
    res, updates, facts = station_setup.measure(empty, box, after, AppConfig())
    assert not facts["stretch"] and facts["why"] == "check failed", facts
    assert updates["station.outlet_zone"] == []
    # (taken at the right moment, the same station is measured fine)
    empty, box, after = setup_pictures((193, 318, 270, -24))
    assert station_setup.measure(empty, box, after, AppConfig())[2]["stretch"]


def test_setup_tool_knows_which_way_the_pad_runs_with_the_pad_at_one_end_of_the_box():
    """A wide box cut off by the picture edge shows a shallow outline. With
    the pad coming out into one end of it, the middle of that outline lies
    more to the side of the stretch than ahead of it — and the pad does not
    run sideways for that."""
    import station_setup
    empty, box, after = setup_pictures((40, 560, 224, -24), pad_dx=150, pad_width=150)
    app = AppConfig()
    res, updates, facts = station_setup.measure(empty, box, after, app)
    assert facts["stretch"], facts["why"]
    zx, zy, zw, zh = updates["station.outlet_zone"]
    tx, ty = updates["station.outlet_toward"]
    assert abs(tx - (zx + zw / 2)) < 0.01 and ty < zy, "straight on from the stretch"
    assert updates["station.zone"] == pytest.approx([0.0, 0.0, 1.0, zy + zh], abs=0.005)
    cfg = app.station
    for key, value in updates.items():
        if key.startswith("station."):
            setattr(cfg, key.split(".", 1)[1], value)
    mon = StationMonitor(cfg, [0.0, 0.0, 1.0, 1.0], (480, 640))
    assert mon._upright
    lane = np.nonzero(mon.lane_mask)
    assert lane[0].max() < zy * 240 + 2 and abs(lane[1].mean() - (zx + zw / 2) * 320) < 4
    # ... and the counter finds the box of the setup standing there
    for i in range(1, 76):
        mon.update(empty if i <= 30 else box, i / 15.0)
    assert len(mon.sessions) == 1 and not mon.sessions[0].hidden, mon.note


@pytest.mark.parametrize("other", [(527, 150, 146, 100), (527, 318, 270, -24),
                                   (-3, 180, 146, 100)],
                         ids=["a-smaller-one", "the-next-big-one", "on-the-other-side"])
def test_setup_tool_with_another_box_standing_next_to_the_box_of_the_setup(other):
    """Cardboard is paper-coloured. Another box standing right next to the
    box of the setup — the next one of the queue — is the biggest paper-
    coloured thing that touches its outline, and must not be taken for the
    stretch of paper (pads would never count). The stretch is the piece the
    pad goes on from towards the box, in the picture of the empty spot."""
    import station_setup
    big = (193, 318, 270, -24)
    _, alone, facts = station_setup.measure(*setup_pictures(big), AppConfig())
    assert facts["stretch"], facts["why"]
    _, updates, beside = station_setup.measure(*setup_pictures(big, others=[other]),
                                               AppConfig())
    assert beside["stretch"], beside["why"]
    for key in ("station.outlet_zone", "station.outlet_toward", "station.zone"):
        assert updates[key] == pytest.approx(alone[key], abs=0.02), key
    assert updates["station.min_box_frac"] == alone["station.min_box_frac"]
    assert facts["goes_on"] and beside["goes_on"]


@pytest.mark.parametrize("box,pad_dx,pad_width", [
    ((40, 560, 224, -24), 150, 150), ((246, 318, 270, -24), 0, 180),
    ((140, 318, 270, -24), 0, 180),
], ids=["pad-at-one-end", "off-the-middle", "off-the-middle-the-other-way"])
def test_setup_tool_with_the_box_off_the_middle_and_the_pad_running_out_of_the_picture(
        box, pad_dx, pad_width):
    """A pad that lies through the box and on out of the picture cuts the
    box in two as the camera sees it. Off the middle, one of the two parts
    is narrow — and still part of the box: or the pad would lie BESIDE "the
    box", be taken whole for the stretch, and run sideways."""
    import station_setup
    empty, shown, after = setup_pictures(box, pad_dx=pad_dx, pad_width=pad_width,
                                         pad_out=True)
    res, updates, facts = station_setup.measure(empty, shown, after, AppConfig())
    x, y, w, h = res["bbox"]
    assert abs(2 * x - box[0]) <= 8 and abs(2 * (x + w) - (box[0] + box[1])) <= 8, \
        "the whole box, both sides of the pad"
    assert facts["stretch"], facts["why"]
    zx, zy, zw, zh = updates["station.outlet_zone"]
    tx, ty = updates["station.outlet_toward"]
    assert zy > 0.4, "the stretch lies between the machine and the box"
    assert abs(tx - (zx + zw / 2)) < 0.01 and ty < zy, "straight on from the stretch"
    assert updates["station.zone"] == pytest.approx([0.0, 0.0, 1.0, zy + zh], abs=0.005)
    assert facts["goes_on"]


def test_setup_tool_refuses_a_small_box_also_where_only_a_strip_of_paper_shows_beside_it():
    """A small box peeping out on one side of the pad, the pad overhanging
    it on the other: what is paper-coloured outside its outline may be no
    more than that thin strip of pad — too thin to be the stretch. It is
    paper at a box that hardly shows all the same: nothing to save."""
    import station_setup
    roll, paper, card, machine = (120, 122, 118), (98, 133, 140), (60, 100, 130), (70, 50, 40)

    def picture(with_box):
        img = np.full((480, 640, 3), roll, np.uint8)
        img[352:] = machine
        if with_box:
            img[0:247, 230:411] = card
        img[20:359, 270:431] = paper
        return img

    res, updates, facts = station_setup.measure(picture(False), picture(True),
                                                picture(True), AppConfig())
    assert res["found"] and res["area_frac"] < station_setup.SMALL_BOX
    assert facts["why"] == "no paper" and facts["out"] is not None, facts
    assert updates is None and facts["refused"] == "hardly shows"


def test_setup_tool_from_start_to_finish(tmp_path, monkeypatch, capsys):
    """The tool itself, with the three pictures instead of a camera: what it
    says and what it saves — also that it does not promise pads counted at
    the machine, or boxes found under the pad, where the config has them
    switched off."""
    import station_setup
    pictures = setup_pictures((193, 318, 270, -24))

    class Camera:
        def __init__(self, cfg, source):
            self.taken = 0

        def median(self, n, at_s=None):
            self.taken += 1
            return pictures[self.taken - 1]

        def stop(self):
            pass

    monkeypatch.setattr(station_setup, "Grabber", Camera)
    monkeypatch.chdir(tmp_path)
    shipped = (ROOT / "config" / "config.yaml").read_text()
    for name, text in (("on.yaml", shipped),
                       ("off.yaml", set_values(shipped, {"station.count_pads": False})[0])):
        path = tmp_path / name
        path.write_text(set_values(text, {"output.data_dir": str(tmp_path / "data")})[0])
        monkeypatch.setattr(sys, "argv", ["station_setup.py", "-c", str(path), "--yes",
                                          "--outlet-at", "5"])
        assert station_setup.main() == 0
        out = capsys.readouterr().out
        saved = load_config(path).station
        assert saved.outlet_zone and saved.outlet_toward and saved.max_box_frac == 0.98
        assert "paper found between the machine and the box" in out
        assert "does not show the pad going on" not in out
        if name == "on.yaml":
            assert "pads will be counted at the machine" in out
            assert "found each time the pad is" in out
        else:
            assert "pads are not counted: station.count_pads is off" in out
            assert "is not counted" in out and "found each time the pad is" not in out
    assert (tmp_path / "data" / "setup_result.jpg").exists()
    assert list(tmp_path.glob("on.backup-*.yaml")), "the config before is kept"


@pytest.mark.parametrize("zone,toward,side", [
    ([0.43, 0.54, 0.24, 0.20], (0.5, 0.25), "bottom"),     # the box above the machine
    ([0.43, 0.26, 0.24, 0.20], (0.5, 0.75), "top"),
    ([0.54, 0.40, 0.20, 0.24], (0.25, 0.5), "right"),
    ([0.26, 0.40, 0.20, 0.24], (0.75, 0.5), "left"),
], ids=["box-above", "box-below", "box-left", "box-right"])
def test_stretch_windows_whichever_way_the_camera_is_turned(zone, toward, side):
    """The machine may be at any edge of the picture. The end of the stretch
    right at the machine (where no box stands), the pad's lane and its whole
    path, and the station's zone all follow."""
    import station_setup
    from boxcounter.station import outlet_end, outlet_lane, outlet_windows
    ww, wh = 320, 240
    (x, y, w, h), watch, mouth = outlet_windows(zone, ww, wh, toward)
    ex, ey, ew, eh = outlet_end(zone, ww, wh, toward)
    lx, ly, lw, lh = outlet_lane(zone, ww, wh, toward)
    bx, by, bw, bh = outlet_lane(zone, ww, wh, toward, share=1.2)
    for r in ((ex, ey, ew, eh), watch, mouth):
        assert x <= r[0] and r[0] + r[2] <= x + w and y <= r[1] and r[1] + r[3] <= y + h
    assert min(ew, eh, lw, lh, bw, bh) > 0
    # the end window lies in the third of the stretch nearest the machine
    far = {"bottom": ey - y, "top": y + h - (ey + eh),
           "right": ex - x, "left": x + w - (ex + ew)}[side]
    assert far >= 0.55 * (h if side in ("bottom", "top") else w)
    # lane and path run from the stretch to the far picture edge, the path wider
    if side in ("bottom", "top"):
        assert bw > lw and bx <= lx and (ly, ly + lh) == ((0, y) if side == "bottom"
                                                         else (y + h, wh))
    else:
        assert bh > lh and by <= ly and (lx, lx + lw) == ((0, x) if side == "right"
                                                         else (x + w, ww))
    # the station's zone: everything on the box's side of the machine
    box_zone = [toward[0] - 0.2, toward[1] - 0.2, 0.4, 0.4]
    zx, zy, zw, zh = station_setup.station_zone(zone, box_zone, [0.0, 0.0, 1.0, 1.0])
    want = {"bottom": (0.0, 0.0, 1.0, zone[1] + zone[3]),
            "top": (0.0, zone[1], 1.0, 1.0 - zone[1]),
            "right": (0.0, 0.0, zone[0] + zone[2], 1.0),
            "left": (zone[0], 0.0, 1.0 - zone[0], 1.0)}[side]
    assert (zx, zy, zw, zh) == pytest.approx(want, abs=0.002)
    load_ok = StationConfig(zone=[zx, zy, zw, zh], outlet_zone=zone)
    StationMonitor(load_ok, [0.0, 0.0, 1.0, 1.0], (480, 640))      # builds its masks


# -- one picture of every packed box ------------------------------------------------

def frame_numbers(path, pictures):
    """Which frame of the video each picture is (the counter hands over a
    camera frame exactly as it came)."""
    cap = cv2.VideoCapture(str(path))
    out, i = [None] * len(pictures), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for j, pic in enumerate(pictures):
            if out[j] is None and pic is not None and np.array_equal(frame, pic):
                out[j] = i
        i += 1
    cap.release()
    return out


def pictures_show(video, truth, events):
    """What the picture of every counted box shows, from what the video
    generator knows about each frame. Always: the right box, standing at the
    spot, with all its pads in."""
    shown = []
    for k, (ev, i) in enumerate(zip(events, frame_numbers(video, [e.photo for e in events]))):
        assert i is not None, f"box {k + 1} has no picture ({ev.photo_note!r})"
        f = truth["frame_info"][i]
        assert f["box"] == k, f"the picture of box {k + 1} shows box {f['box'] + 1}"
        assert f["pads_in"] == truth["pads"][k], (
            f"box {k + 1}: {f['pads_in']} of {truth['pads'][k]} pads in its picture "
            f"({ev.photo_note})")
        assert f.get("off", 0) <= 12, (
            f"box {k + 1}: its picture shows it {f['off']} px from its place "
            f"({ev.photo_note})")
        shown.append(f)
    return shown


@pytest.mark.parametrize("kw", [
    dict(seed=1, pads_per_box=(3, 2, 4)),
    dict(seed=16, pads_per_box=(2, 4), hold_s=1.5),       # the hand rests in the box
    dict(seed=4, pads_per_box=(2, 3), box_size=(380, 290)),
    dict(seed=2, pads_per_box=(3, 2), fps=30),            # the camera's full frame rate
], ids=["plain", "hand-rests", "big-box", "30-fps"])
def test_picture_is_the_last_look_at_the_open_box(tmp_path, kw):
    """The machine pushes the next pad over the box a moment after the last
    one went in, and that pad hides most of the box. The picture is taken
    before it gets there: the box open, all its pads in."""
    video, truth, cfg = real_station(tmp_path, **kw)
    events = run_station(video, cfg, photos=True)
    check(events, truth)
    for k, f in enumerate(pictures_show(video, truth, events)):
        assert f["parked"] and not f["pad_over_box"], (
            f"box {k + 1}: {events[k].photo_note}")


def test_picture_without_hands_where_the_machine_leaves_time_for_it(tmp_path):
    """A machine that takes a while to push out the next pad: the box stands
    open and at rest after its last pad. That is the picture."""
    video, truth, cfg = real_station(tmp_path, seed=11, pads_per_box=(3, 2),
                                     emerge_delay_s=1.5, emerge_s=1.0)
    events = run_station(video, cfg, photos=True)
    check(events, truth)
    for k, f in enumerate(pictures_show(video, truth, events)):
        assert f["parked"] and not f["pad_over_box"] and not f["hand"], (
            f"box {k + 1}: {events[k].photo_note}")
        assert "at rest" in events[k].photo_note


@pytest.mark.parametrize("fps", [15, 30])
def test_picture_of_a_small_box_is_the_look_at_it_open_as_it_was_found(tmp_path, fps):
    """A box under the pad is made sure of a moment after it first shows, and
    by then the machine may be pushing the next pad over it. The last look
    at it open from that moment is kept for its picture — not one of its
    last moments under the pad, when a box that slides out slowly is on its
    way already."""
    video, truth, cfg = real_station(tmp_path, setup_box={}, seed=46, pads_per_box=(2, 1),
                                     slide_s=3.0, fps=fps, **small(150, 96))
    events = run_station(video, cfg, photos=True)
    assert [e.pieces for e in events] == truth["pads"]
    for k, f in enumerate(pictures_show(video, truth, events)):
        assert f["parked"] and not f["pad_over_box"], f"box {k + 1}: {events[k].photo_note}"
        assert "hand may still be leaving" in events[k].photo_note


def test_picture_calm_setting_waits_for_the_hands_to_be_gone(tmp_path):
    """photos: calm — never a hand in the picture where the box stood at
    rest for a moment, even if the next pad lies over it by then."""
    video, truth, cfg = real_station(tmp_path, seed=1, pads_per_box=(3, 2, 4))
    events = run_station(video, cfg, photos="calm")
    check(events, truth)
    for k, f in enumerate(pictures_show(video, truth, events)):
        assert f["parked"] and not f["hand"], f"box {k + 1}: {events[k].photo_note}"


@pytest.mark.parametrize("kw", [
    # pushed on the instant the last pad is in: never a calm moment
    dict(seed=19, pads_per_box=(3, 2, 3), stay_hand=True, gap_s=0.0, settle_s=0.0, end_s=0.0),
    # the next pad follows at once: the box is never seen open and at rest
    dict(seed=22, pads_per_box=(3, 2), grab_high=True, emerge_delay_s=0.05, emerge_s=0.3),
    # paper pushed about in the box after the last pad, the pad brushed aside
    dict(seed=23, pads_per_box=(2, 2, 2), brush=True, rearrange=True),
    # a box under the pad shows only while the pad is away
    dict(seed=3, pads_per_box=(1, 2, 1), setup_box={}, **small(150, 96)),
], ids=["never-pauses", "next-pad-at-once", "brush-and-rearrange", "under-the-pad"])
def test_every_box_gets_a_picture_with_all_its_pads(tmp_path, kw):
    video, truth, cfg = real_station(tmp_path, **kw)
    events = run_station(video, cfg, photos=True)
    check(events, truth)
    shown = pictures_show(video, truth, events)
    if "box_top" in kw:
        assert all(not f["pad_over_box"] for f in shown), "the pad hides a box that small"


def test_counted_boxes_and_their_pictures_are_let_go_of(tmp_path):
    """For the pictures the camera frames themselves are kept while a box
    stands there. Once it is counted nothing may hold on to it and its
    frames (the pads that were taken, say): a Pi has no memory to spare."""
    import gc
    import weakref
    video, truth, cfg = real_station(tmp_path, seed=1, pads_per_box=(3, 2, 4))
    cap = cv2.VideoCapture(str(video))
    mon, events, boxes, i = None, [], {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if mon is None:
            mon = StationMonitor(cfg, [0.0, 0.0, 1.0, 1.0], frame.shape[:2], photos=True)
        events += mon.update(frame, i / FPS)
        for box in mon.sessions:
            boxes.setdefault(box.sid, weakref.ref(box))
        box = None
    cap.release()
    check(events, truth)
    gc.collect()
    assert len(boxes) == truth["boxes"]
    held = [sid for sid, ref in sorted(boxes.items())[:-1] if ref() is not None]
    assert not held, f"boxes {held} were counted long ago and are still held on to"
    assert sum(e.photo_undo is not None for e in mon.pad_events) <= 1


def test_pictures_do_not_change_the_count(tmp_path):
    video, truth, cfg = real_station(tmp_path, seed=6, pads_per_box=(3, 2, 2), box_gap_s=0.5)
    plain = run_station(video, cfg)
    with_pictures = run_station(video, cfg, photos=True)
    assert all(e.photo is None for e in plain)
    assert ([(e.pieces, round(e.pack_seconds, 3)) for e in plain]
            == [(e.pieces, round(e.pack_seconds, 3)) for e in with_pictures])


def test_picture_where_pads_are_counted_per_reach(tmp_path):
    """Without the paper between machine and box in view (pads counted per
    reach) the picture is the box at rest after its last pad."""
    video = tmp_path / "v.mp4"
    truth = generate_station_video(str(video), pads_per_box=(3, 2), fps=FPS)
    events = run_station(video, photos=True)
    check(events, truth)
    for k, f in enumerate(pictures_show(video, truth, events)):
        assert f["parked"] and not f["hand"], f"box {k + 1}: {events[k].photo_note}"


def shade(value):
    return np.full((4, 4, 3), value, np.uint8)


def test_picture_choice_open_box_first_and_nothing_once_the_box_moved(tmp_path):
    from boxcounter.station import _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640), photos=True)
    s = _Session(sid=1, start_t=0.0, last_present_t=10.0)
    s.photo_after = 5.0
    s.shot_open, s.shot_leave, s.shot_rest = ((6.0, shade(1)), (7.0, shade(2), False),
                                              (8.0, shade(3)))
    frame, note, when = mon._photo_pick(s)
    assert frame[0, 0, 0] == 1 and when == 6.0, "open and at rest wins, though the others are later"
    s.shot_open = None
    assert mon._photo_pick(s)[0][0, 0, 0] == 2, "then the last look with a hand leaving"
    s.move_since = 7.3      # ... but the box itself moved right after: that hand came for the box
    assert mon._photo_pick(s)[0][0, 0, 0] == 3
    s.move_since, s.strong_since = None, 7.2    # ... or a lot began to move over the box
    assert mon._photo_pick(s)[0][0, 0, 0] == 3
    s.strong_pad = True     # (the next pad sliding in over it: nobody came for the box)
    assert mon._photo_pick(s)[0][0, 0, 0] == 2
    s.strong_since, s.strong_pad = None, False
    # A picture from after the box was last in its place is not a picture of it.
    s.move_since, s.shot_leave, s.shot_rest = None, None, (10.5, shade(3))
    # Put aside when hands went to work in the box, and the box was gone a
    # moment later: they had come for the box. Better than its busy last
    # moments.
    s.shot_old = (6.5, shade(4), "from before the last reach into the box", "shot_open", 9.4)
    s.shot_ring.append((9.0, 500, 1.0, shade(5), False))
    frame, note, when = mon._photo_pick(s)
    assert frame[0, 0, 0] == 4 and "at rest" in note
    s.photo_after = 6.4     # ... unless its last pad was not in yet
    assert mon._photo_pick(s)[0][0, 0, 0] == 5
    # ... or those hands were at work in the box for long before it left:
    # they may have put its last pad in.
    s.photo_after = 5.0
    s.shot_old = s.shot_old[:4] + (7.0,)
    assert mon._photo_pick(s)[0][0, 0, 0] == 5


def test_which_picture_is_put_aside_and_which_one_shows_the_box_as_it_left(tmp_path):
    from boxcounter.station import _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640), photos=True)
    s = _Session(sid=1, start_t=0.0, last_present_t=10.0)
    mon.sessions.append(s)
    reach = "from before the last reach into the box"
    # The open box at rest, and after that a hand on its way out: the open
    # box is the picture ...
    s.photo_after = 5.0
    s.shot_open, s.shot_leave = (6.0, shade(1)), (6.8, shade(2), False)
    assert mon._photo_pick(s)[0][0, 0, 0] == 1
    # ... also when a lot moves in the box only AFTER that hand was seen: it
    # was coming in, not leaving (the picture of the hand says which).
    s.open_stale = True
    assert mon._photo_pick(s)[0][0, 0, 0] == 1
    # ... unless a lot moved in the box in between (a pad put in quickly):
    # then the later look shows the box as it left.
    s.shot_leave = (6.8, shade(2), True)
    assert mon._photo_pick(s)[0][0, 0, 0] == 2
    # Hands at work in the box for a while: the best of the pictures so far
    # is put aside, not the newest.
    s.shot_rest = (7.2, shade(3))
    mon._photo_outdate(s, 7.5, reach)
    assert (s.shot_open, s.shot_leave, s.shot_rest) == (None, None, None)
    assert s.shot_old[0] == 6.8 and s.shot_old[3] == "shot_leave" and s.shot_old[4] == 7.5
    assert s.reach_t == 7.5
    s.open_stale = False
    s.shot_open, s.shot_rest = (8.0, shade(4)), (8.4, shade(5))
    mon._photo_outdate(s, 8.6, reach)
    assert s.shot_old[0] == 8.0 and s.shot_old[3] == "shot_open"
    # The next pad: of the pictures from before it, the newest (a last resort).
    s.shot_open, s.shot_rest = (8.8, shade(6)), (8.9, shade(7))
    mon._photo_pad(9.0)
    assert s.shot_old[0] == 8.9 and s.photo_after == 9.0
    # A pad pulled out after the box had left is not its pad.
    s.shot_open, s.last_present_t = (9.5, shade(8)), 9.6
    mon._photo_pad(10.5)
    assert s.shot_open is not None and s.photo_after == 9.0


def test_a_box_shoved_a_little_is_photographed_where_it_stands(tmp_path):
    """A box bumped while a pad is stuffed in covers a little less of the
    spot it was found on, for the rest of its stay. Once it has stood still
    again for a moment that is its place: the pictures go on."""
    from boxcounter.station import _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640), photos=True)
    s = _Session(sid=1, start_t=0.0, last_present_t=0.0)
    s.bbox, s.fp_area = (60, 40, 150, 110), 150 * 110
    mon._o_present = mon._o_paper_now = True         # a pad lies from the machine
    still = np.zeros((mon.wh, mon.ww), bool)
    for i in range(20 * FPS):
        tr = i / FPS
        s.cov = 1.0 if tr < 5.0 else 0.93            # bumped at 5 s
        mon._frame = shade(i % 250)
        # (packing goes on: something moves over the box most of the time)
        mon._photo_step(s, tr, ~still if 5.0 <= tr < 18.0 and i % 8 else still)
        if 5.2 < tr < 5.8:
            assert s.move_since is not None, "on the move: no picture"
        if 6.5 < tr < 18.0:
            assert s.move_since is None, "it stands again, whatever goes on over it"
    assert s.shot_rest[0] > 19.0
    # ... but one that goes on uncovering its spot is leaving
    for i in range(3 * FPS):
        tr = 20.0 + i / FPS
        s.cov = max(0.76, 0.93 - 0.05 * (tr - 20.0))
        mon._photo_step(s, tr, still)
    assert s.move_since is not None


def test_hands_at_work_in_a_box_smaller_than_a_hand(tmp_path):
    """A box under the pad is smaller than what counts as "a lot moving" at
    a big box. Half its outline moving for a moment is hands at work in it:
    the picture from before — the box open while its pad was still being
    bunched up beside it — is put aside."""
    from boxcounter.station import _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640), photos=True)
    s = _Session(sid=1, start_t=0.0, last_present_t=0.0, hidden=True)
    s.bbox, s.fp_area, s.cov, s.photo_after = (140, 60, 40, 36), 40 * 36, 1.0, 0.0
    still = np.zeros((mon.wh, mon.ww), bool)
    mon._o_present = mon._o_paper_now = False        # the pad is pulled out:
    mon._o_whole_bare = True                         # the stretch is bare
    for i in range(4 * FPS):
        tr = 1.0 + i / FPS
        if tr >= 3.0:                                # the next pad lies over the box
            mon._o_present = mon._o_paper_now = True
            mon._o_whole_bare = False
        mon._frame = shade(i)
        mon._photo_step(s, tr, ~still if 1.6 <= tr < 3.0 else still)
        if 1.5 < tr < 1.6:
            assert s.shot_open is not None, "open and untouched before the pad goes in"
    s.last_present_t = 5.0
    frame, note, when = mon._photo_pick(s)
    assert 3.0 <= when < 3.8 and "lying over it" in note, "the first look under the next pad"


def test_a_pad_pulled_over_the_spot_of_a_box_that_had_left_is_not_its_pad(tmp_path):
    """A small box lifted off under the pad is missed until the next pad is
    pulled and its spot shows rollers. That pad is not counted for it — and
    does not cost it the pictures of its last pad either."""
    from boxcounter.station import _PadOut, _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640), photos=True)
    s = _Session(sid=1, start_t=0.0, last_present_t=29.9, hidden=True, born_t=10.0,
                 seen_t=22.0)
    s.bbox, s.fp, s.fp_area = (140, 60, 40, 36), np.ones((36, 40), bool), 40 * 36
    mon.sessions.append(s)
    s.photo_after = 20.0
    s.shot_open, s.shot_rest = (21.5, shade(1)), (29.8, shade(2))
    ev = _PadOut(start=30.0, end=30.2)               # the next pad is pulled ...
    mon.pad_events.append(ev)
    ev.photo_undo = mon._photo_pad(30.0)
    mon._o_undo = ev
    assert s.shot_open is None
    s.last_present_t = 23.0                          # ... and the spot is found empty
    event = mon._finish(s)
    assert event is not None and event.pieces == 0
    assert event.photo is not None and event.photo[0, 0, 0] == 1, event.photo_note


def test_a_pad_taken_back_gives_the_pictures_back(tmp_path):
    """The stretch only looked bare (an arm in front of it): the pad is
    un-counted — and the pictures it made out of date are good again, while
    those taken meanwhile "with nothing lying over the box" are not."""
    from boxcounter.station import _PadOut, _Session
    mon = StationMonitor(station_config(tmp_path, pictures=True, seed=3),
                         [0.0, 0.0, 1.0, 1.0], (480, 640), photos=True)
    s = _Session(sid=1, start_t=0.0, last_present_t=10.0)
    mon.sessions.append(s)
    s.shot_open, s.photo_after = (6.0, shade(1)), 5.0
    ev = _PadOut(start=8.0, end=8.2)
    ev.photo_undo = mon._photo_pad(8.0)
    assert s.shot_open is None and s.photo_after == 8.0
    s.shot_leave = (8.5, shade(9), False)
    mon._photo_unpad(ev)
    assert s.shot_open[0] == 6.0 and s.shot_leave is None and s.photo_after == 5.0
    # ... unless hands were at work in the box meanwhile: then the pictures
    # from before are from before that, as they would be without the pad.
    ev = _PadOut(start=8.0, end=8.2)
    ev.photo_undo = mon._photo_pad(8.0)
    mon._photo_outdate(s, 8.7, "from before the last reach into the box")
    mon._photo_unpad(ev)
    assert s.shot_open is None and s.shot_old[0] == 6.0 and s.shot_old[4] == 8.7


def test_photos_setting_must_be_one_of_the_known_ones():
    with pytest.raises(ValueError):
        StationMonitor(StationConfig(), [0.0, 0.0, 1.0, 1.0], (480, 640), photos="nice")


def test_pads_not_counted_when_disabled(tmp_path):
    video = tmp_path / "v.mp4"
    generate_station_video(str(video), pads_per_box=(2,), fps=FPS, rest_hand=False)
    cfg = StationConfig()
    cfg.count_pads = False
    events = run_station(video, cfg)
    assert len(events) == 1
    assert events[0].pieces is None and events[0].pack_seconds > 3


# -- configuration --------------------------------------------------------------

def write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_station_is_the_default_mode(tmp_path):
    assert load_config(write(tmp_path, "")).counting.mode == "station"
    assert load_config(ROOT / "config" / "config.yaml").counting.mode == "station"


@pytest.mark.parametrize("text", [
    "counting:\n  mode: table\n",
    "station:\n  zone: [0.5, 0.5, 0.8, 0.8]\n",
    "station:\n  min_box_frac: 0.5\n  max_box_frac: 0.4\n",
    "station:\n  box_color: blue\n",
    "station:\n  depart_cover: 0.6\n  present_cover: 0.5\n",
    "station:\n  quiet_seconds: 0\n",
    "camera:\n  flicker_hz: 55\n",
    "station:\n  pad_method: magic\n",
    "station:\n  pad_method: outlet\n",
    "station:\n  outlet_zone: [0.9, 0.9, 0.5, 0.5]\n",
    "station:\n  outlet_toward: [0.5]\n",
    "station:\n  outlet_toward: [0.5, 1.5]\n",
])
def test_bad_station_settings_are_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, text))


def test_missing_station_section_can_be_added_to_an_old_config(tmp_path):
    """The setup tool must be able to write to a config from before station
    mode existed (no station: section, no counting.mode)."""
    old = ("camera:\n  source: picamera\n\ncounting:\n  axis: y   # belt\n\n"
           "web:\n  port: 8080\n")
    updates = {"counting.mode": "station", "station.zone": [0.2, 0.1, 0.6, 0.7],
               "station.min_box_frac": 0.05, "station.box_color": "any"}
    text, _ = set_values(old, updates)
    text, added = add_missing(text, updates)
    assert len(added) == 4
    cfg = load_config(write(tmp_path, text))
    assert cfg.counting.mode == "station"
    assert cfg.station.zone == [0.2, 0.1, 0.6, 0.7]
    assert cfg.station.box_color == "any"
    assert cfg.web.port == 8080


def test_setup_tool_measures_the_box_and_writes_a_valid_config(tmp_path):
    import station_setup
    video = tmp_path / "v.mp4"
    generate_station_video(str(video), pads_per_box=(1,), fps=FPS, rest_hand=False)
    cfg_path = tmp_path / "config.yaml"
    shutil.copy2(ROOT / "config" / "config.yaml", cfg_path)
    cfg = load_config(cfg_path)

    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    empty = frames[int(1.0 * FPS)]
    # the box parks at 2.5 s (lead-in) + 1.0 s (slide); hands come 0.8 s later
    box = frames[int(3.7 * FPS)]
    res = station_setup.analyse(empty, box, cfg)
    assert res["found"]
    assert 0.08 < res["area_frac"] < 0.3
    assert res["brown_frac"] > 0.8
    assert res["edges"] == []
    updates = station_setup.propose(res, cfg)
    zx, zy, zw, zh = updates["station.zone"]
    assert zx < 0.5 < zx + zw and zy < 0.4 < zy + zh     # box centre inside
    assert updates["station.min_box_frac"] < res["area_frac"] < updates["station.max_box_frac"]

    text, _ = set_values(cfg_path.read_text(), updates)
    cfg_path.write_text(text)
    assert load_config(cfg_path).station.zone == updates["station.zone"]


def test_setup_tool_finds_the_paper_between_machine_and_box(tmp_path):
    """The stretch where a pad can be told from no pad: paper lying on the
    rollers between the machine and the box, wherever the machine is in the
    picture (here at the bottom, the box at the top, as on the real station)."""
    import station_setup
    from boxcounter.station import outlet_windows
    generate_real_station_video(None, setup_dir=str(tmp_path), seed=3)
    app = AppConfig()
    empty = cv2.imread(str(tmp_path / "setup_empty.png"))
    box = cv2.imread(str(tmp_path / "setup_box.png"))
    after = cv2.imread(str(tmp_path / "setup_outlet.png"))
    res = station_setup.analyse(empty, box, app)
    assert res["found"] and "top" in res["edges"]       # the box runs out of the picture
    ww, wh = res["size"]
    bx, by, bw, bh = res["bbox"]
    assert bw > 0.4 * ww, "the pad lying across the box must not cut it in two"

    out = station_setup.find_outlet(box, after, app, res)
    assert out is not None
    zx, zy, zw, zh = out["zone"]
    assert zy * wh >= by + bh - 2                       # past the box's near edge ...
    assert (zy + zh) <= 0.76                            # ... up to the machine
    assert zx < 352 / 640.0 < zx + zw                   # around the outlet's centre line
    assert min(out["px"]) >= 8

    # The pad's lane runs on through the box: that part of the box is left
    # to the paper. With the stretch found, the settings are those of the
    # station, not of this box: boxes are looked for on the whole box side
    # of the machine, and may be of any size.
    updates = station_setup.propose(res, app)
    hidden = station_setup.add_outlet(updates, out, res, empty, app.processing.roi)
    assert 0.02 < hidden < station_setup.MAX_HIDDEN
    assert updates["station.outlet_zone"] == out["zone"]
    sx, sy, sw, sh = updates["station.zone"]
    assert (sx, sy, sw) == (0.0, 0.0, 1.0), "the whole width, up to the far picture edge"
    assert abs(sy + sh - (zy + zh)) < 0.01, "... and down to the machine's end of the stretch"
    assert updates["station.max_box_frac"] == 0.98
    assert station_setup.MIN_BOX <= updates["station.min_box_frac"] < 0.6 * res["area_frac"]
    chk = station_setup.check_outlet(box, after, out["zone"], updates["station.zone"], res)
    assert chk["paper"] and chk["tells_apart"]

    # The windows: both on the stretch, the comparison window at the machine's
    # end of it (the box is above, so the machine is below).
    from boxcounter.station import pad_target
    target = pad_target(updates["station.zone"], out["zone"],
                        updates["station.outlet_toward"])
    assert abs(target[0] - (zx + zw / 2)) < 0.01 and target[1] < zy, "straight on, towards the box"
    zone, watch, strip = outlet_windows(out["zone"], ww, wh, target)
    for r in (watch, strip):
        assert zone[0] <= r[0] and r[0] + r[2] <= zone[0] + zone[2]
        assert zone[1] <= r[1] and r[1] + r[3] <= zone[1] + zone[3]
    assert watch[1] + watch[3] / 2 > strip[1] + strip[3] / 2

    # Without the picture of the next pad the stretch is still found.
    assert station_setup.find_outlet(box, None, app, res) is not None
    # No pad lying there: nothing to watch.
    assert station_setup.find_outlet(empty * 0 + 120, None, app, res) is None

    # A zone over the box itself would hide it: not saved.
    updates = station_setup.propose(res, app)
    over_box = {"zone": [bx / ww, by / wh, bw / ww, bh / wh], "frac": 0.1}
    assert station_setup.add_outlet(updates, over_box, res) > station_setup.MAX_HIDDEN
    assert "station.outlet_zone" not in updates


def test_setup_tool_takes_a_box_cut_in_two_by_the_pad_as_one_box():
    """Paper on cardboard looks like paper on rollers: where the pad lies
    across the whole box, only the two sides of the box differ from the
    empty spot. They are one box."""
    import station_setup
    empty = np.full((480, 640, 3), (120, 122, 118), np.uint8)
    cv2.rectangle(empty, (270, 0), (430, 420), (98, 133, 140), -1)       # the pad
    box = empty.copy()
    cv2.rectangle(box, (150, 0), (270, 260), (60, 100, 130), -1)         # left of the pad
    cv2.rectangle(box, (430, 0), (540, 260), (60, 100, 130), -1)         # right of it
    res = station_setup.analyse(empty, box, AppConfig())
    assert res["found"]
    x, y, w, h = res["bbox"]
    assert x <= 80 and x + w >= 265, f"both halves expected, got x {x}..{x + w} of 320"


# -- showing what the counter saw ---------------------------------------------------

def test_dashboard_snapshot_and_file_downloads(tmp_path):
    from boxcounter.config import WebConfig
    from boxcounter.webui import SharedState, WebUI
    (tmp_path / "recordings").mkdir()
    (tmp_path / "recordings" / "clip_1.mp4").write_bytes(b"x" * 1000)
    (tmp_path / "boxcounter.log").write_text("Box counted\n")
    (tmp_path / "counts.db").write_bytes(b"db")
    state = SharedState()
    state.update(np.full((480, 640, 3), 90, np.uint8),
                 np.zeros((240, 320, 3), np.uint8), {})
    client = WebUI(WebConfig(), state, data_dir=str(tmp_path))._build_app().test_client()

    snap = client.get("/snapshot.jpg")
    assert snap.status_code == 200 and snap.mimetype == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(snap.data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (480, 1280)          # camera picture | what it sees

    listing = client.get("/files").get_data(as_text=True)
    assert "recordings/clip_1.mp4" in listing and "boxcounter.log" in listing
    assert "counts.db" not in listing            # only pictures, clips, text
    assert client.get("/files/recordings/clip_1.mp4").data == b"x" * 1000
    assert client.get("/files/counts.db").status_code == 404
    assert client.get("/files/../config/config.yaml").status_code == 404


def test_report_tool_shows_settings_and_decisions(tmp_path, capsys, monkeypatch):
    import station_report
    cfg_path = tmp_path / "config.yaml"
    text = (ROOT / "config" / "config.yaml").read_text()
    text, _ = set_values(text, {"output.data_dir": str(tmp_path / "data")})
    cfg_path.write_text(text)
    data = tmp_path / "data"
    data.mkdir()
    (data / "boxcounter.log").write_text(
        "2026-01-01 10:00:00 INFO boxcounter.station: Box at the station (20% of the view)\n"
        "2026-01-01 10:00:01 DEBUG x: noise\n"
        "2026-01-01 10:00:05 INFO boxcounter.station: Outlet: a pad was taken (the next one hangs there)\n"
        "2026-01-01 10:00:09 INFO boxcounter.station: Something at the spot is not taken as a box: too small\n")
    cv2.imwrite(str(data / "setup_box.jpg"), np.full((480, 640, 3), 120, np.uint8))
    monkeypatch.setattr(sys, "argv", ["station_report.py", "--config", str(cfg_path)])
    assert station_report.main() == 0
    out = capsys.readouterr().out
    assert "zone" in out and "a pad was taken" in out and "not taken as a box" in out
    assert "noise" not in out
    assert (data / "report" / "report.txt").exists()
    assert (data / "report" / "setup.jpg").exists()


def test_sheet_tool_draws_the_paper_at_the_machine_only_where_pads_are_counted_there(
        tmp_path, monkeypatch, capsys):
    """tools/station_sheet.py on a short clip: the sheets of what the counter
    saw, and the timeline of the paper at the machine — where pads are
    counted there. With pads not counted there is no timeline, and none is
    left lying from the clip before."""
    import logging
    import station_setup
    import station_sheet
    video = tmp_path / "clip.mp4"
    generate_real_station_video(str(video), setup_dir=str(tmp_path), seed=5, pads_per_box=(1,),
                                fps=FPS)
    empty, box, after = (cv2.imread(str(tmp_path / f"setup_{name}.png"))
                         for name in ("empty", "box", "outlet"))
    _, updates, facts = station_setup.measure(empty, box, after, AppConfig())
    assert facts["stretch"]
    shipped = (ROOT / "config" / "config.yaml").read_text()
    updates = dict(updates, **{"output.data_dir": str(tmp_path / "data"),
                               "processing.roi": [0.0, 0.0, 1.0, 1.0]})
    out = tmp_path / "data" / "sheets"
    st_log = logging.getLogger("boxcounter.station")
    before = (st_log.handlers[:], st_log.propagate, st_log.level)
    try:
        for count_pads in (True, False):
            cfg_path = tmp_path / f"pads_{count_pads}.yaml"
            cfg_path.write_text(set_values(
                shipped, dict(updates, **{"station.count_pads": count_pads}))[0])
            monkeypatch.setattr(sys, "argv", ["station_sheet.py", str(video), "-c",
                                              str(cfg_path)])
            assert station_sheet.main() == 0
            text = capsys.readouterr().out
            assert "Boxes counted in this clip: 1" in text
            assert list(out.glob("sheet_*.jpg")) and (out / "decisions.txt").exists()
            assert (out / "outlet_timeline.jpg").exists() == count_pads
            assert ("The paper at the machine" in text) == count_pads
    finally:
        st_log.handlers[:], st_log.propagate = before[0], before[1]
        st_log.setLevel(before[2])


# -- camera -----------------------------------------------------------------------

@pytest.mark.parametrize("exp,gain", [(12000, 2.0), (20000, 1.5), (30000, 4.0),
                                      (40000, 3.0), (9000, 1.0)])
def test_flicker_safe_exposure_is_whole_flicker_periods(exp, gain):
    new_exp, new_gain = flicker_safe_exposure(exp, gain, 60, 1e6 / 30)
    period = 1e6 / 120
    assert abs(new_exp / period - round(new_exp / period)) < 0.01
    assert new_exp <= 1e6 / 30 + 1                         # fits in a frame
    assert new_gain >= 1.0
    # brightness (exposure x gain) kept unless the gain would drop below 1
    if gain * exp / new_exp >= 1.0:
        assert abs(new_exp * new_gain - exp * gain) / (exp * gain) < 0.01


def test_very_short_exposure_is_left_alone():
    assert flicker_safe_exposure(4000, 1.0, 60, 1e6 / 30) == (4000, 1.0)
