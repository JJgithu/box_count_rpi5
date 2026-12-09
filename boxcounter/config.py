"""Configuration loading and validation.

All tunable parameters live in a single YAML file (see config/config.yaml).
Geometry values (ROI, line position, distances) are expressed as fractions
of the frame so the same config works at any capture resolution.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

log = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    source: str = "picamera"          # picamera | video | usb
    video_path: str = ""              # used when source == "video"
    loop_video: bool = False
    realtime_video: bool = False      # pace video playback at native fps
    usb_index: int = 0                # used when source == "usb"
    width: int = 640
    height: int = 480
    fps: int = 30
    # Raw sensor mode. [1640, 1232] = IMX219 2x2 binned full field of view.
    # Without this, libcamera may pick a cropped mode for small output sizes.
    sensor_size: Optional[List[int]] = field(default_factory=lambda: [1640, 1232])
    hflip: bool = False
    vflip: bool = False
    warmup_seconds: float = 3.0
    # Lock auto-exposure/white-balance after warmup. Strongly recommended:
    # background subtraction assumes stable brightness.
    lock_exposure: bool = True
    # Manual exposure overrides (0 = keep auto, then lock if lock_exposure).
    exposure_time_us: int = 0
    analogue_gain: float = 0.0
    # Mains frequency of the lighting (60 in the Americas, 50 in most other
    # places; 0 = ignore). LED and fluorescent lights flicker at twice this
    # rate; an exposure that is not a whole number of flicker periods shows
    # moving bands that read as "motion" everywhere in the picture.
    flicker_hz: int = 0


@dataclass
class ProcessingConfig:
    # Region of interest (x, y, w, h) as fractions of the frame. Restrict to
    # the belt surface so edges/rollers don't generate false blobs.
    roi: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    method: str = "mog2"              # mog2 | static
    # Process in color (recommended): cardboard on a gray belt often has
    # strong chroma contrast but almost no luminance contrast, which a
    # grayscale pipeline would miss entirely.
    use_color: bool = True
    background_image: str = "data/background.png"   # for method: static
    mog2_history: int = 400
    mog2_var_threshold: float = 32.0
    detect_shadows: bool = True
    learning_rate: float = -1.0       # -1 = OpenCV auto
    # Freeze background learning while more than this fraction of the ROI is
    # foreground, i.e. only learn from (nearly) empty belt. Without this,
    # steady box traffic gets absorbed into the background model and later
    # boxes are missed. Raise toward 1.0 only to disable the guard.
    freeze_learning_fg_fraction: float = 0.02
    # Escape hatch for the freeze above: if this fraction of the ROI stays
    # foreground for relearn_after_freeze_frames consecutive frames, the scene
    # changed permanently (lights, exposure re-lock, re-taped belt) and the
    # model is rebuilt from the current scene. Kept near 1.0 so discrete box
    # traffic — which only ever covers part of the ROI and has gaps — never
    # trips it; only a near-total, sustained change does.
    relearn_fg_fraction: float = 0.9
    relearn_after_freeze_frames: int = 150   # ~5 s at 30 fps; 0 disables
    static_diff_threshold: int = 35   # for method: static
    blur_kernel: int = 5              # gaussian blur, odd, 0/1 = off
    open_kernel: int = 5              # morphological open: removes speckle
    close_kernel: int = 31            # morphological close: fuses open-box rims
    dilate_kernel: int = 0            # extra dilation, 0 = off
    # Accepted blob area, as a fraction of the ROI area.
    #
    # min_area_frac is the setting most likely to cause miscounts, in both
    # directions, and the right value depends entirely on how big your boxes
    # look to the camera — measure it (tools/wizard.py --geometry) rather
    # than guessing. Too high and real boxes are ignored; too low and belt
    # debris, shadows and the packer's arm are counted as boxes, which also
    # holds the background model frozen and makes everything worse.
    # 0.01 of the ROI is roughly a 53x53 px blob at 640x480.
    min_area_frac: float = 0.01
    # Generous, since accepting an over-large blob is far less harmful than
    # rejecting a real box; lower it if a lighting change or two touching
    # boxes register as one giant box.
    max_area_frac: float = 0.80
    merge_gap_px: int = 24            # merge blobs closer than this gap
    warmup_frames: int = 60           # ignore detections while model settles


@dataclass
class TrackingConfig:
    max_distance_frac: float = 0.15   # match gate, fraction of frame diagonal
    max_disappeared: int = 10         # frames a track may coast unseen
    min_hits: int = 3                 # detections required before counting


@dataclass
class CountingConfig:
    # station  = boxes stop at a packing spot, get filled, and leave (any
    #            direction). Counted when they leave. See StationConfig.
    # conveyor = boxes pass a counting line (axis/line/direction below).
    mode: str = "station"
    axis: str = "y"                   # travel axis in the image: x | y
    line_position: float = 0.55       # line coordinate as fraction of frame
    hysteresis_frac: float = 0.03     # dead band around the line
    direction: str = "positive"       # positive | negative | any
    min_travel_frac: float = 0.10     # required travel along axis before count


@dataclass
class PackingConfig:
    """Packing-station monitoring: pieces placed into each box + pack time.

    A box that stops inside the zone becomes the "active" box. Each time the
    packer's arm reaches into it (foreground appearing in a ring around the
    box) and real motion happens inside the box, one insertion is counted.
    The session ends when the box departs; its piece count and pack time are
    attached to the box's count event when it crosses the counting line.
    """
    enabled: bool = False
    # Zone [x, y, w, h] (fractions of frame) where boxes stop to be packed.
    # Keep it upstream of (not overlapping) the counting line.
    zone: List[float] = field(default_factory=lambda: [0.0, 0.05, 1.0, 0.55])
    # -- box dwell / departure --
    dwell_speed_px: float = 1.5       # slower than this = box has stopped
    dwell_frames: int = 5             # consecutive slow frames to activate
    # A box must have been seen ARRIVING (moved at least this many pixels
    # since first tracked) before it can start a session. Keeps stationary
    # ghost blobs (e.g. after a background rebuild) from capturing sessions.
    min_arrival_px: float = 30.0
    depart_frames: int = 5            # consecutive gone/out-of-zone frames to end
    # How long a box may go untracked before the session is abandoned. The
    # packer's hand can hide a small box completely for several seconds, and
    # a box that cannot be seen is not the same as a box that has left, so
    # this is deliberately generous (5 s). Departure is detected
    # geometrically and does not wait for this.
    track_grace_frames: int = 150
    max_session_s: float = 600.0      # abandon a session after this long
    # -- arm detection (ring around the box) --
    ring_px: int = 28                 # width of the band around the box bbox
    arm_enter_frac: float = 0.06      # ring foreground fraction = arm present
    arm_exit_frac: float = 0.03       # hysteresis: below this = arm gone
    enter_frames: int = 2             # debounce on entry
    exit_frames: int = 3              # debounce on exit
    min_visit_frames: int = 4         # shorter visits are ignored (flicker)
    # If the "hand present" state persists this long with no motion inside the
    # box, the occupant is static (e.g. the next box queued into the watch
    # band) — the visit is closed and the new scene adopted as baseline.
    # Generous on purpose: a packer resting a hand in the box for a second or
    # two is normal, and on a small box a hand can fill the whole interior so
    # little frame-to-frame motion is measurable. A queued box sits there for
    # minutes, so waiting 10 s to conclude "this is furniture" costs nothing.
    static_exit_frames: int = 300
    max_visit_frames: int = 300       # hard backstop for a stuck visit
    # -- insertion confirmation (inside the box) --
    interior_inset_frac: float = 0.12 # shrink bbox by this to get the interior
    motion_threshold: int = 18        # gray-level delta that counts as motion
    interior_motion_frac: float = 0.04  # interior motion needed during a visit
    appearance_check: bool = False    # also require the interior to LOOK
    appearance_delta: float = 4.0     # different after the visit (mean |diff|)
    # -- accounting --
    pieces_per_visit: int = 1         # pads placed per reach (fixed bundles)
    expected_pieces: int = 0          # warn when a box leaves with a different
                                      # count; 0 disables the check


@dataclass
class StationConfig:
    """Packing station (counting.mode: station).

    A box stops in front of the paper machine, the packer fills it, and it
    leaves — sliding either way along the rollers, or lifted off. A box is
    something that differs from the empty spot, stays perfectly still (hands
    never do), is big enough and cardboard-coloured, and sits in the zone.
    It is counted when it leaves. Pads are counted at the machine, as each
    one is pulled out (where the camera does not see that: per reach into
    the box). One setup serves boxes of every size: a big one is found
    beside the pad that lies into it, a small one under it (boxes_under_pad).
    """
    # The name or number of this packing station ("3", "Line 3"). It is put
    # in front of the file name of every picture of a packed box, so pictures
    # from several stations can be told apart. "" = no name.
    name: str = ""
    # Where boxes are looked for, [x, y, w, h] fractions of the frame; a box
    # is only accepted with its centre inside. tools/station_setup.py
    # measures it: with the stretch of paper found (outlet_zone) it is
    # everything on the box side of the machine, so that boxes of every size
    # fit; otherwise the spot of the setup's box plus a margin.
    zone: List[float] = field(default_factory=lambda: [0.15, 0.10, 0.70, 0.80])
    work_width: int = 320             # analysis resolution (pixels wide)
    learn_frames: int = 20            # frames averaged into the empty-spot image
    # -- what is a box -----------------------------------------------------
    min_box_frac: float = 0.06        # smallest box, fraction of the ROI area
    max_box_frac: float = 0.95        # largest box
    box_color: str = "brown"          # brown = must look like cardboard | any
    min_brown_frac: float = 0.35      # share of the box that must look brown
    diff_threshold: int = 30          # colour change (0-255) = "not the empty spot"
    suppress_shadows: bool = True     # a shadow on the rollers is not a box
    motion_threshold: int = 14        # frame-to-frame change (0-255) = movement
    still_seconds: float = 0.5        # unchanged this long = "still"
    confirm_seconds: float = 0.6      # a still box must stay this long
    # ... and if hands never stop moving over it (a packer who starts on the
    # box the moment it arrives), it is confirmed anyway after this long.
    confirm_busy_seconds: float = 1.2
    # An arm resting on the rollers touches the picture edge with a narrow
    # wrist/forearm; a box touching the edge does so along a whole side.
    # Contact length / sqrt(area) below this = arm-like, rejected.
    arm_contact_ratio: float = 0.35
    # -- when has the box left ---------------------------------------------
    present_cover: float = 0.45       # share of the box's spot still covered = there
    depart_cover: float = 0.25        # below this ...
    depart_seconds: float = 0.4       # ... for this long = it left
    min_pack_seconds: float = 3.0     # shorter visits are not counted as boxes
    max_session_seconds: float = 1800.0  # give up on a "box" after 30 min
    # -- pads ----------------------------------------------------------------
    count_pads: bool = True
    # How pads are counted:
    #   outlet = at the paper machine: the stretch of paper between machine
    #            and box (outlet_zone) is watched; the paper gone from it, or
    #            a clearly different pad lying there, is one pad pulled out.
    #   reach  = every reach into the box that leaves the box looking
    #            different (needs a short pause, about half a second, with no
    #            hand over the box between pads).
    #   auto   = outlet where outlet_zone is measured, otherwise reach.
    pad_method: str = "auto"
    # The stretch of paper between the machine and the box, [x, y, w, h]
    # fractions of the picture; [] = not measured (tools/station_setup.py
    # step 3). It, and the pad's lane on from it, is left out when looking
    # for the box.
    outlet_zone: List[float] = field(default_factory=list)
    # Where the box stands, seen from that stretch: [x, y] fractions of the
    # picture — a point straight on from the stretch, on the side of the box
    # (not the middle of the box). The pad runs from the machine towards it.
    # [] = not measured: then it is worked out from the zone.
    outlet_toward: List[float] = field(default_factory=list)
    # Share of the outlet zone that must look different once the new pad
    # hangs still, to count as one pad taken.
    outlet_min_change: float = 0.15
    outlet_quiet_seconds: float = 0.4 # outlet still this long = the pad has settled
    # A box narrower than the pad stands UNDER it and hardly shows. With this
    # on (and pads counted at the machine) such a box is found each time the
    # pad is pulled out — that is when it shows — and followed from there.
    boxes_under_pad: bool = True
    # A reach starts when this share of the box shows movement ...
    reach_start_motion: float = 0.03
    # ... and ends after the box has been nearly still (below
    # reach_end_motion) for quiet_seconds.
    reach_end_motion: float = 0.02
    quiet_seconds: float = 0.5
    max_reach_seconds: float = 120.0
    # After the hand leaves, this share of the inside of the box must look
    # different than before the reach for it to count as a pad.
    pad_min_change: float = 0.06
    change_threshold: int = 28        # brightness change (0-255) per pixel
    interior_inset_frac: float = 0.12 # ignore the flaps and rim: this much
                                      # of the box's size, in from its outline
    pieces_per_visit: int = 1         # pads per reach (fixed bundles = N)
    expected_pieces: int = 0          # warn when a box leaves with a different
                                      # count; 0 = no check
    # -- background upkeep -------------------------------------------------
    # Something that sits still this long without being a box (a dropped
    # pad, the pad hanging from the machine, a tape gun) becomes part of the
    # empty-spot picture.
    absorb_seconds: float = 5.0
    # Most of the picture changed for this long (lights switched, camera
    # bumped): re-learn the empty spot.
    relearn_seconds: float = 8.0


@dataclass
class PhotosConfig:
    """One picture of every packed box (counting.mode: station).

    The picture is saved the moment the box is counted, in a folder per day,
    and its file name tells the box, its pads and its pack time:
    2026-12-08_143107_box42_3pads_17s.jpg (see boxcounter/photos.py).
    """
    enabled: bool = True
    # Which moment is kept as the picture of a box:
    #   open = the last moment after its last pad that the box lay open to
    #          the camera, no pad from the machine across it. A hand may
    #          still be leaving the box in it.
    #   calm = only moments with nothing moving at the box: never a hand in
    #          the picture, but where the machine pushes the next pad out at
    #          once, that pad lies across the box in it.
    prefer: str = "open"
    dir: str = ""                     # folder for the pictures; "" = <output.data_dir>/photos
    jpeg_quality: int = 90            # 1..100; higher = sharper and bigger files
    # Delete pictures older than this many days; 0 = keep them.
    keep_days: int = 0
    # Never fill the disk: with less free space than this (megabytes) the
    # oldest pictures are deleted to make room; 0 = no check.
    min_free_mb: int = 500


@dataclass
class OutputConfig:
    data_dir: str = "data"
    sqlite: bool = True
    csv: bool = True
    log_level: str = "INFO"
    heartbeat_seconds: float = 30.0


@dataclass
class GpioConfig:
    enabled: bool = False
    pin: int = 17
    active_high: bool = True
    pulse_ms: int = 50


@dataclass
class WebConfig:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8080
    jpeg_quality: int = 70


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    packing: PackingConfig = field(default_factory=PackingConfig)
    station: StationConfig = field(default_factory=StationConfig)
    photos: PhotosConfig = field(default_factory=PhotosConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    gpio: GpioConfig = field(default_factory=GpioConfig)
    web: WebConfig = field(default_factory=WebConfig)


def _build(dc_cls, data: dict, path: str):
    """Build a dataclass from a dict, warning about unknown keys."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"config section '{path}' must be a mapping, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(dc_cls)}
    unknown = set(data) - names
    for key in sorted(unknown):
        log.warning("Ignoring unknown config key '%s.%s'", path, key)
    kwargs = {k: v for k, v in data.items() if k in names}
    return dc_cls(**kwargs)


STATION_NAME_MAX = 40       # it becomes part of every picture's file name


def _as_text(value):
    """A setting that is text, as the YAML file may give it: a bare number
    ("name: 3") arrives as a number and an empty one ("name:") as nothing.
    Anything else that is not text is left for _validate to turn down."""
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value.strip()
    return value


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _validate(cfg: AppConfig) -> None:
    errors = []
    if cfg.camera.source not in ("picamera", "video", "usb"):
        errors.append(f"camera.source must be picamera|video|usb, got '{cfg.camera.source}'")
    if cfg.camera.source == "video" and not cfg.camera.video_path:
        errors.append("camera.video_path is required when camera.source is 'video'")
    if cfg.camera.width <= 0 or cfg.camera.height <= 0:
        errors.append("camera.width/height must be positive")

    roi = cfg.processing.roi
    if len(roi) != 4 or not all(isinstance(v, (int, float)) for v in roi):
        errors.append("processing.roi must be [x, y, w, h] fractions")
    else:
        x, y, w, h = roi
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                and x + w <= 1.0 + 1e-9 and y + h <= 1.0 + 1e-9):
            errors.append(f"processing.roi {roi} out of bounds (fractions of frame)")
    if cfg.processing.method not in ("mog2", "static"):
        errors.append(f"processing.method must be mog2|static, got '{cfg.processing.method}'")
    if not (0.0 < cfg.processing.min_area_frac < cfg.processing.max_area_frac <= 1.0):
        errors.append("processing: need 0 < min_area_frac < max_area_frac <= 1")
    elif cfg.processing.min_area_frac < 0.005:
        # Low enough that belt debris, shadows and parts of the packer's arm
        # start qualifying as boxes — which both inflates the count and holds
        # the background model frozen, making everything downstream worse.
        log.warning(
            "processing.min_area_frac is %.4f — that accepts blobs covering "
            "only %.2f%% of the region of interest, small enough that debris "
            "and shadows may be counted as boxes. Measure your real boxes "
            "with 'python3 tools/wizard.py --geometry' if the count looks "
            "wrong.",
            cfg.processing.min_area_frac, cfg.processing.min_area_frac * 100)

    if cfg.camera.flicker_hz not in (0, 50, 60):
        errors.append(f"camera.flicker_hz must be 0, 50 or 60, got {cfg.camera.flicker_hz}")

    if cfg.counting.mode not in ("station", "conveyor"):
        errors.append(f"counting.mode must be station|conveyor, got '{cfg.counting.mode}'")
    st = cfg.station
    zone = st.zone
    if len(zone) != 4 or not all(isinstance(v, (int, float)) for v in zone):
        errors.append("station.zone must be [x, y, w, h] fractions")
    else:
        x, y, w, h = zone
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                and x + w <= 1.0 + 1e-9 and y + h <= 1.0 + 1e-9):
            errors.append(f"station.zone {zone} out of bounds (fractions of frame)")
    if not (0.0 < st.min_box_frac < st.max_box_frac <= 1.0):
        errors.append("station: need 0 < min_box_frac < max_box_frac <= 1")
    if st.pad_method not in ("auto", "outlet", "reach"):
        errors.append(f"station.pad_method must be auto|outlet|reach, got '{st.pad_method}'")
    ot = st.outlet_toward
    if not (isinstance(ot, (list, tuple)) and len(ot) in (0, 2)
            and all(_is_number(v) and 0.0 <= v <= 1.0 for v in ot)):
        errors.append("station.outlet_toward must be [x, y] fractions of the picture, or []")
    oz = st.outlet_zone
    if oz:
        if len(oz) != 4 or not all(isinstance(v, (int, float)) for v in oz):
            errors.append("station.outlet_zone must be [x, y, w, h] fractions or []")
        else:
            x, y, w, h = oz
            if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                    and x + w <= 1.0 + 1e-9 and y + h <= 1.0 + 1e-9):
                errors.append(f"station.outlet_zone {oz} out of bounds (fractions of frame)")
    elif st.pad_method == "outlet":
        errors.append("station.pad_method is outlet but station.outlet_zone is not "
                      "set — run tools/station_setup.py (step 3)")
    if not (0.0 < st.outlet_min_change < 1.0):
        errors.append("station.outlet_min_change must be between 0 and 1")
    if st.box_color not in ("brown", "any"):
        errors.append(f"station.box_color must be brown|any, got '{st.box_color}'")
    if not (0.0 < st.depart_cover < st.present_cover <= 1.0):
        errors.append("station: need 0 < depart_cover < present_cover <= 1")
    if not (0.0 < st.reach_end_motion < st.reach_start_motion < 1.0):
        errors.append("station: need 0 < reach_end_motion < reach_start_motion < 1")
    if st.work_width < 80:
        errors.append("station.work_width must be >= 80")
    if st.learn_frames < 1:
        errors.append("station.learn_frames must be >= 1")
    if st.pieces_per_visit < 1:
        errors.append("station.pieces_per_visit must be >= 1")
    for name in ("still_seconds", "confirm_seconds", "confirm_busy_seconds",
                 "depart_seconds", "quiet_seconds", "absorb_seconds",
                 "relearn_seconds", "outlet_quiet_seconds"):
        if getattr(st, name) <= 0:
            errors.append(f"station.{name} must be > 0")
    if not isinstance(st.name, str):
        errors.append('station.name must be a name or a number, in quotes: '
                      '"3" or "Line 3"')
    elif len(st.name) > STATION_NAME_MAX:
        errors.append(f"station.name must be at most {STATION_NAME_MAX} characters")

    ph = cfg.photos
    if not isinstance(ph.enabled, bool):
        errors.append("photos.enabled must be true or false")
    if ph.prefer not in ("open", "calm"):
        errors.append(f"photos.prefer must be open|calm, got '{ph.prefer}'")
    if not isinstance(ph.dir, str):
        errors.append('photos.dir must be a folder, or "" for the photos '
                      'folder inside output.data_dir')
    if not _is_number(ph.jpeg_quality) or not (1 <= ph.jpeg_quality <= 100):
        errors.append(f"photos.jpeg_quality must be between 1 and 100, got {ph.jpeg_quality}")
    if not _is_number(ph.keep_days) or ph.keep_days < 0:
        errors.append("photos.keep_days must be >= 0 (0 = keep the pictures)")
    if not _is_number(ph.min_free_mb) or ph.min_free_mb < 0:
        errors.append("photos.min_free_mb must be >= 0 (0 = no check)")

    if cfg.counting.axis not in ("x", "y"):
        errors.append(f"counting.axis must be x|y, got '{cfg.counting.axis}'")
    if not (0.0 < cfg.counting.line_position < 1.0):
        errors.append("counting.line_position must be between 0 and 1")
    if cfg.counting.direction not in ("positive", "negative", "any"):
        errors.append(f"counting.direction must be positive|negative|any, got '{cfg.counting.direction}'")

    if cfg.tracking.min_hits < 1:
        errors.append("tracking.min_hits must be >= 1")

    pk = cfg.packing
    if pk.enabled:
        zone = pk.zone
        if len(zone) != 4 or not all(isinstance(v, (int, float)) for v in zone):
            errors.append("packing.zone must be [x, y, w, h] fractions")
        else:
            x, y, w, h = zone
            if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                    and x + w <= 1.0 + 1e-9 and y + h <= 1.0 + 1e-9):
                errors.append(f"packing.zone {zone} out of bounds (fractions of frame)")
            elif cfg.counting.axis == "y" and y + h > cfg.counting.line_position:
                log.warning("packing.zone reaches past the counting line "
                            "(zone ends at %.2f, line at %.2f) — the box should "
                            "finish packing before it is counted",
                            y + h, cfg.counting.line_position)
            # The detector only sees inside processing.roi; a packing zone
            # outside it can never detect an arm.
            rx, ry, rw, rh = cfg.processing.roi
            if (x < rx - 1e-9 or y < ry - 1e-9
                    or x + w > rx + rw + 1e-9 or y + h > ry + rh + 1e-9):
                log.warning("packing.zone %s extends outside processing.roi %s "
                            "— arm detection is blind outside the ROI; align "
                            "the zone (and leave ring_px of ROI margin around "
                            "the parked box)", zone, cfg.processing.roi)
        if not (0.0 < pk.arm_exit_frac < pk.arm_enter_frac < 1.0):
            errors.append("packing: need 0 < arm_exit_frac < arm_enter_frac < 1")
        if pk.ring_px < 4:
            errors.append("packing.ring_px must be >= 4")
        if pk.pieces_per_visit < 1:
            errors.append("packing.pieces_per_visit must be >= 1")
        if pk.min_visit_frames < 1 or pk.max_visit_frames <= pk.min_visit_frames:
            errors.append("packing: need 1 <= min_visit_frames < max_visit_frames")

    if errors:
        raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(errors))


def load_config(path: str | Path) -> AppConfig:
    """Load and validate the YAML config file."""
    path = Path(path)
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of config must be a mapping")

    known = {f.name for f in dataclasses.fields(AppConfig)}
    for key in sorted(set(raw) - known):
        log.warning("Ignoring unknown config section '%s'", key)

    cfg = AppConfig(
        camera=_build(CameraConfig, raw.get("camera"), "camera"),
        processing=_build(ProcessingConfig, raw.get("processing"), "processing"),
        tracking=_build(TrackingConfig, raw.get("tracking"), "tracking"),
        counting=_build(CountingConfig, raw.get("counting"), "counting"),
        packing=_build(PackingConfig, raw.get("packing"), "packing"),
        station=_build(StationConfig, raw.get("station"), "station"),
        photos=_build(PhotosConfig, raw.get("photos"), "photos"),
        output=_build(OutputConfig, raw.get("output"), "output"),
        gpio=_build(GpioConfig, raw.get("gpio"), "gpio"),
        web=_build(WebConfig, raw.get("web"), "web"),
    )
    cfg.station.name = _as_text(cfg.station.name)
    cfg.photos.dir = _as_text(cfg.photos.dir)
    _validate(cfg)
    return cfg
