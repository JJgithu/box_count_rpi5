"""Main processing loop: capture -> detect -> count -> record.

Two counting modes (counting.mode):
  station  - boxes stop at a packing spot, get filled, and leave; counted when
             they leave (boxcounter/station.py). Pads and pack time included,
             and one picture of every packed box (boxcounter/photos.py).
  conveyor - boxes pass a counting line (detector -> tracker -> line counter,
             with the optional packing monitor attached).
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

from .annotate import draw_overlay, draw_station_overlay, mask_to_bgr
from .camera import FrameSource, create_source
from .config import AppConfig
from .counter import LineCounter
from .detector import BoxDetector
from .gpio_out import GpioPulse
from .packing import PackingMonitor
from .photos import PhotoStore
from .station import StationMonitor
from .status import StatusDisplay, supported as status_supported
from .storage import CountStore
from .tracker import CentroidTracker
from .webui import SharedState, WebUI

log = logging.getLogger(__name__)

_CAMERA_MAX_FAILURES = 30       # consecutive read failures before restart


def _sd_notify(state: str) -> None:
    """Send a message to the systemd notify socket, or do nothing off-systemd.

    Lets systemd's WatchdogSec kill+restart the process if the main loop ever
    hangs (e.g. a CSI camera stall where capture blocks with no exception) —
    the one failure mode a same-process watchdog cannot recover from.
    """
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    try:
        if addr.startswith("@"):            # Linux abstract namespace socket
            addr = "\0" + addr[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(state.encode())
    except OSError:
        pass


class Pipeline:
    def __init__(self, cfg: AppConfig,
                 source: Optional[FrameSource] = None,
                 video_override: Optional[str] = None,
                 display: bool = False,
                 enable_web: Optional[bool] = None,
                 max_frames: Optional[int] = None,
                 status: Optional[bool] = None,
                 record_path: Optional[str] = None):
        self.cfg = cfg
        self.mode = cfg.counting.mode
        self.record_path = record_path
        self._writer = None
        self.source = source or create_source(cfg.camera, video_override)
        self.display = display
        self.max_frames = max_frames
        # Live panel on a terminal; plain log lines under systemd/journal.
        self.use_status = status_supported() if status is None else status

        self.detector = BoxDetector(cfg.processing)
        self.tracker: Optional[CentroidTracker] = None    # built on first frame
        self.counter: Optional[LineCounter] = None        # (needs frame size)
        self.packing: Optional[PackingMonitor] = None     # (needs frame size)
        self.station: Optional[StationMonitor] = None     # (needs frame size)
        self._pack_history: deque = deque(maxlen=50)      # (pieces, pack_s)

        self.store = CountStore(cfg.output.data_dir,
                                use_sqlite=cfg.output.sqlite,
                                use_csv=cfg.output.csv)
        self.gpio = GpioPulse(cfg.gpio)

        self.total = self.store.total()      # resume running totals on restart
        self.pieces_total = self.store.pieces_total()
        self.session_count = 0
        self._event_times: deque = deque(maxlen=600)   # for boxes/min
        self._reset_requested = False
        self._stop = False
        self._start_ts = time.monotonic()
        self._fps = 0.0

        # Averages since the last reset, resumed from the database.
        self._summary = self.store.summary()

        # Station mode: one picture of every packed box, named after the box.
        self.photos: Optional[PhotoStore] = None
        self.photos_saved = 0                     # pictures saved this run
        self._last_photo: Optional[str] = None    # newest one, for the dashboard
        if self.mode == "station" and cfg.photos.enabled:
            try:
                photos = PhotoStore(cfg.photos, cfg.output.data_dir,
                                    station=cfg.station.name)
                newest = photos.recent(1)
            except Exception:
                # A picture folder that cannot be set up is no reason not to count.
                log.exception("No pictures of the boxes in this run: the "
                              "picture folder could not be set up")
            else:
                self.photos = photos
                self._last_photo = newest[0]["path"] if newest else None
                log.info("One picture of every packed box is saved in %s",
                         photos.dir)

        self.state = SharedState()
        self.web: Optional[WebUI] = None
        if enable_web if enable_web is not None else cfg.web.enabled:
            self.web = WebUI(cfg.web, self.state,
                             reset_cb=self.request_reset,
                             recent_cb=self.store.recent,
                             data_dir=cfg.output.data_dir,
                             photos=self.photos)

        self.status: Optional[StatusDisplay] = None
        if self.use_status:
            self.status = StatusDisplay(
                csv_path=str(self.store.csv_path_for(time.time()))
                if cfg.output.csv else "",
                packing=self._counts_pads)

    # -- control ---------------------------------------------------------

    def request_reset(self) -> None:
        """Thread-safe: the web UI calls this; the loop applies it."""
        self._reset_requested = True

    def request_stop(self, *_args) -> None:
        self._stop = True

    def install_signal_handlers(self) -> None:
        signal.signal(signal.SIGINT, self.request_stop)
        signal.signal(signal.SIGTERM, self.request_stop)

    @property
    def _counts_pads(self) -> bool:
        if self.mode == "station":
            return self.cfg.station.count_pads
        return self.cfg.packing.enabled

    # -- geometry --------------------------------------------------------

    def _init_geometry(self, frame) -> None:
        fh, fw = frame.shape[:2]
        diag = (fw ** 2 + fh ** 2) ** 0.5
        tcfg = self.cfg.tracking
        self.tracker = CentroidTracker(
            max_distance=tcfg.max_distance_frac * diag,
            max_disappeared=tcfg.max_disappeared)

        ccfg = self.cfg.counting
        span = fw if ccfg.axis == "x" else fh
        # Detections are clipped to the detector's ROI, so the arm-exclusion
        # bounds must be the ROI's extent along the travel axis (the detector
        # is initialized before this runs, so roi_px is valid).
        rx0, ry0, rw, rh = self.detector.roi_px
        bounds = (rx0, rx0 + rw) if ccfg.axis == "x" else (ry0, ry0 + rh)
        self.counter = LineCounter(
            axis=ccfg.axis,
            line_px=ccfg.line_position * span,
            hysteresis_px=ccfg.hysteresis_frac * span,
            direction=ccfg.direction,
            min_travel_px=ccfg.min_travel_frac * span,
            min_hits=tcfg.min_hits,
            bounds_px=bounds)
        if self.cfg.packing.enabled:
            self.packing = PackingMonitor(self.cfg.packing, (fh, fw))
            log.info("Packing monitor on: zone %s px", self.packing.zone_px)
        log.info("Geometry: frame %dx%d, line at %s=%.0f px, hysteresis %.0f px",
                 fw, fh, ccfg.axis, self.counter.line, self.counter.hyst)

    def _media_time(self) -> float:
        t = self.source.media_time()
        return t if t is not None else time.monotonic()

    def _reset_scene_state(self) -> None:
        """Drop state built on a scene that no longer exists (camera restart
        or background relearn). Counts already taken are unaffected."""
        if self.tracker is not None:
            self.tracker.tracks.clear()
        if self.packing is not None:
            self.packing.reset()
        if self.station is not None:
            self.station.reset()

    # -- stats -----------------------------------------------------------

    def _rate_per_min(self) -> float:
        now = time.time()
        cutoff = now - 60.0
        while self._event_times and self._event_times[0] < cutoff:
            self._event_times.popleft()
        return float(len(self._event_times))

    def _stats(self) -> dict:
        avg_pieces = self._summary.get("avg_pieces")
        avg_pack = self._summary.get("avg_pack_seconds")
        s = {
            "total": self.total,
            "session": self.session_count,
            "rate_per_min": self._rate_per_min(),
            "fps": round(self._fps, 1),
            "uptime_s": int(time.monotonic() - self._start_ts),
            # Averages over every box since the last reset (from the database,
            # so they survive restarts).
            "avg_pieces": round(avg_pieces, 1) if avg_pieces is not None else None,
            "avg_pack_seconds": round(avg_pack, 1) if avg_pack is not None else None,
            # Pictures of the packed boxes: whether they are taken, and the
            # newest one (its path inside the picture folder).
            "photos": self.photos is not None,
            "last_photo": self._last_photo,
        }
        s["mode"] = self.mode
        if self.packing is not None or self.station is not None:
            s["packing"] = self._counts_pads
            s["pieces_total"] = self.pieces_total
            expected = (self.cfg.station.expected_pieces if self.mode == "station"
                        else self.cfg.packing.expected_pieces)
            s["expected_pieces"] = expected or None
            # legacy keys kept for the dashboard
            s["avg_pack_s"] = s["avg_pack_seconds"]
            hist = [p for p in self._pack_history if p[1] is not None]
            if hist:
                s["last_pieces"] = hist[-1][0]
                s["last_pack_s"] = hist[-1][1]
            if self.station is not None:
                s.update(self.station.live_stats())
            else:
                s.update(self.packing.live_stats(self._media_time()))
        return s

    def _record_event(self, ev) -> None:
        """Book one counted box: totals, database/CSV, GPIO, screen."""
        self.total += 1
        self.session_count += 1
        self._event_times.append(ev.ts)
        if ev.pieces is not None:
            self.pieces_total += ev.pieces
        if self.station is not None or self.packing is not None:
            self._pack_history.append((ev.pieces, ev.pack_seconds))
        ev.box_number = self.total
        picture = ""                    # what the log says about its picture
        if self.photos is not None:
            note = f" ({ev.photo_note})" if ev.photo_note else ""
            if ev.photo is None:
                picture = f" — no picture{note}"
            else:
                ev.photo_file = self.photos.save(ev)
                if ev.photo_file:
                    self.photos_saved += 1
                    self._last_photo = ev.photo_file
                    picture = f" — picture {ev.photo_file}{note}"
                else:
                    picture = " — picture not saved"    # the reason is in the log
        # The frame is big and the event lives on in lists: let go of it.
        ev.photo = None
        self.store.record(ev)
        self.gpio.pulse()
        self._summary = self.store.summary()
        if self.status is not None:
            self.status.add_box(self.total, ev.pieces, ev.pack_seconds, ev.ts)
            if picture:
                # The panel has no line for it; the log file keeps it.
                log.info("Box #%d%s", self.total, picture)
        elif ev.pieces is not None:
            log.info("BOX #%d — %d %s, packed in %.1f s%s", self.total, ev.pieces,
                     "pad" if ev.pieces == 1 else "pads", ev.pack_seconds or 0.0, picture)
        elif ev.pack_seconds is not None:
            log.info("BOX #%d — packed in %.1f s%s", self.total,
                     ev.pack_seconds, picture)
        else:
            log.info("BOX #%d (track %d, %dx%d px)%s",
                     self.total, ev.track_id, ev.bbox[2], ev.bbox[3], picture)

    def _record_frame(self, frame) -> None:
        """--record: keep the raw camera picture for replaying later."""
        if self.record_path is None:
            return
        if self._writer is None:
            from pathlib import Path
            Path(self.record_path).parent.mkdir(parents=True, exist_ok=True)
            fh, fw = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                self.record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                float(self.cfg.camera.fps), (fw, fh))
            if not self._writer.isOpened():
                log.error("Cannot record to %s", self.record_path)
                self.record_path = None
                self._writer = None
                return
            log.info("Recording raw video to %s", self.record_path)
        self._writer.write(frame)

    def _station_step(self, frame, frame_idx: int):
        """One frame in station mode. Returns (events, annotated, debug)."""
        if self.station is None:
            self.station = StationMonitor(self.cfg.station, self.cfg.processing.roi,
                                          frame.shape[:2],
                                          debug=self.web is not None or self.display,
                                          photos=(self.cfg.photos.prefer
                                                  if self.photos is not None else False))
            log.info("Station mode: packing zone %s, analysis %dx%d",
                     self.cfg.station.zone, self.station.ww, self.station.wh)
        try:
            events = self.station.update(frame, self._media_time())
        except Exception:
            # A bug in one frame's analysis must never stop the counter.
            log.exception("Station analysis failed this frame; continuing")
            events = []
        return events

    def _handle_reset(self) -> None:
        if self._reset_requested:
            self._reset_requested = False
            self.store.reset()
            self.total = 0
            self.pieces_total = 0
            self._pack_history.clear()
            self._summary = self.store.summary()

    def _tick_fps(self) -> float:
        """Update the fps estimate (exponential moving average); returns now."""
        now = time.monotonic()
        dt = now - self._fps_clock
        self._fps_clock = now
        if dt > 0:
            inst = 1.0 / dt
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        return now

    # -- main loop -------------------------------------------------------

    def run(self) -> dict:
        cfg = self.cfg
        self.source.start()
        if self.web is not None:
            self.web.start()

        frame_idx = 0
        failures = 0
        last_heartbeat = time.monotonic()
        self._fps_clock = time.monotonic()
        wd_clock = 0.0
        _sd_notify("READY=1")           # tell systemd startup is complete
        log.info("Pipeline running (resumed total: %d)", self.total)
        if self.status is not None:
            self.status.start()
            self.status.draw(self._stats(), force=True)

        try:
            while not self._stop:
                frame = self.source.read()
                if frame is None:
                    if self.source.is_live:
                        # A live camera returning None is a transient failure
                        # (USB glitch, dropped CSI frame). Coast, and after a
                        # run of failures fully restart the camera.
                        failures += 1
                        if failures >= _CAMERA_MAX_FAILURES:
                            log.error("Camera unresponsive, restarting it")
                            self.source.stop()
                            time.sleep(2.0)
                            self.source.start()
                            # The restart re-runs auto-exposure and may lock to
                            # a different image; rebuild the background model
                            # and re-warm so stale-model garbage is never
                            # counted, and drop tracker/packing state built on
                            # the old scene.
                            self.detector.reset()
                            self._reset_scene_state()
                            frame_idx = 0
                            failures = 0
                        continue
                    break  # video file ended
                failures = 0
                frame_idx += 1
                self._record_frame(frame)

                if self.mode == "station":
                    for ev in self._station_step(frame, frame_idx):
                        self._record_event(ev)
                    self._handle_reset()
                    now = self._tick_fps()
                    annotated = draw_station_overlay(
                        frame, self.station.overlay(), self.total, self._fps,
                        self._rate_per_min(), self.station.state_text())
                    stats = self._stats()
                    debug = self.station.debug_view() if (self.web or self.display) else None
                    self.state.update(annotated, debug, stats)
                    if self.status is not None:
                        self.status.draw(stats)
                    if self.display:
                        cv2.imshow("boxcounter", annotated)
                        if debug is not None:
                            cv2.imshow("what the counter sees", debug)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    if now - last_heartbeat >= cfg.output.heartbeat_seconds:
                        last_heartbeat = now
                        if self.status is None:
                            log.info("heartbeat: total=%d fps=%.1f — %s", self.total,
                                     self._fps, self.station.state_text())
                    if now - wd_clock >= 1.0:
                        wd_clock = now
                        _sd_notify("WATCHDOG=1")
                    if self.max_frames and frame_idx >= self.max_frames:
                        break
                    continue

                detections, mask = self.detector.process(frame)
                if self.detector.relearned:
                    # The background model was rebuilt mid-run (permanent
                    # scene change): tracks and packing sessions built on the
                    # old scene are no longer meaningful.
                    self.detector.relearned = False
                    self._reset_scene_state()
                if frame_idx <= cfg.processing.warmup_frames:
                    detections = []   # let the background model settle

                if self.tracker is None:
                    self._init_geometry(frame)
                tracks = self.tracker.update(detections)

                media_t = self._media_time()
                if self.packing is not None and frame_idx > cfg.processing.warmup_frames:
                    # Piece counting must never take down box counting.
                    try:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        fh, fw = frame.shape[:2]
                        x0, y0, rw, rh = self.detector.roi_px
                        full_mask = np.zeros((fh, fw), np.uint8)
                        full_mask[y0:y0 + rh, x0:x0 + rw] = mask
                        self.packing.update(media_t, gray, full_mask, tracks)
                    except Exception:
                        log.exception("Packing monitor failed this frame; continuing")

                events = []
                if frame_idx > cfg.processing.warmup_frames:
                    events = self.counter.update(tracks)
                for ev in events:
                    if self.packing is not None:
                        try:
                            session = self.packing.claim_for_track(ev.track_id, media_t)
                        except Exception:
                            log.exception("Packing claim failed; box counted without pieces")
                            session = None
                        if session is not None:
                            ev.pieces = session.pieces
                            ev.pack_seconds = session.pack_seconds
                    self._record_event(ev)

                self._handle_reset()
                now = self._tick_fps()

                pack_overlay = None
                if self.packing is not None:
                    ses = self.packing.session
                    pack_overlay = {
                        "zone_px": self.packing.zone_px,
                        "session_bbox": ses.bbox if ses else None,
                        "pieces": ses.pieces if ses else 0,
                        "elapsed_s": (media_t - ses.start_t) if ses else 0.0,
                        "hand_in": self.packing.hand_in if ses else False,
                    }
                annotated = draw_overlay(frame, tracks, self.detector.roi_px,
                                         cfg.counting.axis,
                                         self.counter.line if self.counter else 0,
                                         self.total, self._fps, self._rate_per_min(),
                                         packing=pack_overlay)
                stats = self._stats()
                self.state.update(annotated, mask_to_bgr(mask), stats)

                if self.status is not None:
                    self.status.draw(stats)

                if self.display:
                    cv2.imshow("boxcounter", annotated)
                    cv2.imshow("mask", mask)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if now - last_heartbeat >= cfg.output.heartbeat_seconds:
                    last_heartbeat = now
                    if self.status is None:      # the panel already shows this
                        log.info("heartbeat: total=%d rate=%.1f/min fps=%.1f tracks=%d",
                                 self.total, self._rate_per_min(), self._fps,
                                 len(tracks))

                # Pet the systemd watchdog ~1x/s; if the loop ever hangs, the
                # pings stop and systemd restarts us.
                if now - wd_clock >= 1.0:
                    wd_clock = now
                    _sd_notify("WATCHDOG=1")

                if self.max_frames and frame_idx >= self.max_frames:
                    break
        finally:
            _sd_notify("STOPPING=1")
            if self.status is not None:
                self.status.stop()
            self.source.stop()
            if self._writer is not None:
                self._writer.release()
                log.info("Recording saved: %s", self.record_path)
            self.store.close()
            self.gpio.close()
            if self.display:
                cv2.destroyAllWindows()

        summary = {"frames": frame_idx, "total": self.total,
                   "session": self.session_count, "fps": round(self._fps, 1),
                   "recording": self.record_path if self._writer is not None else None,
                   # pictures of boxes saved in this run, and their folder
                   "photos": self.photos_saved,
                   "photo_dir": str(self.photos.dir) if self.photos is not None else None}
        log.info("Pipeline stopped: %s", summary)
        return summary
