"""One picture of every packed box: its name, saving it, finding it again.

The station monitor (boxcounter/station.py) picks the picture; the pipeline
hands it over here the moment the box is counted. A picture is one JPEG file
in a folder per day, and its name tells the whole story:

    data/photos/2026-12-08/2026-12-08_143107_box42_3pads_17s.jpg
                           day        time   box   pads  pack time

    Line-3_2026-12-08_143107_box42_3pads_17s.jpg   with station.name "Line 3"

Because everything is in the name, a picture still says which box it shows
after it has been copied off the Pi, away from the database.

Two rules shape the code below:

  * Saving a picture must never get in the way of counting. A full disk, a
    read-only folder or a broken frame costs that one picture and a line in
    the log: never an exception, and never more than a moment of the main
    loop's time (old pictures are cleared out a few at a time).
  * Nothing is ever deleted except pictures this module made: files in a day
    folder of the picture folder whose names read back exactly as
    photo_name() writes them.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import STATION_NAME_MAX, PhotosConfig

log = logging.getLogger(__name__)

_MB = 1024 * 1024

# The longest one save() may spend clearing out old pictures: less than one
# camera frame. Deleting a file can take a millisecond on an SD card and
# there can be thousands to delete; whatever is left waits for the next box.
_WORK_SECONDS = 0.02
_START_SECONDS = 2.0            # ... and at start-up, before counting begins
_SCAN_EVERY_SECONDS = 600.0     # look for pictures past keep_days this often
# When the disk is short of room, free this much more than photos.min_free_mb,
# so that the boxes that follow do not each have to delete a picture first.
_ROOM_FACTOR = 1.2
_SAY_EVERY_SECONDS = 600.0      # repeat "cannot save" in the log this often
# A day folder that has not changed for this long has its number of pictures
# remembered (see PhotoFolder); one that is still being written to is read
# again every time.
_QUIET_SECONDS = 3.0
_MAX_COPIES = 1000              # "_2", "_3" ... for names that are taken


def photo_dir(cfg: PhotosConfig, data_dir: str) -> Path:
    """Where the pictures go: photos.dir, or "photos" in the data folder."""
    if cfg.dir:
        return Path(os.path.expanduser(str(cfg.dir)))
    return Path(data_dir) / "photos"


# -- names ---------------------------------------------------------------------

_NOT_FOR_NAMES = re.compile(r"[^A-Za-z0-9]+")

_NAME = re.compile(
    r"(?:(?P<station>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)_)?"
    r"(?P<day>[0-9]{4}-[0-9]{2}-[0-9]{2})_(?P<clock>[0-9]{6})"
    r"(?:_box(?P<box>[0-9]+))?"
    r"(?:_(?P<pads>[0-9]+)pads?)?"
    r"(?:_(?P<seconds>[0-9]+)s)?"
    r"(?:_(?P<copy>[0-9]+))?"
    r"\.jpg")

_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def station_tag(station) -> str:
    """A station's name the way it is written in file names: "Line 3" ->
    "Line-3". Only letters, digits and "-" are kept (accents are dropped, so
    "Línea" -> "Linea"); everything else becomes one "-". "" = no name."""
    text = unicodedata.normalize("NFKD", "" if station is None else str(station))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _NOT_FOR_NAMES.sub("-", text).strip("-")
    return text[:STATION_NAME_MAX].strip("-")


def _whole(value) -> Optional[int]:
    return None if value is None else max(0, int(value))


def _whole_seconds(seconds) -> Optional[int]:
    """Pack time to whole seconds, halves rounded up: 17.49 -> 17, 17.5 -> 18
    (Python's own round() would turn 16.5 into 16)."""
    if seconds is None:
        return None
    value = float(seconds)
    if not math.isfinite(value):
        return None
    floor = math.floor(value)
    return max(0, int(floor) + (1 if value - floor >= 0.5 else 0))


def _write_name(station: str, day: str, clock: str, box: Optional[int],
                pads: Optional[int], seconds: Optional[int], copy: int = 1) -> str:
    parts = [station] if station else []
    parts += [day, clock]
    if box is not None:
        parts.append(f"box{box}")
    if pads is not None:
        parts.append("1pad" if pads == 1 else f"{pads}pads")
    if seconds is not None:
        parts.append(f"{seconds}s")
    if copy > 1:
        parts.append(str(copy))
    return "_".join(parts) + ".jpg"


def _read_name(name) -> Optional[tuple]:
    """(station, day, clock, box, pads, seconds, copy) from a file name; None
    unless the name is exactly what _write_name() makes of those."""
    if not isinstance(name, str) or len(name) > 255:
        return None
    m = _NAME.fullmatch(name)
    if m is None:
        return None
    day, clock = m.group("day"), m.group("clock")
    try:
        datetime(int(day[:4]), int(day[5:7]), int(day[8:]),
                 int(clock[:2]), int(clock[2:4]), int(clock[4:]))
    except ValueError:
        return None                         # no such day or time of day
    station = m.group("station") or ""
    box, pads, seconds, copy = (None if m.group(k) is None else int(m.group(k))
                                for k in ("box", "pads", "seconds", "copy"))
    copy = 1 if copy is None else copy
    # Writing it again must give the very same name: that turns down
    # "box042", "1pads", "_1" and anything else never written here.
    if (len(station) > STATION_NAME_MAX
            or _write_name(station, day, clock, box, pads, seconds, copy) != name):
        return None
    return station, day, clock, box, pads, seconds, copy


def _name_at(when: datetime, box_number, pads, seconds, station) -> Tuple[str, str]:
    """(day folder, file name) for a box counted at `when`."""
    day = f"{when.year:04d}-{when.month:02d}-{when.day:02d}"
    clock = f"{when.hour:02d}{when.minute:02d}{when.second:02d}"
    return day, _write_name(station_tag(station), day, clock, _whole(box_number),
                            _whole(pads), _whole_seconds(seconds))


def photo_name(ts: float, box_number: Optional[int], pads: Optional[int],
               seconds: Optional[float], station: str = "") -> str:
    """File name for the picture of a box.

    photo_name(ts, 42, 3, 17.2) -> "2026-12-08_143107_box42_3pads_17s.jpg":
    the local date and time of ts, the box's number, the pads in it and its
    pack time in whole seconds (halves rounded up). A part that is not known
    (None) is left out; one pad is "1pad". A station name comes first:
    "Line-3_2026-12-08_143107_box42_3pads_17s.jpg" (see station_tag).
    """
    return _name_at(datetime.fromtimestamp(ts), box_number, pads, seconds, station)[1]


def parse_photo_name(name: str) -> Optional[dict]:
    """What a picture's file name says, or None for a name not made here.

    {"station": "Line-3" or "", "date": "2026-12-08", "time": "14:31:07",
     "box": 42, "pads": 3, "seconds": 17}; box, pads and seconds are None
    where the name leaves them out. The "_2", "_3" added to a name that was
    already taken is accepted too.
    """
    read = _read_name(name)
    if read is None:
        return None
    station, day, clock, box, pads, seconds, _copy = read
    return {"station": station, "date": day,
            "time": f"{clock[:2]}:{clock[2:4]}:{clock[4:]}",
            "box": box, "pads": pads, "seconds": seconds}


def photo_caption(info: dict) -> str:
    """One line for under a picture, from what parse_photo_name() returns:
    "Box 42 · 3 pads · 17 s · 2026-12-08 14:31:07", the station first if the
    name has one."""
    parts = []
    if info.get("station"):
        parts.append(str(info["station"]))
    if info.get("box") is not None:
        parts.append(f"Box {info['box']}")
    if info.get("pads") is not None:
        parts.append("1 pad" if info["pads"] == 1 else f"{info['pads']} pads")
    if info.get("seconds") is not None:
        parts.append(f"{info['seconds']} s")
    parts.append(f"{info['date']} {info['time']}")
    return " · ".join(parts)


# -- what is in the folder -----------------------------------------------------

def _day_folders(root: Path) -> List[str]:
    """Names of the day folders in the picture folder, oldest first."""
    days = []
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                try:
                    if (_DAY.fullmatch(entry.name)
                            and entry.is_dir(follow_symlinks=False)):
                        days.append(entry.name)
                except OSError:
                    continue
    except OSError:
        return []
    days.sort()
    return days


def _order(name: str, day: str) -> Optional[tuple]:
    """Sort key of a picture within its day folder (time, box, copy), or None
    for a file that is not a picture made here for that day. The station name
    plays no part, so a day on which the name was changed stays in order."""
    read = _read_name(name)
    if read is None or read[1] != day:
        return None
    _station, _day, clock, box, _pads, _seconds, copy = read
    return clock, -1 if box is None else box, copy, name


def _pictures(folder: Path, day: str) -> List[str]:
    """File names of the pictures in one day folder, oldest first."""
    found = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                key = _order(entry.name, day)
                try:
                    if key is not None and entry.is_file(follow_symlinks=False):
                        found.append(key)
                except OSError:
                    continue
    except OSError:
        return []
    found.sort()
    return [key[-1] for key in found]


class PhotoFolder:
    """The pictures in a picture folder, newest first.

    Only looks: nothing is created, changed or deleted, so the dashboard and
    the report tool can use it on the folder the counter is writing to.
    """

    def __init__(self, folder):
        self.dir = Path(folder)
        # How many pictures each day folder holds, so that count() and paging
        # far back do not read tens of thousands of names every time:
        # day -> (the folder's change time when it was read, pictures in it).
        # The dashboard's threads and the main loop both come here.
        self._lock = threading.Lock()
        self._counts: Dict[str, Tuple[int, int]] = {}

    def _stamp(self, day: str) -> Optional[Tuple[int, bool]]:
        """The day folder's change time, taken BEFORE the folder is read, and
        whether it had been left alone for a while by then. Only then is what
        is read remembered: any later change is certain to give the folder
        another change time."""
        now = time.time()
        try:
            changed = os.stat(self.dir / day).st_mtime_ns
        except OSError:
            return None
        return changed, now - changed / 1e9 > _QUIET_SECONDS

    def _known(self, day: str, stamp: Optional[Tuple[int, bool]]) -> Optional[int]:
        with self._lock:
            hit = self._counts.get(day)
        if hit is None or stamp is None or hit[0] != stamp[0]:
            return None
        return hit[1]

    def _learn(self, day: str, stamp: Optional[Tuple[int, bool]], count: int) -> None:
        with self._lock:
            if stamp is not None and stamp[1]:
                self._counts[day] = (stamp[0], count)
            else:
                self._counts.pop(day, None)

    def _forget(self, day: str) -> None:
        with self._lock:
            self._counts.pop(day, None)

    def _entry(self, day: str, name: str) -> Optional[dict]:
        info = parse_photo_name(name)
        try:
            size = os.stat(self.dir / day / name).st_size
        except OSError:
            return None                     # deleted since the folder was read
        if info is None:
            return None
        entry = {"path": f"{day}/{name}", "name": name}
        entry.update(info)
        entry["size"] = size
        return entry

    def recent(self, n: int = 48, offset: int = 0) -> List[dict]:
        """Up to n pictures, newest first, after skipping `offset` of them.

        Each is {"path": "2026-12-08/2026-12-08_143107_box42_3pads_17s.jpg"
        (inside the picture folder), "name": the file name, "station", "date",
        "time", "box", "pads", "seconds" (see parse_photo_name), "size": bytes}.
        Reads the day folders newest first and stops when it has enough.
        """
        n, offset = max(0, int(n)), max(0, int(offset))
        out: List[dict] = []
        if n == 0:
            return out
        for day in reversed(_day_folders(self.dir)):
            stamp = self._stamp(day)
            known = self._known(day, stamp)
            if known is not None and offset >= known:
                offset -= known             # a whole day skipped unread
                continue
            names = _pictures(self.dir / day, day)
            self._learn(day, stamp, len(names))
            if offset >= len(names):
                offset -= len(names)
                continue
            names.reverse()                 # newest first
            for name in names[offset:]:
                entry = self._entry(day, name)
                if entry is not None:
                    out.append(entry)
                    if len(out) >= n:
                        return out
            offset = 0
        return out

    def count(self) -> int:
        """How many pictures there are."""
        days = _day_folders(self.dir)
        total = 0
        for day in days:
            stamp = self._stamp(day)
            known = self._known(day, stamp)
            if known is None:
                known = len(_pictures(self.dir / day, day))
                self._learn(day, stamp, known)
            total += known
        with self._lock:                    # days that are gone
            for day in set(self._counts) - set(days):
                del self._counts[day]
        return total

    def find(self, path: str) -> Optional[Path]:
        """The file for a picture's path as recent() gives it ("<day>/<file
        name>"), or None: for anything that is not a picture made here, and
        for a picture that is not (or no longer) there."""
        if not isinstance(path, str):
            return None
        day, slash, name = path.partition("/")
        if not slash or _DAY.fullmatch(day) is None or _order(name, day) is None:
            return None
        folder = self.dir / day
        full = folder / name
        try:
            if folder.is_symlink() or full.is_symlink() or not full.is_file():
                return None
        except OSError:
            return None
        return full


# -- saving, and looking after the folder --------------------------------------

class PhotoStore(PhotoFolder):
    """Saves the picture of each counted box and keeps the folder in check.

    save() is called from the main loop for every counted box; recent() and
    count() from the dashboard's threads at any time.
    """

    def __init__(self, cfg: PhotosConfig, data_dir: str, station: str = ""):
        super().__init__(photo_dir(cfg, data_dir))
        self.cfg = cfg
        self.station = station_tag(station)
        self.saved = 0                      # pictures saved by this store
        self._work = threading.Lock()       # one save() or tidy() at a time
        # photos.keep_days: the day folders still to look through this round
        # (oldest first), when the round started, pictures deleted in it.
        self._queue: List[str] = []
        self._round_started: Optional[float] = None
        self._expired = 0
        # A day folder that could not be finished in the time there was: its
        # day and the pictures not looked at yet (it is not read again).
        self._rest: Optional[Tuple[str, List[str]]] = None
        self._room_rest: Optional[Tuple[str, List[str]]] = None
        # photos.min_free_mb: in the middle of making room; pictures deleted
        # for it; the log was told that boxes get no picture; how many.
        self._making_room = False
        self._made_room = 0
        self._no_room = False
        self._skipped = 0
        # Trouble (cannot save, cannot delete): what the log was told, and how
        # many pictures in a row could not be saved.
        self._traceback_shown = False
        self._said_at: Optional[float] = None
        self._owe_all_clear = False
        self._unsaved = 0
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # Not given up for good: every save() tries the folder again.
            log.warning("The picture folder %s cannot be made (%s). Boxes are "
                        "counted as usual; they get no picture until the "
                        "folder can be written to.", self.dir, exc)
        else:
            self.tidy()

    # -- saving ----------------------------------------------------------------

    def save(self, ev) -> Optional[str]:
        """Save ev.photo as the picture of that box.

        Returns where it went, inside the picture folder
        ("2026-12-08/2026-12-08_143107_box42_3pads_17s.jpg"), or None when
        there is no picture to save, no room for it, or saving failed. Never
        raises: a box that cannot get its picture is still a counted box.
        """
        frame = getattr(ev, "photo", None)
        if frame is None:
            return None
        with self._work:
            try:
                return self._save(ev, frame)
            except Exception as exc:
                self._unsaved += 1
                if self._trouble(
                        f"The picture of box {getattr(ev, 'box_number', None)} "
                        f"could not be saved in {self.dir} "
                        f"({self._unsaved} in a row)", exc):
                    self._owe_all_clear = True
                return None

    def _save(self, ev, frame) -> Optional[str]:
        day, name = _name_at(datetime.fromtimestamp(ev.ts), ev.box_number,
                             ev.pieces, ev.pack_seconds, self.station)
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            room = self._tidy(time.monotonic() + _WORK_SECONDS, new_round=False)
        except Exception as exc:            # a mistake there must not cost the picture
            self._trouble(f"Old pictures in {self.dir} could not be cleared out", exc)
            room = True
        if not room:
            self._skipped += 1
            return None

        import cv2                          # not needed just to read names
        quality = min(100, max(1, int(self.cfg.jpeg_quality)))
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("the camera frame could not be made into a JPEG picture")

        # The day folder is made only now: clearing out (above) removes day
        # folders that are empty, and this one may be new. Should it vanish
        # all the same before the picture is in it (a second counter saving
        # to the same folder does its own clearing out), it is made again.
        folder, wanted = self.dir / day, name
        for last_try in (False, True):
            folder.mkdir(parents=True, exist_ok=True)
            name = self._free_name(folder, wanted)
            # Written under another name first and renamed when complete, so
            # the dashboard never shows half a picture. The write is not
            # forced onto the card (no fsync): that can hold the main loop up
            # for a long moment, and a power cut costs the last seconds of
            # the CSV as well.
            part = folder / (name + ".part")
            try:
                with open(part, "wb") as fh:
                    fh.write(data.tobytes())
                os.replace(part, folder / name)
                break
            except BaseException as exc:
                try:
                    os.unlink(part)
                except OSError:
                    pass
                if last_try or not isinstance(exc, FileNotFoundError):
                    raise

        self._forget(day)
        self.saved += 1
        if self._no_room:
            log.info("There is room on the disk again: pictures of the boxes "
                     "are being saved again (%d boxes got no picture).",
                     self._skipped)
            self._no_room, self._skipped = False, 0
        if self._owe_all_clear:
            log.info("Pictures of the boxes are being saved again "
                     "(%d could not be saved).", self._unsaved)
            self._owe_all_clear = False
        self._unsaved = 0
        return f"{day}/{name}"

    @staticmethod
    def _free_name(folder: Path, name: str) -> str:
        """`name`, or `name` with "_2", "_3" ... when that file is there."""
        if not (folder / name).exists():
            return name
        stem = name[:-len(".jpg")]
        for copy in range(2, _MAX_COPIES + 1):
            other = f"{stem}_{copy}.jpg"
            if not (folder / other).exists():
                return other
        raise FileExistsError(f"{name} and {_MAX_COPIES - 1} copies of it are there already")

    def _trouble(self, what: str, exc: BaseException) -> bool:
        """Tell the log that something went wrong, without filling it: the
        first time with the full error, after that one line every ten minutes
        at most. Returns whether a line was written."""
        now = time.monotonic()
        if not self._traceback_shown:
            self._traceback_shown = True
            log.error("%s. Counting goes on.", what, exc_info=exc)
        elif self._said_at is None or now - self._said_at >= _SAY_EVERY_SECONDS:
            log.error("%s: %s: %s. Counting goes on.", what,
                      type(exc).__name__, exc)
        else:
            return False
        self._said_at = now
        return True

    # -- looking after the folder ----------------------------------------------

    def tidy(self, seconds: Optional[float] = None) -> bool:
        """Clear out old pictures now: those older than photos.keep_days and,
        when the disk has less than photos.min_free_mb free, the oldest ones.

        Runs when the store is made; save() does the same in small steps.
        Works for `seconds` at most (two by default) and leaves the rest to
        the next save(). Returns False when there is no room for a new
        picture. Never raises.
        """
        if seconds is None:
            seconds = _START_SECONDS
        with self._work:
            try:
                return self._tidy(time.monotonic() + seconds, new_round=True)
            except Exception as exc:
                self._trouble(f"Old pictures in {self.dir} could not be cleared out", exc)
                return True

    def _tidy(self, deadline: float, new_round: bool) -> bool:
        self._expire(deadline, new_round)
        return self._make_room(deadline)

    def _delete(self, day: str, name: str) -> bool:
        """Delete one picture. The only place a file is ever deleted, and only
        ever <picture folder>/<day>/<a name made here for that day>."""
        if _DAY.fullmatch(day) is None or _order(name, day) is None:
            return False
        try:
            os.unlink(self.dir / day / name)
        except FileNotFoundError:
            return False
        except OSError as exc:
            self._trouble(f"The old picture {day}/{name} could not be deleted", exc)
            return False
        return True

    def _drop_if_empty(self, day: str) -> None:
        try:
            os.rmdir(self.dir / day)        # refuses unless the folder is empty
        except OSError:
            return
        self._forget(day)

    def _expire(self, deadline: float, new_round: bool) -> None:
        """photos.keep_days: delete pictures whose file is older than that."""
        days = float(self.cfg.keep_days or 0)
        if days <= 0:
            self._queue = []
            return
        if not self._queue:
            now = time.monotonic()
            if (not new_round and self._round_started is not None
                    and now - self._round_started < _SCAN_EVERY_SECONDS):
                return
            self._queue = _day_folders(self.dir)
            self._round_started = now
        cutoff = time.time() - days * 86400.0
        # A picture is never older than the day of its folder: the folders of
        # later days than the cutoff's are not read at all.
        try:
            day = datetime.fromtimestamp(cutoff)
            last_day = f"{day.year:04d}-{day.month:02d}-{day.day:02d}"
        except (OverflowError, OSError, ValueError):
            last_day = ""                   # (before any day there is)
        while self._queue:
            if self._queue[0] > last_day:
                self._queue = []
                break
            if not self._expire_day(self._queue[0], cutoff, deadline):
                return                      # out of time in the middle of a day
            self._queue.pop(0)
            if time.monotonic() >= deadline:
                break
        if not self._queue and self._expired:
            log.info("Deleted %d pictures of boxes older than %g days "
                     "(photos.keep_days).", self._expired, days)
            self._expired = 0

    def _expire_day(self, day: str, cutoff: float, deadline: float) -> bool:
        """One day folder; False when time ran out before the end of it."""
        folder = self.dir / day
        finished, deleted = True, 0
        look_at_clock = False
        # (Reading a folder with thousands of pictures takes a while: one
        # that could not be finished is carried on with, not read again.)
        if self._rest is not None and self._rest[0] == day:
            names = self._rest[1]
        else:
            names = _pictures(folder, day)
        self._rest = None
        for i, name in enumerate(names):
            # Deleting is the slow part: the clock is looked at after every
            # deleted picture, and otherwise after every 32 looked at.
            if (look_at_clock or i % 32 == 31) and time.monotonic() >= deadline:
                finished = False
                self._rest = (day, names[i:])
                break
            look_at_clock = False
            try:
                old = os.lstat(os.path.join(folder, name)).st_mtime < cutoff
            except OSError:
                continue
            if old and self._delete(day, name):
                deleted += 1
                look_at_clock = True
        if deleted:
            self._expired += deleted
            self._forget(day)
        if finished:
            self._drop_if_empty(day)
        return finished

    def _free_bytes(self) -> Optional[int]:
        try:
            usage = shutil.disk_usage(self.dir)
        except OSError:
            return None
        free = getattr(usage, "free", None)
        return int(usage[2] if free is None else free)

    def _make_room(self, deadline: float) -> bool:
        """photos.min_free_mb: with less free space than that, delete the
        oldest pictures. Returns False when there is still too little."""
        need = float(self.cfg.min_free_mb or 0) * _MB
        if need <= 0:
            self._making_room = False
            return True
        free = self._free_bytes()
        if free is None:
            return True                     # cannot tell: do not hold pictures back
        if free < need or self._making_room:
            free = self._delete_oldest(need * _ROOM_FACTOR, free, deadline)
        if free >= need:
            return True
        if not self._no_room:
            self._no_room = True
            log.warning(
                "No room for pictures of the boxes: %d MB free on the disk, "
                "photos.min_free_mb is %g, and %s. Boxes are counted as usual; "
                "they get no picture until there is room.", free // _MB,
                self.cfg.min_free_mb,
                "older pictures are still being deleted" if self._making_room
                else "there are no older pictures left to delete")
        return False

    def _delete_oldest(self, target: float, free: int, deadline: float) -> int:
        """Delete pictures, oldest first, until `target` bytes are free, none
        are left, or time is up (then the next save() carries on). Returns the
        free space afterwards."""
        self._making_room = True
        out_of_time = False
        for day in _day_folders(self.dir):
            if self._room_rest is not None and self._room_rest[0] == day:
                names = self._room_rest[1]  # (carried on with, not read again)
                self._room_rest = None
            else:
                # (a list kept for a later day stays: a folder in front of it
                # that cannot be emptied — a stray file in it — must not make
                # that day be read again at every box)
                names = _pictures(self.dir / day, day)
            done = 0
            for name in names:
                if free >= target or out_of_time:
                    break
                done += 1
                if self._delete(day, name):
                    self._made_room += 1
                    fresh = self._free_bytes()
                    free = free if fresh is None else fresh
                out_of_time = time.monotonic() >= deadline
            else:
                self._drop_if_empty(day)    # every picture of that day is gone
            if names:
                self._forget(day)
            if free >= target or out_of_time:
                if out_of_time and free < target and done < len(names):
                    self._room_rest = (day, names[done:])
                break
        if free < target and out_of_time:
            return free                     # more to do next time
        self._making_room = False
        if self._made_room:
            log.info("Little room on the disk: deleted the %d oldest pictures "
                     "of boxes; %d MB are free now (photos.min_free_mb is %g).",
                     self._made_room, free // _MB, self.cfg.min_free_mb)
            self._made_room = 0
        return free
