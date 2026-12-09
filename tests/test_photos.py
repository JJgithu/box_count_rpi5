"""One picture of every packed box: its name, saving it, looking after the
picture folder, and showing it on the dashboard.

The station monitor picks the picture (tests/test_station.py); these tests
start where the pipeline is handed a counted box that carries one.
"""

import collections
import csv
import logging
import os
import re
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from make_station_video import generate_station_video       # noqa: E402

from boxcounter import photos                               # noqa: E402
from boxcounter import pipeline as pipeline_module          # noqa: E402
from boxcounter.config import (AppConfig, PhotosConfig, WebConfig,  # noqa: E402
                               load_config)
from boxcounter.configedit import set_values                # noqa: E402
from boxcounter.counter import CountEvent                   # noqa: E402
from boxcounter.photos import (PhotoFolder, PhotoStore, parse_photo_name,  # noqa: E402
                               photo_caption, photo_name)
from boxcounter.pipeline import Pipeline                    # noqa: E402
from boxcounter.station import StationMonitor               # noqa: E402
from boxcounter.storage import CountStore                   # noqa: E402
from boxcounter.webui import SharedState, WebUI             # noqa: E402

FPS = 15
WHEN = datetime(2026, 12, 8, 14, 31, 7)      # local time, as on the Pi's clock
TS = WHEN.timestamp()
DAY = "2026-12-08"
MB = 1024 * 1024


@pytest.fixture(autouse=True)
def unhurried(monkeypatch):
    """Clearing out old pictures is cut off after a few hundredths of a
    second per saved picture, so that counting is never held up. On a busy
    test machine that could stop a test's handful of deletions half way;
    here it gets all the time it wants. Doing it bit by bit has its own
    test (test_old_pictures_are_cleared_out_a_few_at_a_time)."""
    monkeypatch.setattr(photos, "_WORK_SECONDS", 60.0)
    monkeypatch.setattr(photos, "_START_SECONDS", 60.0)


def frame(height=48, width=64, shade=90):
    """A camera picture with something in it (small: the tests save many)."""
    img = np.full((height, width, 3), shade, np.uint8)
    cv2.rectangle(img, (width // 4, height // 4), (width // 2, height // 2),
                  (60, 100, 130), -1)
    return img


ANY = object()      # "some picture, whichever"


def box(ts=TS, number=1, pads=3, seconds=17.4, picture=ANY):
    """A counted box as the pipeline hands it to the store."""
    return CountEvent(ts=ts, track_id=number or 0, bbox=(0, 0, 10, 10), area=100.0,
                      direction=0, pieces=pads, pack_seconds=seconds,
                      box_number=number,
                      photo=frame() if picture is ANY else picture)


def new_store(tmp_path, station="", **settings):
    settings.setdefault("min_free_mb", 0)       # the test machine's disk is not the subject
    return PhotoStore(PhotosConfig(**settings), str(tmp_path / "data"), station)


def files_in(folder):
    """Every file under a folder, as sorted "sub/folder/name" texts."""
    folder = Path(folder)
    return sorted(p.relative_to(folder).as_posix()
                  for p in folder.rglob("*") if p.is_file())


def age(path, days):
    """Make a file look as if it was written that many days ago."""
    then = time.time() - days * 86400
    os.utime(path, (then, then))


# -- names ---------------------------------------------------------------------

def test_the_name_tells_day_time_box_pads_and_seconds():
    assert photo_name(TS, 42, 3, 17.2) == "2026-12-08_143107_box42_3pads_17s.jpg"


@pytest.mark.parametrize("seconds,text", [
    (17.49, "17s"), (17.5, "18s"), (16.5, "17s"), (17.0, "17s"),
    (0.2, "0s"), (0.5, "1s"), (599.5, "600s"), (17, "17s"),
])
def test_pack_time_is_rounded_to_whole_seconds_halves_up(seconds, text):
    assert photo_name(TS, 42, 3, seconds) == f"2026-12-08_143107_box42_3pads_{text}.jpg"


@pytest.mark.parametrize("pads,text", [(1, "1pad"), (0, "0pads"), (3, "3pads"),
                                        (12, "12pads")])
def test_one_pad_is_a_pad_and_any_other_number_is_pads(pads, text):
    assert photo_name(TS, 42, pads, 17.0) == f"2026-12-08_143107_box42_{text}_17s.jpg"


def test_what_is_not_known_is_left_out_of_the_name():
    assert photo_name(TS, 42, None, 17.0) == "2026-12-08_143107_box42_17s.jpg"   # pads not counted
    assert photo_name(TS, 42, 3, None) == "2026-12-08_143107_box42_3pads.jpg"
    assert photo_name(TS, None, 3, 17.0) == "2026-12-08_143107_3pads_17s.jpg"
    assert photo_name(TS, None, None, None) == "2026-12-08_143107.jpg"


def test_box_number_is_not_padded_with_zeros():
    assert photo_name(TS, 7, 3, 17.0) == "2026-12-08_143107_box7_3pads_17s.jpg"
    assert photo_name(TS, 12345, 3, 17.0) == "2026-12-08_143107_box12345_3pads_17s.jpg"


@pytest.mark.parametrize("station,start", [
    ("Line 3", "Line-3_"),
    ("3", "3_"),
    (3, "3_"),                              # a bare number in the config file
    ("line_3 / north", "line-3-north_"),    # "_" separates the parts of the name
    ("  A -- 1  ", "A-1_"),
    ("Línea 3", "Linea-3_"),                # accents are dropped, not the letter
    ("#3", "3_"),
    ("", ""), ("   ", ""), ("___", ""), (None, ""),
])
def test_station_name_comes_first_and_is_cleaned_for_file_names(station, start):
    assert (photo_name(TS, 42, 3, 17.2, station)
            == start + "2026-12-08_143107_box42_3pads_17s.jpg")


def test_a_very_long_station_name_is_cut_short():
    name = photo_name(TS, 42, 3, 17.2, "x" * 300)
    assert len(name) < 100 and parse_photo_name(name)["station"] == "x" * 40


@pytest.mark.parametrize("args", [
    (42, 3, 17.2, ""), (42, 1, 17.5, ""), (42, 0, 0.0, ""), (42, None, 17.0, ""),
    (None, 3, None, ""), (None, None, None, ""), (7, 2, 1799.6, "Line 3"),
    (1, 1, 3.0, "3"), (99999, 250, 0.49, "Packing station north-east 12"),
    (5, 4, 12.0, "2026-12-08"),             # a station named like a day
])
def test_every_name_made_here_reads_back(args):
    number, pads, seconds, station = args
    name = photo_name(TS, number, pads, seconds, station)
    info = parse_photo_name(name)
    assert info is not None, name
    assert info["date"] == DAY and info["time"] == "14:31:07"
    assert info["box"] == number and info["pads"] == pads
    assert info["seconds"] == (None if seconds is None else int(seconds + 0.5))
    assert info["station"] == photos.station_tag(station)
    assert set(info) == {"station", "date", "time", "box", "pads", "seconds"}


def test_parse_gives_ints_and_plain_texts():
    assert parse_photo_name("Line-3_2026-12-08_143107_box42_3pads_17s.jpg") == {
        "station": "Line-3", "date": "2026-12-08", "time": "14:31:07",
        "box": 42, "pads": 3, "seconds": 17}
    assert parse_photo_name("2026-12-08_143107_box42_1pad_17s.jpg") == {
        "station": "", "date": "2026-12-08", "time": "14:31:07",
        "box": 42, "pads": 1, "seconds": 17}


def test_the_number_added_to_a_name_that_was_taken_is_accepted():
    for name in ("2026-12-08_143107_box42_3pads_17s_2.jpg",
                 "2026-12-08_143107_box42_3pads_17s_13.jpg",
                 "Line-3_2026-12-08_143107_box42_17s_3.jpg",
                 "2026-12-08_143107_2.jpg"):
        info = parse_photo_name(name)
        assert info is not None and info["time"] == "14:31:07", name
    assert parse_photo_name("2026-12-08_143107_box42_3pads_17s_2.jpg")["seconds"] == 17


@pytest.mark.parametrize("name", [
    "holiday.jpg", "IMG_0042.jpg", "setup_box.jpg", "snapshot.jpg", "", ".jpg",
    "2026-12-08.jpg", "2026-12-08_1431_box42.jpg",
    "2026-12-08_143107_box42_3pads_17s.jpeg",
    "2026-12-08_143107_box42_3pads_17s.JPG",
    "2026-12-08_143107_box42_3pads_17s.png",
    "2026-12-08_143107_box42_3pads_17s.jpg.part",
    "2026-12-08_143107_box42_3pads_17s",
    "2026-12-08_143107_box042_3pads_17s.jpg",        # never zero-padded here
    "2026-12-08_143107_box42_1pads_17s.jpg",         # one pad is "1pad"
    "2026-12-08_143107_box42_3pad_17s.jpg",
    "2026-12-08_143107_box42_3pads_17s_1.jpg",       # copies start at _2
    "2026-12-08_143107_box42_3pads_17s_02.jpg",
    "2026-12-08_143107_box42_3pads_17.5s.jpg",
    "2026-12-08_143107_box42_17s_3pads.jpg",         # wrong order
    "2026-12-08_143107_box-1_3pads_17s.jpg",
    "2026-13-08_143107_box42_3pads_17s.jpg",         # no such month
    "2026-02-30_143107_box42_3pads_17s.jpg",         # no such day
    "2026-12-08_246107_box42_3pads_17s.jpg",         # no such time
    "26-12-08_143107_box42_3pads_17s.jpg",
    "Line 3_2026-12-08_143107_box42_3pads_17s.jpg",  # a space is never written
    "Line_3_2026-12-08_143107_box42_3pads_17s.jpg",
    "-3_2026-12-08_143107_box42_3pads_17s.jpg",
    "a--b_2026-12-08_143107_box42_3pads_17s.jpg",
    "2026-12-08/2026-12-08_143107_box42_3pads_17s.jpg",
    "../2026-12-08_143107_box42_3pads_17s.jpg",
    "2026-12-08_143107_box42_3pads_17s.jpg\n",
    "2026-12-08_143107_box" + "9" * 6000 + ".jpg",
    "x" * 41 + "_2026-12-08_143107_box42_3pads_17s.jpg",
    None, 42, b"2026-12-08_143107_box42_3pads_17s.jpg",
])
def test_names_not_made_here_are_not_recognised(name):
    assert parse_photo_name(name) is None


def test_caption_reads_like_a_sentence():
    read = parse_photo_name
    assert (photo_caption(read("2026-12-08_143107_box42_3pads_17s.jpg"))
            == "Box 42 · 3 pads · 17 s · 2026-12-08 14:31:07")
    assert (photo_caption(read("Line-3_2026-12-08_143107_box42_1pad_17s.jpg"))
            == "Line-3 · Box 42 · 1 pad · 17 s · 2026-12-08 14:31:07")
    assert (photo_caption(read("2026-12-08_143107_box42_17s.jpg"))
            == "Box 42 · 17 s · 2026-12-08 14:31:07")
    assert photo_caption(read("2026-12-08_143107.jpg")) == "2026-12-08 14:31:07"


# -- saving ----------------------------------------------------------------------

def test_save_writes_the_picture_under_its_day(tmp_path):
    store = new_store(tmp_path)
    assert store.dir == tmp_path / "data" / "photos"
    picture = frame(480, 640)
    where = store.save(box(number=42, pads=3, seconds=17.2, picture=picture))

    assert where == "2026-12-08/2026-12-08_143107_box42_3pads_17s.jpg"
    saved = cv2.imread(str(store.dir / where))
    assert saved is not None and saved.shape == picture.shape
    assert abs(float(saved.mean()) - float(picture.mean())) < 3     # the same picture
    assert files_in(store.dir) == [where]                           # no ".part" left
    assert store.saved == 1


def test_save_uses_the_folder_from_the_config_and_the_station_name(tmp_path):
    store = PhotoStore(PhotosConfig(dir=str(tmp_path / "usb" / "boxes"), min_free_mb=0),
                       str(tmp_path / "data"), station="Line 3")
    where = store.save(box(number=7, pads=1, seconds=9.5))
    assert where == "2026-12-08/Line-3_2026-12-08_143107_box7_1pad_10s.jpg"
    assert (tmp_path / "usb" / "boxes" / where).is_file()
    assert not (tmp_path / "data" / "photos").exists()


def test_jpeg_quality_sets_the_size_of_the_file(tmp_path):
    noisy = np.random.default_rng(3).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    sizes = {}
    for quality in (30, 95):
        store = PhotoStore(PhotosConfig(jpeg_quality=quality, min_free_mb=0),
                           str(tmp_path / f"q{quality}"))
        where = store.save(box(picture=noisy))
        sizes[quality] = (store.dir / where).stat().st_size
    assert sizes[30] < 0.6 * sizes[95]


def test_a_box_without_a_picture_saves_nothing(tmp_path):
    store = new_store(tmp_path)
    assert store.save(box(picture=None)) is None
    assert files_in(store.dir) == [] and store.saved == 0


def test_a_name_that_is_taken_gets_a_number(tmp_path):
    store = new_store(tmp_path)
    first, second, third = (store.save(box(number=5)) for _ in range(3))
    assert first == "2026-12-08/2026-12-08_143107_box5_3pads_17s.jpg"
    assert second == "2026-12-08/2026-12-08_143107_box5_3pads_17s_2.jpg"
    assert third == "2026-12-08/2026-12-08_143107_box5_3pads_17s_3.jpg"
    assert files_in(store.dir) == sorted([first, second, third])
    assert [p["path"] for p in store.recent()] == [third, second, first]


def test_a_folder_that_cannot_be_used_costs_the_picture_not_the_count(tmp_path, caplog):
    """The picture folder is a FILE: nothing can be saved, nothing may be
    raised, and once the folder is back pictures are saved again."""
    blocked = tmp_path / "data" / "photos"
    blocked.parent.mkdir()
    blocked.write_text("this is not a folder")
    caplog.set_level(logging.INFO, logger="boxcounter.photos")

    store = new_store(tmp_path)                     # must not raise either
    assert store.save(box(number=1)) is None
    assert store.save(box(number=2)) is None
    assert store.recent() == [] and store.count() == 0
    assert blocked.read_text() == "this is not a folder"

    blocked.unlink()
    where = store.save(box(number=3))
    assert where is not None and (store.dir / where).is_file()
    assert any("being saved again" in r.getMessage() for r in caplog.records)


def test_a_frame_that_cannot_be_encoded_costs_only_that_picture(tmp_path, monkeypatch):
    store = new_store(tmp_path)

    def broken(*args, **kwargs):
        raise cv2.error("the encoder fell over")
    with monkeypatch.context() as m:
        m.setattr(cv2, "imencode", broken)
        assert store.save(box(number=1)) is None
    with monkeypatch.context() as m:
        m.setattr(cv2, "imencode", lambda *a, **k: (False, None))
        assert store.save(box(number=2)) is None
    assert store.save(box(number=3, picture="not a picture at all")) is None
    assert files_in(store.dir) == []                # nothing half-written either

    where = store.save(box(number=4))
    assert where is not None and files_in(store.dir) == [where]


def test_a_write_that_fails_half_way_leaves_no_file_behind(tmp_path, monkeypatch):
    store = new_store(tmp_path)

    def disk_full(src, dst):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(os, "replace", disk_full)
        assert store.save(box(number=1)) is None
    assert files_in(store.dir) == []
    assert store.save(box(number=2)) is not None


def test_a_day_folder_that_vanishes_under_a_save_is_made_again(tmp_path, monkeypatch):
    """Two counters may save to one folder (their station names keep the
    pictures apart). Each clears out day folders that are empty, so one can
    take away the folder the other has just made for its first picture of
    the day: the picture must still be saved."""
    store = new_store(tmp_path)
    really_free_name = PhotoStore._free_name
    taken_away = []

    def free_name(folder, name):        # runs between making the folder and writing
        if len(taken_away) < times:
            taken_away.append(folder)
            folder.rmdir()
        return really_free_name(folder, name)
    monkeypatch.setattr(PhotoStore, "_free_name", staticmethod(free_name))

    times = 1
    where = store.save(box(number=1))
    assert where == "2026-12-08/2026-12-08_143107_box1_3pads_17s.jpg"
    assert files_in(store.dir) == [where] and len(taken_away) == 1

    # A folder that goes away every time is not tried for ever.
    del taken_away[:]
    times = 100
    assert store.save(box(ts=TS + 86400, number=2)) is None
    assert len(taken_away) == 2 and files_in(store.dir) == [where]


def test_failures_do_not_flood_the_log(tmp_path, monkeypatch, caplog):
    """The first failure is logged with the full error; after that at most
    one line every ten minutes, and one line when saving works again."""
    store = new_store(tmp_path)
    caplog.set_level(logging.INFO, logger="boxcounter.photos")

    def broken(*args, **kwargs):
        raise cv2.error("the encoder fell over")
    with monkeypatch.context() as m:
        m.setattr(cv2, "imencode", broken)
        for n in range(1, 31):
            assert store.save(box(number=n)) is None
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 1 and errors[0].exc_info is not None
        assert "box 1 " in errors[0].getMessage()

        m.setattr(photos, "_SAY_EVERY_SECONDS", 0.0)        # "ten minutes later"
        assert store.save(box(number=31)) is None
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 2 and errors[1].exc_info is None
        assert "31 in a row" in errors[1].getMessage()

    caplog.clear()
    assert store.save(box(number=32)) is not None
    assert store.save(box(number=33)) is not None
    again = [r for r in caplog.records if "being saved again" in r.getMessage()]
    assert len(again) == 1


# -- pictures past keep_days -------------------------------------------------------

def test_pictures_older_than_keep_days_are_deleted(tmp_path):
    """By the age of the file. Only pictures made here go: other files in the
    folder, and everything outside it, are left alone."""
    store = new_store(tmp_path, keep_days=30)
    now = time.time()
    old = [store.save(box(ts=now - 40 * 86400, number=1)),
           store.save(box(ts=now - 40 * 86400 + 60, number=2)),
           store.save(box(ts=now - 35 * 86400, number=3))]
    kept = [store.save(box(ts=now - 29 * 86400, number=4)),
            store.save(box(ts=now - 60, number=5))]
    for where, days in zip(old + kept, (40, 40, 35, 29, 0)):
        age(store.dir / where, days)

    # Not ours, although old and in the picture folder:
    old_day = (store.dir / old[2]).parent
    stranger = old_day / "holiday.jpg"                       # another program's picture
    notes = store.dir / "notes.txt"
    loose = store.dir / "2020-01-01_101010_box1_3pads_17s.jpg"    # not in a day folder
    wrong_day = old_day / "2020-01-01_101010_box1_3pads_17s.jpg"  # another day's name
    half = old_day / "2020-01-01_101010_box2_3pads_17s.jpg.part"
    (old_day / "sub").mkdir()
    nested = old_day / "sub" / old[2].split("/")[1]
    # ... and outside the picture folder, with a name made here:
    outside = tmp_path / "elsewhere" / old[0]
    outside.parent.mkdir(parents=True)
    others = [stranger, notes, loose, wrong_day, half, nested, outside]
    for path in others:
        path.write_bytes(b"keep me")
        age(path, 400)

    assert store.tidy() is True
    for where in old:
        assert not (store.dir / where).exists(), where
    for where in kept:
        assert (store.dir / where).is_file(), where
    for path in others:
        assert path.read_bytes() == b"keep me", path
    assert not (store.dir / old[0]).parent.exists()      # a day left empty goes
    assert old_day.is_dir()                              # one that holds other files stays
    assert store.count() == 2
    assert [p["path"] for p in store.recent()] == [kept[1], kept[0]]


def test_old_pictures_go_when_the_counter_starts_and_while_it_runs(tmp_path, monkeypatch):
    now = time.time()
    first = new_store(tmp_path, keep_days=7)
    old = first.save(box(ts=now - 10 * 86400, number=1))
    age(first.dir / old, 10)

    store = new_store(tmp_path, keep_days=7)             # the counter starts again
    assert not (store.dir / old).exists()

    # While it runs, the folder is looked through again every ten minutes,
    # from save(): not before that ...
    old = store.save(box(ts=now - 9 * 86400, number=2))
    age(store.dir / old, 9)
    newer = store.save(box(ts=now, number=3))
    assert (store.dir / old).exists()
    # ... and then it is.
    monkeypatch.setattr(photos, "_SCAN_EVERY_SECONDS", 0.0)
    newest = store.save(box(ts=now + 1, number=4))
    assert not (store.dir / old).exists()
    assert files_in(store.dir) == sorted([newer, newest])


def test_keep_days_zero_keeps_everything(tmp_path):
    store = new_store(tmp_path, keep_days=0)
    where = store.save(box(ts=time.time() - 900 * 86400))
    age(store.dir / where, 900)
    assert store.tidy() is True
    assert new_store(tmp_path, keep_days=0).count() == 1
    assert (store.dir / where).is_file()


def test_a_day_folder_that_is_a_link_to_elsewhere_is_never_touched(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    name = photo_name(TS, 1, 3, 17.0)
    (elsewhere / name).write_bytes(b"keep me")
    age(elsewhere / name, 400)
    store = new_store(tmp_path, keep_days=30)
    try:
        os.symlink(elsewhere, store.dir / DAY, target_is_directory=True)
    except (OSError, NotImplementedError, AttributeError):
        pytest.skip("links cannot be made here")

    assert store.tidy() is True
    assert (elsewhere / name).read_bytes() == b"keep me"
    assert store.recent() == [] and store.count() == 0
    assert store.find(f"{DAY}/{name}") is None


# -- a disk that is nearly full ------------------------------------------------------

Usage = collections.namedtuple("Usage", "total used free")


def test_low_disk_deletes_the_oldest_pictures_first(tmp_path, monkeypatch, caplog):
    store = new_store(tmp_path)
    saved = [store.save(box(ts=TS + 86400 * day + minute * 60, number=3 * day + minute + 1))
             for day in range(2) for minute in range(3)]
    assert len(set(saved)) == 6 and store.count() == 6

    # From here on: 95 MB free, and every picture deleted gives 10 MB back.
    def usage(path):
        gone = 6 - len([f for f in files_in(store.dir) if f in saved])
        return Usage(10 ** 12, 0, (95 + 10 * gone) * MB)
    monkeypatch.setattr(shutil, "disk_usage", usage)
    store.cfg.min_free_mb = 100
    caplog.set_level(logging.INFO, logger="boxcounter.photos")

    newest = store.save(box(ts=TS + 3 * 86400, number=7))

    # Below 100 MB: pictures go, oldest first, until 120 MB are free.
    assert newest is not None
    assert files_in(store.dir) == sorted(saved[3:] + [newest])
    assert not (store.dir / DAY).exists()                # the emptied day folder too
    assert any("deleted the 3 oldest pictures" in r.getMessage() for r in caplog.records)

    # 125 MB free now: nothing more is deleted for the next box.
    another = store.save(box(ts=TS + 3 * 86400 + 60, number=8))
    assert files_in(store.dir) == sorted(saved[3:] + [newest, another])


def test_no_room_and_nothing_left_to_delete_skips_the_picture(tmp_path, monkeypatch, caplog):
    store = new_store(tmp_path)
    for n in range(1, 4):
        assert store.save(box(ts=TS + n, number=n)) is not None
    stranger = store.dir / DAY / "holiday.jpg"
    stranger.write_bytes(b"keep me")

    free = {"mb": 40}       # something else has filled the disk
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: Usage(10 ** 12, 0, free["mb"] * MB))
    store.cfg.min_free_mb = 100
    caplog.set_level(logging.INFO, logger="boxcounter.photos")

    assert store.save(box(ts=TS + 10, number=4)) is None
    assert files_in(store.dir) == [f"{DAY}/holiday.jpg"]     # ours all went; not this
    assert store.save(box(ts=TS + 11, number=5)) is None
    assert store.save(box(ts=TS + 12, number=6)) is None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "No room for pictures" in warnings[0].getMessage()

    free["mb"] = 400        # room again
    where = store.save(box(ts=TS + 13, number=7))
    assert where is not None and (store.dir / where).is_file()
    again = [r for r in caplog.records if "room on the disk again" in r.getMessage()]
    assert len(again) == 1 and "3 boxes got no picture" in again[0].getMessage()
    assert stranger.read_bytes() == b"keep me"


def test_the_first_picture_of_a_day_is_not_lost_to_the_clearing_out(tmp_path, monkeypatch):
    """Clearing out removes day folders that are empty. The folder of a day
    that has just begun is empty too, until its first picture is in it."""
    store = new_store(tmp_path, keep_days=30)
    old = [store.save(box(ts=TS + n, number=n + 1)) for n in range(2)]

    # 95 MB free and 5 MB back per picture: both old ones go, which is enough
    # to save (100) but not to stop looking (120): every folder is visited.
    def usage(path):
        gone = sum(1 for where in old if not (store.dir / where).exists())
        return Usage(10 ** 12, 0, (95 + 5 * gone) * MB)
    monkeypatch.setattr(shutil, "disk_usage", usage)
    store.cfg.min_free_mb = 100
    monkeypatch.setattr(photos, "_SCAN_EVERY_SECONDS", 0.0)     # and keep_days looks too

    first_of_the_day = store.save(box(ts=TS + 86400, number=3))
    assert first_of_the_day == "2026-12-09/2026-12-09_143107_box3_3pads_17s.jpg"
    assert files_in(store.dir) == [first_of_the_day]


def test_min_free_mb_zero_means_no_check(tmp_path, monkeypatch):
    store = new_store(tmp_path, min_free_mb=0)
    first = store.save(box(number=1))
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10 ** 12, 10 ** 12, 0))
    second = store.save(box(number=2))
    assert files_in(store.dir) == sorted([first, second])


def test_a_disk_that_cannot_be_measured_does_not_hold_pictures_back(tmp_path, monkeypatch):
    store = new_store(tmp_path, min_free_mb=100)

    def no_answer(path):
        raise OSError("statvfs failed")
    monkeypatch.setattr(shutil, "disk_usage", no_answer)
    assert store.save(box(number=1)) is not None


def test_old_pictures_are_cleared_out_a_few_at_a_time(tmp_path, monkeypatch):
    """With no time at all to spare, every save still gets a little done and
    the job is finished a few boxes later: saving a picture never waits for
    thousands of old ones to be deleted."""
    now = time.time()
    store = new_store(tmp_path, keep_days=30)
    old = []
    for day, boxes in ((50, 100), (45, 20)):        # one long day, one short
        for n in range(boxes):
            old.append(store.save(box(ts=now - day * 86400 + n, number=n + 1)))
    for where in old:
        age(store.dir / where, 40)
    assert store.count() == 120

    monkeypatch.setattr(photos, "_WORK_SECONDS", 0.0)
    monkeypatch.setattr(photos, "_SCAN_EVERY_SECONDS", 0.0)
    left = []
    for n in range(200):
        assert store.save(box(ts=now + n, number=n + 1)) is not None
        left.append(sum(1 for where in old if (store.dir / where).exists()))
        if left[-1] == 0:
            break
    assert 120 - 32 <= left[0] < 120, f"only a few per save when there is no time: {left}"
    assert left[-1] == 0, f"old pictures still there after {len(left)} saves: {left}"
    assert all(a >= b for a, b in zip(left, left[1:]))

    # The same for a disk that is nearly full: one picture at least per save.
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10 ** 12, 0, 40 * MB))
    store.cfg.min_free_mb = 100
    before = store.count()
    assert store.save(box(ts=now + 100, number=100)) is None
    assert 0 < store.count() < before
    for n in range(before):
        store.save(box(ts=now + 101 + n, number=101 + n))
    assert store.count() == 0


def reads_of_day_folders(monkeypatch):
    """Which day folders are read from here on (for their list of pictures)."""
    read, real = [], photos._pictures

    def pictures(folder, day):
        read.append(day)
        return real(folder, day)
    monkeypatch.setattr(photos, "_pictures", pictures)
    return read


def test_clearing_out_reads_only_the_days_that_can_hold_old_pictures(tmp_path, monkeypatch):
    """A picture is never older than the day of its folder: looking for
    pictures past keep_days leaves the folders of the days since unread —
    with thousands of pictures in each, reading them would hold up the
    counting at every box."""
    now = time.time()
    store = new_store(tmp_path, keep_days=30)
    old = store.save(box(ts=now - 40 * 86400, number=1))
    age(store.dir / old, 40)
    kept = [store.save(box(ts=now - days * 86400, number=n + 2))
            for n, days in enumerate((20, 10, 0))]
    read = reads_of_day_folders(monkeypatch)
    assert store.tidy() is True
    assert read == [old.split("/")[0]]
    assert files_in(store.dir) == sorted(kept)


def test_a_long_day_is_read_once_however_long_clearing_it_out_takes(tmp_path, monkeypatch):
    now = time.time()
    store = new_store(tmp_path, keep_days=30)
    old = [store.save(box(ts=now - 50 * 86400 + n, number=n + 1)) for n in range(100)]
    for where in old:
        age(store.dir / where, 40)
    read = reads_of_day_folders(monkeypatch)
    monkeypatch.setattr(photos, "_WORK_SECONDS", 0.0)
    monkeypatch.setattr(photos, "_SCAN_EVERY_SECONDS", 0.0)
    saves = 0
    while any((store.dir / where).exists() for where in old):
        saves += 1
        assert saves < 200, "the old pictures never go"
        assert store.save(box(ts=now + saves, number=saves)) is not None
    assert saves > 1, "this test wants the clearing out to take several saves"
    assert read == [old[0].split("/")[0]]

    # The same while room is made on a disk that is nearly full.
    left = store.count()
    assert left > 3
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10 ** 12, 0, 40 * MB))
    store.cfg.min_free_mb = 100
    del read[:]
    for n in range(left + 5):
        store.save(box(ts=now + 500 + n, number=500 + n))
    assert len(read) == 1, f"read again and again: {read}"
    assert store.count() == 0


# -- finding pictures again ----------------------------------------------------------

def test_recent_lists_the_newest_first_across_days(tmp_path):
    store = new_store(tmp_path)
    saved = []
    for day in range(3):
        for n in range(4):
            ts = (WHEN + timedelta(days=day, minutes=n)).timestamp()
            saved.append(store.save(box(ts=ts, number=len(saved) + 1, pads=n)))
    (store.dir / DAY / "holiday.jpg").write_bytes(b"not a picture of a box")
    (store.dir / "2026-12-09" / "notes.txt").write_text("nor this")
    newest_first = saved[::-1]

    assert store.count() == 12
    assert [p["path"] for p in store.recent()] == newest_first
    assert [p["path"] for p in store.recent(5)] == newest_first[:5]
    assert [p["path"] for p in store.recent(5, 5)] == newest_first[5:10]     # across a day
    assert [p["path"] for p in store.recent(5, 10)] == newest_first[10:]
    assert store.recent(5, 12) == [] and store.recent(0) == []
    pages = [store.recent(5, offset) for offset in range(0, 15, 5)]
    assert [p["path"] for page in pages for p in page] == newest_first

    first = store.recent(1)[0]
    assert first == {"path": saved[-1], "name": saved[-1].split("/")[1],
                     "station": "", "date": "2026-12-10", "time": "14:34:07",
                     "box": 12, "pads": 3, "seconds": 17,
                     "size": (store.dir / saved[-1]).stat().st_size}
    assert first["size"] > 100


def test_recent_orders_boxes_by_time_whatever_the_station_was_called(tmp_path):
    """The station's name was changed in the middle of the day: the pictures
    stay in the order the boxes were packed."""
    data = tmp_path / "data"
    first = PhotoStore(PhotosConfig(min_free_mb=0), str(data), "Zebra").save(box(ts=TS, number=1))
    second = PhotoStore(PhotosConfig(min_free_mb=0), str(data), "").save(box(ts=TS + 60, number=2))
    third = PhotoStore(PhotosConfig(min_free_mb=0), str(data), "Alpha").save(box(ts=TS + 120, number=3))
    assert [p["path"] for p in PhotoFolder(data / "photos").recent()] == [third, second, first]
    assert [p["station"] for p in PhotoFolder(data / "photos").recent()] == ["Alpha", "", "Zebra"]


def test_count_and_recent_see_what_changed_since_they_last_looked(tmp_path, monkeypatch):
    """How many pictures a day folder holds is remembered once the folder
    has been left alone for a while; a change must always be noticed."""
    # "A while" is seconds on the Pi; an hour here, so that a test machine
    # that stalls for a moment cannot make a fresh folder look left alone.
    monkeypatch.setattr(photos, "_QUIET_SECONDS", 3600.0)
    store = new_store(tmp_path)
    for day in range(3):
        for n in range(3):
            store.save(box(ts=(WHEN + timedelta(days=day, minutes=n)).timestamp(),
                           number=3 * day + n + 1))
    for folder in store.dir.iterdir():           # left alone since yesterday
        then = time.time() - 86400
        os.utime(folder, (then, then))
    assert store.count() == 9 and store.count() == 9
    assert len(store._counts) == 3, "quiet day folders should be remembered"
    assert [p["box"] for p in store.recent(2, 6)] == [3, 2]      # two days skipped unread

    newest = store.save(box(ts=(WHEN + timedelta(days=2, minutes=9)).timestamp(), number=10))
    assert store.count() == 10
    assert store.recent(1)[0]["path"] == newest

    reader = PhotoFolder(store.dir)              # as the report tool reads it
    assert reader.count() == 10

    # A clock that ticks slowly gives a folder the same change time twice.
    # A folder that was written to a moment ago is therefore read again.
    today = store.dir / newest.split("/")[0]
    changed = os.stat(today).st_mtime_ns
    another = store.save(box(ts=(WHEN + timedelta(days=2, minutes=10)).timestamp(), number=11))
    os.utime(today, ns=(changed, changed))
    assert reader.count() == 11 and reader.recent(1)[0]["path"] == another
    (store.dir / another).unlink()
    os.utime(today, ns=(changed, changed))
    assert reader.count() == 10 and store.count() == 10
    victim = store.dir / store.recent(1, 9)[0]["path"]
    victim.unlink()                              # somebody deletes a picture by hand
    assert reader.count() == 9 and store.count() == 9
    assert [p["box"] for p in store.recent(48)] == [10, 9, 8, 7, 6, 5, 4, 3, 2]
    shutil.rmtree(store.dir / DAY)               # ... and a whole day
    assert store.count() == 7 and reader.count() == 7
    assert DAY not in store._counts


def test_listing_reads_no_more_day_folders_than_it_needs(tmp_path, monkeypatch):
    """With tens of thousands of pictures the dashboard must stay quick: the
    newest page comes from the newest day folder alone, and a page far back
    does not read the days in between again."""
    monkeypatch.setattr(photos, "_QUIET_SECONDS", 3600.0)
    store = new_store(tmp_path)
    for day in range(10):
        for n in range(6):
            store.save(box(ts=(WHEN + timedelta(days=day, minutes=n)).timestamp(),
                           number=6 * day + n + 1))
    for folder in store.dir.iterdir():           # left alone since yesterday
        then = time.time() - 86400
        os.utime(folder, (then, then))

    read = []
    really_read = photos._pictures

    def watched(folder, day):
        read.append(day)
        return really_read(folder, day)
    monkeypatch.setattr(photos, "_pictures", watched)

    assert [p["box"] for p in store.recent(4)] == [60, 59, 58, 57]
    assert read == ["2026-12-17"]                # the newest day, nothing else
    read.clear()
    assert [p["box"] for p in store.recent(4, 4)] == [56, 55, 54, 53]
    assert read == ["2026-12-17", "2026-12-16"]

    read.clear()
    assert store.count() == 60
    assert sorted(read) == sorted(set(read)) and len(read) <= 10     # each day once at most
    read.clear()
    assert store.count() == 60 and read == []    # nothing changed: nothing read again
    assert [p["box"] for p in store.recent(3, 38)] == [22, 21, 20]
    assert read == ["2026-12-11"]                # six days skipped without reading them

    read.clear()
    newest = store.save(box(ts=(WHEN + timedelta(days=9, minutes=30)).timestamp(), number=61))
    assert store.recent(1)[0]["path"] == newest and store.count() == 61
    assert set(read) == {"2026-12-17"}           # only the day that changed


def test_find_only_knows_pictures_made_here(tmp_path):
    store = new_store(tmp_path)
    where = store.save(box())
    (store.dir / DAY / "holiday.jpg").write_bytes(b"x")
    (tmp_path / "data" / "secret.txt").write_text("secret")
    assert store.find(where) == store.dir / where
    for path in (f"{DAY}/holiday.jpg", "../secret.txt", f"{DAY}/../../secret.txt",
                 where.replace("box1", "box2"),              # not there
                 where.split("/")[1],                        # no day folder
                 "2026-12-09/" + where.split("/")[1],        # another day's folder
                 "/" + where, where + "/", where.replace("/", "\\"), "", None):
        assert store.find(path) is None, path


# -- the pipeline --------------------------------------------------------------------

def pipeline_config(video, data_dir) -> AppConfig:
    """As tests/test_station.py runs the whole program on a video."""
    cfg = AppConfig()
    cfg.counting.mode = "station"
    cfg.camera.source = "video"
    cfg.camera.video_path = str(video)
    cfg.processing.roi = [0.05, 0.0, 0.90, 1.0]
    cfg.output.data_dir = str(data_dir)
    cfg.web.enabled = False
    cfg.gpio.enabled = False
    cfg.photos.min_free_mb = 0          # the test machine's disk is not the subject
    return cfg


@pytest.fixture(scope="module")
def tiny_video(tmp_path_factory):
    """A few seconds of the empty station. The tests below build the pipeline
    on it without running it, so one video does for all of them."""
    video = tmp_path_factory.mktemp("video") / "station.mp4"
    generate_station_video(str(video), pads_per_box=(), fps=FPS, rest_hand=False)
    return video


def counted_box(picture=ANY, ts=None):
    """What the station monitor hands the pipeline for a packed box."""
    return CountEvent(ts=time.time() if ts is None else ts, track_id=1,
                      bbox=(0, 0, 10, 10), area=100.0,
                      direction=0, pieces=3, pack_seconds=17.4,
                      photo=(np.full((480, 640, 3), 90, np.uint8)
                             if picture is ANY else picture))


def test_pipeline_saves_the_picture_and_remembers_it_with_the_box(tmp_path, tiny_video):
    data = tmp_path / "data"
    p = Pipeline(pipeline_config(tiny_video, data), enable_web=False)
    assert p.photos is not None and p.photos.dir == data / "photos"
    assert p._stats()["photos"] is True and p._stats()["last_photo"] is None

    ev = counted_box()
    p._record_event(ev)

    day = datetime.fromtimestamp(ev.ts).strftime("%Y-%m-%d")
    name = photo_name(ev.ts, 1, 3, 17.4)
    assert name.endswith("_box1_3pads_17s.jpg")
    assert files_in(data / "photos") == [f"{day}/{name}"]
    assert cv2.imread(str(data / "photos" / day / name)).shape == (480, 640, 3)
    assert ev.photo is None, "the frame must not live on with the event"
    assert ev.photo_file == f"{day}/{name}" and ev.box_number == 1
    assert p.photos_saved == 1
    assert p._stats()["last_photo"] == f"{day}/{name}"

    # The next box gets its own picture; one without a picture gets none.
    # (The same moment for all three, so that midnight cannot come between.)
    second = counted_box(ts=ev.ts)
    p._record_event(second)
    third = counted_box(picture=None, ts=ev.ts)
    p._record_event(third)
    assert second.photo_file.endswith("_box2_3pads_17s.jpg")
    assert third.photo_file is None and third.photo is None
    assert p._stats()["last_photo"] == second.photo_file
    assert p.store.recent(3)[0]["photo"] is None
    assert p.store.recent(3)[1]["photo"] == second.photo_file
    p.store.close()

    rows = sqlite3.connect(data / "boxcount.db").execute(
        "SELECT pieces, photo FROM events ORDER BY id").fetchall()
    assert rows == [(3, ev.photo_file), (3, second.photo_file), (3, None)]
    with open(next(data.glob("events_*.csv")), newline="") as f:
        lines = list(csv.DictReader(f))
    assert [line["photo"] for line in lines] == [ev.photo_file, second.photo_file, ""]
    assert [line["box"] for line in lines] == ["1", "2", "3"]
    assert list(lines[0])[:5] == ["box", "timestamp", "pads", "pack_seconds", "photo"]

    # After a restart the dashboard still knows the newest picture.
    again = Pipeline(pipeline_config(tiny_video, data), enable_web=False)
    assert again._stats()["last_photo"] == second.photo_file
    assert again.photos_saved == 0
    again.store.close()


def test_pipeline_puts_the_station_name_in_front(tmp_path, tiny_video):
    cfg = pipeline_config(tiny_video, tmp_path / "data")
    cfg.station.name = "Line 3"
    p = Pipeline(cfg, enable_web=False)
    ev = counted_box()
    p._record_event(ev)
    p.store.close()
    assert ev.photo_file.split("/")[1].startswith("Line-3_")
    assert ev.photo_file.endswith("_box1_3pads_17s.jpg")


def test_pipeline_logs_which_picture_belongs_to_the_box(tmp_path, tiny_video, caplog):
    caplog.set_level(logging.INFO, logger="boxcounter.pipeline")
    p = Pipeline(pipeline_config(tiny_video, tmp_path / "data"), enable_web=False,
                 status=False)
    ev = counted_box()
    ev.photo_note = "the last moment with no hand over the box"
    p._record_event(ev)
    p._record_event(counted_box(picture=None))
    p.store.close()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("BOX #")]
    assert lines[0] == (f"BOX #1 — 3 pads, packed in 17.4 s — picture {ev.photo_file} "
                        f"(the last moment with no hand over the box)")
    assert lines[1] == "BOX #2 — 3 pads, packed in 17.4 s — no picture"

    # With the live panel on the screen there are no "BOX" lines; the log
    # file still gets to know which picture belongs to the box.
    caplog.clear()
    p = Pipeline(pipeline_config(tiny_video, tmp_path / "panel"), enable_web=False,
                 status=True)
    ev = counted_box()
    ev.photo_note = "the last moment with no hand over the box"
    p._record_event(ev)
    p.store.close()
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("Box #")] == [
        f"Box #1 — picture {ev.photo_file} (the last moment with no hand over the box)"]


def test_pipeline_counts_the_box_when_the_picture_cannot_be_saved(tmp_path, tiny_video,
                                                                  monkeypatch):
    data = tmp_path / "data"
    p = Pipeline(pipeline_config(tiny_video, data), enable_web=False)

    def broken(*args, **kwargs):
        raise cv2.error("the encoder fell over")
    monkeypatch.setattr(cv2, "imencode", broken)
    ev = counted_box()
    p._record_event(ev)
    assert p.total == 1 and ev.photo is None and ev.photo_file is None
    assert p.store.recent(1)[0]["photo"] is None
    assert p._stats()["last_photo"] is None and p.photos_saved == 0
    p.store.close()


def test_no_pictures_when_they_are_switched_off(tmp_path, tiny_video):
    data = tmp_path / "data"
    cfg = pipeline_config(tiny_video, data)
    cfg.photos.enabled = False
    p = Pipeline(cfg, enable_web=False)
    assert p.photos is None
    ev = counted_box()
    p._record_event(ev)
    p.store.close()
    assert ev.photo is None and ev.photo_file is None
    assert not (data / "photos").exists()
    assert not list(data.rglob("*.jpg"))
    stats = p._stats()
    assert stats["photos"] is False and stats["last_photo"] is None


def test_no_pictures_in_conveyor_mode(tmp_path, tiny_video):
    data = tmp_path / "data"
    cfg = pipeline_config(tiny_video, data)
    cfg.counting.mode = "conveyor"
    p = Pipeline(cfg, enable_web=False)
    p.store.close()
    assert p.photos is None and p._stats()["photos"] is False
    assert not (data / "photos").exists()


def test_a_picture_folder_that_cannot_be_made_does_not_stop_the_counter(tmp_path, tiny_video):
    data = tmp_path / "data"
    data.mkdir()
    (data / "photos").write_text("this is not a folder")
    p = Pipeline(pipeline_config(tiny_video, data), enable_web=False)
    ev = counted_box()
    p._record_event(ev)
    assert p.total == 1 and ev.photo is None and ev.photo_file is None
    p.store.close()


def test_the_whole_program_saves_one_picture_per_box(tmp_path, monkeypatch):
    """One box through the whole program, with a station monitor that hands
    over a picture with every counted box (as it does when asked for photos):
    the box's own numbers end up in the picture's name."""
    video = tmp_path / "station.mp4"
    truth = generate_station_video(str(video), pads_per_box=(2,), fps=FPS, rest_hand=False)
    asked = {}

    class WithPicture(StationMonitor):
        def __init__(self, *args, **kwargs):
            asked.update(kwargs)
            super().__init__(*args, **kwargs)

        def update(self, frame, t):
            events = super().update(frame, t)
            for ev in events:
                ev.photo = frame.copy()
                ev.photo_note = "picked by the test"
            return events

    monkeypatch.setattr(pipeline_module, "StationMonitor", WithPicture)
    data = tmp_path / "data"
    summary = Pipeline(pipeline_config(video, data)).run()

    assert asked.get("photos") == "open", "the pipeline must ask the monitor for pictures"
    assert summary["total"] == truth["boxes"] == 1
    assert summary["photos"] == 1 and summary["photo_dir"] == str(data / "photos")
    (pieces, seconds, where), = sqlite3.connect(data / "boxcount.db").execute(
        "SELECT pieces, pack_seconds, photo FROM events").fetchall()
    assert files_in(data / "photos") == [where]
    info = parse_photo_name(where.split("/")[1])
    assert info["box"] == 1 and info["pads"] == pieces
    assert abs(info["seconds"] - seconds) <= 0.5
    assert where.split("/")[0] == info["date"]
    picture = cv2.imread(str(data / "photos" / where))
    assert picture.shape == (480, 640, 3)


@pytest.mark.parametrize("prefer,enabled,asked_for", [
    ("open", True, "open"), ("calm", True, "calm"), ("calm", False, False)])
def test_the_monitor_is_asked_for_the_kind_of_picture_that_is_set(
        tmp_path, tiny_video, monkeypatch, prefer, enabled, asked_for):
    """photos.prefer reaches the station monitor, which picks the picture;
    with pictures off it is not asked for any."""
    asked = {}

    class Watched(StationMonitor):
        def __init__(self, *args, **kwargs):
            asked.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "StationMonitor", Watched)
    cfg = pipeline_config(tiny_video, tmp_path / "data")
    cfg.photos.prefer, cfg.photos.enabled = prefer, enabled
    Pipeline(cfg).run()
    assert "photos" in asked and asked["photos"] == asked_for
    assert type(asked["photos"]) is type(asked_for)


# -- remembered with the box: database and CSV -----------------------------------------

def stored_box(ts, number, where=None):
    ev = CountEvent(ts=ts, track_id=number, bbox=(10, 20, 100, 80), area=8000.0,
                    direction=0, pieces=3, pack_seconds=11.4, box_number=number)
    ev.photo_file = where
    return ev


def test_a_database_from_before_the_pictures_is_migrated(tmp_path):
    conn = sqlite3.connect(tmp_path / "boxcount.db")
    conn.executescript("""
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, iso TEXT NOT NULL,
            track_id INTEGER, x INTEGER, y INTEGER, w INTEGER, h INTEGER, area REAL,
            direction INTEGER, pieces INTEGER, pack_seconds REAL);
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO events (ts, iso, track_id, x, y, w, h, area, direction, pieces, pack_seconds)
            VALUES (1.0, '2026-12-01T08:00:00', 1, 0, 0, 10, 10, 100.0, 0, 4, 9.5);
    """)
    conn.commit()
    conn.close()

    store = CountStore(str(tmp_path), use_sqlite=True, use_csv=False)
    store.record(stored_box(time.time(), 2, "2026-12-08/2026-12-08_143107_box2_3pads_11s.jpg"))
    newest, oldest = store.recent(5)
    assert newest["photo"] == "2026-12-08/2026-12-08_143107_box2_3pads_11s.jpg"
    assert oldest["photo"] is None and oldest["pieces"] == 4
    assert store.total() == 2
    store.close()
    CountStore(str(tmp_path), use_sqlite=True, use_csv=False).close()    # and again: no harm


OLD_HEADER = "box,timestamp,pads,pack_seconds,track_id,x,y,w,h,area,direction"


def test_a_day_file_with_older_columns_is_never_appended_to(tmp_path):
    """Today's CSV was started by the version before the pictures: rows with
    the picture column go to events_<day>_v2.csv, and if that one is in the
    way too, to _v3."""
    now = time.time()
    day = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    old = tmp_path / f"events_{day}.csv"
    old.write_text(OLD_HEADER + "\n1,2026-12-08T08:00:00,3,11.4,1,10,20,100,80,8000,0\n")
    before = old.read_text()

    store = CountStore(str(tmp_path), use_sqlite=False, use_csv=True)
    assert store.csv_path_for(now) == tmp_path / f"events_{day}_v2.csv"
    store.record(stored_box(now, 2, "a/b.jpg"))
    assert old.read_text() == before
    v2 = tmp_path / f"events_{day}_v2.csv"
    with open(v2, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["box", "timestamp", "pads", "pack_seconds", "photo",
                       "track_id", "x", "y", "w", "h", "area", "direction"]
    assert rows[1][0] == "2" and rows[1][4] == "a/b.jpg"

    # Appending goes on in _v2 as long as its columns are today's ...
    store.record(stored_box(now, 3, None))
    assert len(v2.read_text().splitlines()) == 3
    assert not (tmp_path / f"events_{day}_v3.csv").exists()

    # ... and moves on to _v3 when _v2 has other columns as well.
    v2.write_text("box,timestamp,pads\n9,2026-12-08T09:00:00,1\n")
    assert store.csv_path_for(now) == tmp_path / f"events_{day}_v3.csv"
    store.record(stored_box(now, 4, "c/d.jpg"))
    store.close()
    assert v2.read_text() == "box,timestamp,pads\n9,2026-12-08T09:00:00,1\n"
    with open(tmp_path / f"events_{day}_v3.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["box"], r["photo"]) for r in rows] == [("4", "c/d.jpg")]


# -- the dashboard -----------------------------------------------------------------------

def web_client(photo_store, data_dir=None, recent=None, stats=None):
    state = SharedState()
    state.update(np.full((48, 64, 3), 90, np.uint8), None, stats or {})
    ui = WebUI(WebConfig(), state, recent_cb=recent,
               data_dir=str(data_dir) if data_dir else None, photos=photo_store)
    return ui._build_app().test_client()


def test_photos_page_shows_the_newest_first_and_pages(tmp_path):
    store = new_store(tmp_path, station="Line 3")
    saved = [store.save(box(ts=(WHEN + timedelta(days=n // 25, minutes=n % 25)).timestamp(),
                            number=n + 1, pads=n % 4))
             for n in range(60)]
    client = web_client(store)

    first = client.get("/photos")
    assert first.status_code == 200 and first.mimetype == "text/html"
    page = first.get_data(as_text=True)
    shown = [where for where in saved if f'href="/photo/{where}"' in page]
    assert shown == saved[12:]                                  # the 48 newest
    places = [page.index(f'href="/photo/{where}"') for where in saved[12:]]
    assert places == sorted(places, reverse=True)               # newest first
    assert page.count('<img loading="lazy" src="/photo/') == 48
    words = re.sub(r"<[^>]+>", "", page)                        # what a person reads
    assert "Line-3 · Box 60 · 3 pads · 17 s · 2026-12-10 14:40:07" in words
    assert "Line-3 · Box 14 · 1 pad · 17 s · 2026-12-08 14:44:07" in words
    assert "60 in all" in page and "Page 1 of 2" in page
    assert 'href="/photos?page=2"' in page and "newer" not in page
    assert 'href="/"' in page                                   # back to the dashboard

    second = client.get("/photos?page=2").get_data(as_text=True)
    assert [w for w in saved if f'href="/photo/{w}"' in second] == saved[:12]
    assert 'href="/photos?page=1"' in second and 'href="/photos?page=3"' not in second
    assert "Page 2 of 2" in second

    assert client.get("/photos?page=3").get_data(as_text=True) == second     # past the end
    for odd in ("0", "-4", "abc", "1.5", ""):
        assert (client.get(f"/photos?page={odd}").get_data(as_text=True) == page), odd


def test_photos_page_before_the_first_box_and_with_pictures_off(tmp_path):
    none_yet = web_client(new_store(tmp_path)).get("/photos").get_data(as_text=True)
    assert "No pictures yet" in none_yet and "every box that" in none_yet
    assert 'href="/"' in none_yet and "<img" not in none_yet

    switched_off = web_client(None).get("/photos")
    assert switched_off.status_code == 200
    text = switched_off.get_data(as_text=True)
    assert "No pictures of the boxes are being taken" in text
    assert "enabled: true" in text and "photos:" in text and "config/config.yaml" in text
    assert 'href="/"' in text
    assert web_client(None).get(f"/photo/{DAY}/{photo_name(TS, 1, 3, 17.0)}").status_code == 404


def test_a_picture_is_shown_in_the_browser_not_downloaded(tmp_path):
    store = new_store(tmp_path)
    where = store.save(box(number=42, picture=frame(120, 160)))
    reply = web_client(store).get(f"/photo/{where}")
    assert reply.status_code == 200 and reply.mimetype == "image/jpeg"
    assert "attachment" not in reply.headers.get("Content-Disposition", "")
    picture = cv2.imdecode(np.frombuffer(reply.data, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (120, 160, 3)
    assert reply.data == (store.dir / where).read_bytes()


def test_only_pictures_of_boxes_can_be_fetched(tmp_path):
    """/photo/ hands out pictures the store made and nothing else: no other
    file in the picture folder, nothing outside it."""
    data = tmp_path / "data"
    store = new_store(tmp_path)
    where = store.save(box(number=42))
    name = where.split("/")[1]
    (data / "config.yaml").write_text("secret")
    (data / "boxcount.db").write_bytes(b"secret")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text("secret")
    (store.dir / DAY / "holiday.jpg").write_bytes(b"secret")
    (store.dir / DAY / "notes.txt").write_text("secret")
    (store.dir / DAY / (name + ".part")).write_bytes(b"secret")
    (store.dir / name).write_bytes(b"secret")                       # not in a day folder
    (store.dir / "2026-12-09").mkdir()
    (store.dir / "2026-12-09" / name).write_bytes(b"secret")        # another day's folder
    client = web_client(store, data_dir=data)
    assert client.get(f"/photo/{where}").status_code == 200

    for path in (
            "/photo/../config/config.yaml",
            "/photo/../../config/config.yaml",
            "/photo/..%2Fconfig.yaml",
            "/photo/%2e%2e/config.yaml",
            "/photo/%2e%2e%2fboxcount.db",
            f"/photo/{DAY}/../../config.yaml",
            f"/photo/{DAY}/..%2F..%2Fconfig.yaml",
            f"/photo/{DAY}%2F..%2F..%2Fboxcount.db",
            "/photo/..%252Fconfig.yaml",
            f"/photo/{DAY}/..\\..\\config.yaml",
            "/photo//etc/passwd",
            "/photo/%2Fetc%2Fpasswd",
            f"/photo/{DAY}/holiday.jpg",            # there, but not a picture of a box
            f"/photo/{DAY}/notes.txt",
            f"/photo/{DAY}/{name}.part",
            f"/photo/{name}",
            f"/photo/2026-12-09/{name}",
            f"/photo/{DAY}/{name.replace('box42', 'box43')}",   # a good name, not there
            f"/photo/{DAY}/",
            f"/photo/{DAY}",
            f"/photo/{where}/",
            f"/photo/{where}%00.txt",
            "/photo/"):
        reply = client.get(path, follow_redirects=True)     # "//" is redirected to "/"
        assert reply.status_code == 404, f"{path} -> {reply.status_code}"
        assert b"secret" not in reply.data, path


def test_dashboard_links_to_the_pictures_and_shows_the_last_box(tmp_path):
    store = new_store(tmp_path, station="Line 3")
    where = store.save(box(number=42))
    counts = CountStore(str(tmp_path / "data"), use_sqlite=True, use_csv=False)
    counts.record(stored_box(TS - 60, 41))
    counts.record(stored_box(TS, 42, where))
    client = web_client(store, recent=counts.recent,
                        stats={"total": 42, "photos": True, "last_photo": where})

    page = client.get("/").get_data(as_text=True)
    assert 'href="/photos"' in page and "pictures of the boxes" in page
    assert "Last packed box" in page and 'id="lastimg"' in page

    stats = client.get("/api/stats").get_json()
    assert stats["photos"] is True and stats["last_photo"] == where
    assert stats["last_photo_caption"] == "Line-3 · Box 42 · 3 pads · 17 s · 2026-12-08 14:31:07"
    assert [row["photo"] for row in stats["recent"]] == [where, None]
    counts.close()

    quiet = web_client(None, stats={"total": 3, "photos": False, "last_photo": None})
    assert "last_photo_caption" not in quiet.get("/api/stats").get_json()


def test_files_page_leaves_the_box_pictures_to_their_own_page(tmp_path):
    data = tmp_path / "data"
    store = new_store(tmp_path)
    where = store.save(box(number=42))
    (data / "setup_box.jpg").write_bytes(b"x" * 10)
    listing = web_client(store, data_dir=data).get("/files").get_data(as_text=True)
    assert "setup_box.jpg" in listing
    assert where.split("/")[1] not in listing
    assert 'href="/photos"' in listing


# -- configuration -------------------------------------------------------------------------

def write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_photo_settings_have_sensible_defaults(tmp_path):
    cfg = load_config(write(tmp_path, ""))
    assert cfg.photos == PhotosConfig(enabled=True, prefer="open", dir="", jpeg_quality=90,
                                      keep_days=0, min_free_mb=500)
    assert cfg.station.name == ""
    assert AppConfig().photos == cfg.photos


def test_the_config_file_that_ships_turns_pictures_on():
    cfg = load_config(ROOT / "config" / "config.yaml")
    assert cfg.photos.enabled is True and cfg.photos.dir == ""
    assert cfg.photos.jpeg_quality == 90 and cfg.photos.keep_days == 0
    assert cfg.photos.min_free_mb == 500 and cfg.photos.prefer == "open"
    assert cfg.station.name == ""
    text = (ROOT / "config" / "config.yaml").read_text()
    assert text.index("\nstation:") < text.index("\nphotos:") < text.index("\npacking:")
    assert "2026-12-08_143107_box42_3pads_17s.jpg" in text       # an example name


@pytest.mark.parametrize("text,name", [
    ("station:\n  name: 3\n", "3"),                 # a bare number
    ("station:\n  name: \"3\"\n", "3"),
    ("station:\n  name: Line 3\n", "Line 3"),
    ("station:\n  name: '  Line 3  '\n", "Line 3"),
    ("station:\n  name: 2.5\n", "2.5"),
    ("station:\n  name:\n", ""),                    # nothing after the colon
    ("station:\n  name: \"\"\n", ""),
])
def test_station_name_is_always_text(tmp_path, text, name):
    assert load_config(write(tmp_path, text)).station.name == name


def test_photo_settings_are_read_from_the_file(tmp_path):
    cfg = load_config(write(tmp_path, "photos:\n  enabled: false\n  dir: /mnt/usb/boxes\n"
                                      "  jpeg_quality: 75\n  keep_days: 30\n  min_free_mb: 0\n"
                                      "  prefer: calm\n"))
    assert cfg.photos == PhotosConfig(enabled=False, prefer="calm", dir="/mnt/usb/boxes",
                                      jpeg_quality=75, keep_days=30, min_free_mb=0)
    assert load_config(write(tmp_path, "photos:\n  dir:\n")).photos.dir == ""
    assert photos.photo_dir(cfg.photos, "data") == Path("/mnt/usb/boxes")
    assert photos.photo_dir(PhotosConfig(), "data") == Path("data") / "photos"
    assert photos.photo_dir(PhotosConfig(dir="~/boxes"), "data") == Path.home() / "boxes"


@pytest.mark.parametrize("text", [
    "photos:\n  jpeg_quality: 0\n",
    "photos:\n  jpeg_quality: 101\n",
    "photos:\n  jpeg_quality: high\n",
    "photos:\n  keep_days: -1\n",
    "photos:\n  keep_days: forever\n",
    "photos:\n  min_free_mb: -5\n",
    "photos:\n  enabled: maybe\n",
    "photos:\n  prefer: nice\n",
    "photos:\n  prefer:\n",
    "photos:\n  dir: [a, b]\n",
    "photos: on\n",
    "station:\n  name: [1, 2]\n",
    "station:\n  name: yes\n",                      # YAML reads this as "true"
    "station:\n  name: " + "x" * 41 + "\n",
])
def test_bad_photo_settings_are_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("text", [
    "photos:\n  jpeg_quality: 1\n", "photos:\n  jpeg_quality: 100\n",
    "photos:\n  keep_days: 0\n", "photos:\n  keep_days: 0.5\n",
    "photos:\n  min_free_mb: 0\n",
])
def test_the_edges_of_what_is_allowed_load(tmp_path, text):
    load_config(write(tmp_path, text))


def test_the_setup_tools_can_still_edit_the_config_file(tmp_path):
    """They rewrite single lines of config.yaml: the new settings must be
    lines they can find, and the result must load."""
    text = (ROOT / "config" / "config.yaml").read_text()
    text, changes = set_values(text, {"photos.enabled": False, "photos.keep_days": 30,
                                      "photos.dir": "/mnt/usb/boxes",
                                      "photos.prefer": "calm",
                                      "station.name": "Line 3"})
    assert len(changes) == 5 and not any("NOT FOUND" in c for c in changes)
    cfg = load_config(write(tmp_path, text))
    assert cfg.photos.enabled is False and cfg.photos.keep_days == 30
    assert cfg.photos.prefer == "calm"
    assert cfg.photos.dir == "/mnt/usb/boxes" and cfg.station.name == "Line 3"
    assert cfg.web.enabled is True and cfg.packing.enabled is True   # not these "enabled"


# -- the tools -------------------------------------------------------------------------------

def config_file(tmp_path, **updates):
    updates = {"output.data_dir": str(tmp_path / "data"), **updates}
    text, _ = set_values((ROOT / "config" / "config.yaml").read_text(), updates)
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_check_says_where_the_pictures_go(tmp_path, capsys):
    from boxcounter.__main__ import main
    args = ["--check", "--source", "some.mp4", "--no-web"]
    assert main(["-c", str(config_file(tmp_path))] + args) == 0
    out = capsys.readouterr().out
    assert (f"  photos   : on -> {tmp_path / 'data' / 'photos'} "
            f"(one picture of every packed box, prefer: open)") in out
    assert not (tmp_path / "data").exists(), "--check must not make anything"

    off = config_file(tmp_path, **{"photos.enabled": False})
    assert main(["-c", str(off)] + args) == 0
    assert "  photos   : off" in capsys.readouterr().out


def test_check_tells_a_setup_for_every_box_size_from_an_older_one(tmp_path, capsys):
    """The settings an older setup saved — a zone around its one box, that
    box's sizes — count pads at the machine too. --check must not call that
    "one setup for every box size": only the new setup, which also saves
    which way the pad runs, measures the station."""
    from boxcounter.__main__ import main
    args = ["--check", "--source", "some.mp4", "--no-web"]
    older = {"station.zone": [0.117, 0.0, 0.845, 0.692],
             "station.outlet_zone": [0.438, 0.537, 0.237, 0.196]}
    assert main(["-c", str(config_file(tmp_path, **older))] + args) == 0
    out = capsys.readouterr().out
    assert "sizes    : the settings of ONE box size" in out
    assert "one setup for every box size" not in out

    new = dict(older, **{"station.zone": [0.0, 0.0, 1.0, 0.733],
                         "station.outlet_toward": [0.556, 0.256]})
    assert main(["-c", str(config_file(tmp_path, **new))] + args) == 0
    out = capsys.readouterr().out
    assert "sizes    : one setup for every box size" in out and "found under it" in out

    # (before any setup there is nothing to say about sizes)
    assert main(["-c", str(config_file(tmp_path))] + args) == 0
    assert "sizes    :" not in capsys.readouterr().out


def test_report_tool_tells_about_the_pictures(tmp_path, capsys, monkeypatch):
    import station_report
    cfg_path = config_file(tmp_path, **{"station.name": "Line 3"})
    data = tmp_path / "data"
    monkeypatch.setattr(sys, "argv", ["station_report.py", "--config", str(cfg_path)])

    assert station_report.main() == 0
    out = capsys.readouterr().out
    assert f"photos  : on (prefer open) -> {data / 'photos'}: no pictures yet" in out
    assert "name    : Line 3" in out
    assert not (data / "photos").exists(), "the report only looks"

    store = PhotoStore(load_config(cfg_path).photos, str(data), "Line 3")
    store.save(box(ts=TS, number=41))
    newest = store.save(box(ts=TS + 30, number=42))
    (data / "boxcounter.log").write_text(
        "2026-12-08 14:31:37 INFO boxcounter.pipeline: BOX #42 — 3 pads, packed in "
        f"17.4 s — picture {newest} (the last moment with no hand over the box)\n"
        "2026-12-08 14:31:38 DEBUG x: noise\n")
    assert station_report.main() == 0
    out = capsys.readouterr().out
    assert (f"photos  : on (prefer open) -> {data / 'photos'}: 2 pictures, "
            f"newest {newest.split('/')[1]}") in out
    assert f"picture {newest} (the last moment" in out and "noise" not in out

    off = config_file(tmp_path, **{"photos.enabled": False})
    monkeypatch.setattr(sys, "argv", ["station_report.py", "--config", str(off)])
    assert station_report.main() == 0
    out = capsys.readouterr().out
    assert "photos  : off (photos: enabled is false)" in out and "still holds 2 pictures" in out


def test_export_tool_has_the_picture_column(tmp_path, capsys, monkeypatch):
    import export_csv
    store = CountStore(str(tmp_path), use_sqlite=True, use_csv=False)
    store.record(stored_box(TS, 1, "2026-12-08/2026-12-08_143107_box1_3pads_11s.jpg"))
    store.record(stored_box(TS + 20, 2, None))
    store.close()
    out = tmp_path / "out.csv"
    monkeypatch.setattr(sys, "argv", ["export_csv.py", "--db", str(tmp_path / "boxcount.db"),
                                      "-o", str(out)])
    assert export_csv.main() == 0
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["box", "timestamp", "date", "time", "pads", "pack_seconds", "photo"]
    assert [r["photo"] for r in rows] == ["2026-12-08/2026-12-08_143107_box1_3pads_11s.jpg", ""]
    assert rows[0]["pads"] == "3" and rows[0]["pack_seconds"] == "11.4"

    # A database the counter has not opened since pictures were added.
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.executescript("""
        CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
            iso TEXT NOT NULL, pieces INTEGER, pack_seconds REAL);
        INSERT INTO events (ts, iso, pieces, pack_seconds)
            VALUES (1.0, '2026-12-01T08:00:00', 4, 9.5);
    """)
    conn.commit()
    conn.close()
    monkeypatch.setattr(sys, "argv", ["export_csv.py", "--db", str(old), "-o", str(out)])
    assert export_csv.main() == 0
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"box": "1", "timestamp": "2026-12-01T08:00:00", "date": "2026-12-01",
                     "time": "08:00:00", "pads": "4", "pack_seconds": "9.5", "photo": ""}]
