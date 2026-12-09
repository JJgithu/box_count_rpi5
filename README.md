# box_count_rpi5

Fully **offline** packing-station monitoring on a **Raspberry Pi 5 (2 GB)**
with an **IMX219 camera** looking down at the packing spot. With no internet,
no GPU and no neural network, it counts:

1. **Boxes** — of any size, with one setup,
2. **Pads** (pieces of paper) the packer puts into each box,
3. **Pack time** for each box (set down at the station → gone),

writes one CSV row per box (box, time, pads, pack seconds), and keeps **one
picture of every packed box**, named after its pads and its seconds.

Two counting modes (`counting.mode` in `config/config.yaml`):

| Mode | For | A box is counted when… |
|---|---|---|
| **`station`** (default) | a packing spot in front of a paper machine: the box stops, is filled, then slides on along the rollers or is lifted off — **[docs/STATION.md](docs/STATION.md)** | …it **leaves** the spot (any direction). Pads are counted where they come out of the machine (or per reach into the box). |
| `conveyor` | boxes passing a point without stopping | …it crosses a counting line in the travel direction. |

```
   IMX219 (top view, CSI)  640x480 @ 30 fps, analysed at 320x240
        │
        ▼
  ┌──────────────┐  ┌───────────────────┐  ┌──────────────────────┐
  │ picture of   │─▶│ still + box-sized │─▶│ box at the station:  │
  │ the EMPTY    │  │ + cardboard + in  │  │ pads pulled off the  │
  │ spot (kept   │  │ the zone = a box  │  │ machine -> pads,     │
  │ up to date)  │  │ (hands never are) │  │ leaves -> counted    │
  └──────────────┘  └───────────────────┘  └──────────┬───────────┘
                                                      ▼
                             SQLite + daily CSV · GPIO pulse (PLC)
                             live terminal panel · LAN web dashboard
```

## Why classical CV instead of a neural network?

On a 2 GB Pi 5 there is no NPU and no spare RAM for a detector model — and no
pretrained model knows what *your* boxes look like anyway. With a fixed
top-down camera and a moving belt, adaptive background subtraction is the
textbook solution: it runs at the full 30 fps using ~15 % of one core and
under 150 MB of RAM, works for any box size/color without training data, and
handles open boxes via morphological fusion of the rim fragments. The
detector is a single class (`boxcounter/detector.py`) — if you ever outgrow
it, you can swap in a TFLite/NCNN model without touching tracking or counting.

## Key robustness features

Station mode:

- **Hands are never boxes**: a box must stand perfectly still, be box-sized,
  look like cardboard and sit in the packing zone; a hand or arm is none of
  these for long, and an arm lying across a box is cut off its outline.
- **Only the box being packed**: where pads are counted at the machine, a
  box is one the pad comes out into. A box standing beside it — the next one
  queueing up, or one put aside — is left alone, also while another box is
  being packed (with a gap between them).
- **Direction-free**: a box may arrive and leave either way along the
  rollers. (A big one may also be lifted on and off; a small one that
  stands under the pad should slide in and out sideways, where the camera
  sees it go.)
- **Any box size, one setup**: the setup measures the station, not the box.
  A box wider than the pad shows beside it — also when it is bigger than the
  picture. A box narrower than the pad stands *under* it, where the camera
  cannot see it: it is found each time the pad is pulled out, and seen
  sliding in and out beside the pad.
- **A picture of every packed box**: the last look at the open box after its
  last pad, before the machine pushes the next pad over it — saved as
  `data/photos/<date>/<date>_<time>_box42_3pads_17s.jpg` and shown on the
  dashboard.
- **Pads counted where they come out of the machine**: the stretch of paper
  between the machine and the box is watched. There the pad lies on rollers,
  so paper can be told from no paper by its colour; the paper gone from that
  stretch, or a clearly different pad lying there, is one pad pulled out —
  however it is stuffed into the box, and without any pause between pads.
  The same pad pushed aside, or paper re-arranged in the box, is not a pad.
  (Where the camera cannot see that stretch: per reach into the box.)
- **Explains itself**: the panel says what the camera sees right now, why
  something at the spot is not taken as a box, and what it decided last;
  every decision goes to `data/boxcounter.log`. `--record` saves the raw
  video for exact replays; `tools/station_report.py` and the dashboard's
  `/files` page get it all off the Pi.
- **No light flicker**: exposure is kept to whole mains-flicker periods.

Both modes:

- **Open boxes**: an open box's interior can look like the belt; a large
  morphological close + blob merging fuses the rim into one detection
  (covered by tests).
- **Color subtraction**: cardboard on a gray belt often has almost no
  *brightness* contrast; subtraction runs in color so chroma differences count.
- **No background absorption**: the model only learns while the belt is
  empty, so steady box traffic is never "learned away" (a failure mode our
  end-to-end tests reproduce and guard against).
- **Hysteresis counting**: a box is counted exactly once, only when it crosses
  the line in the travel direction — vibration and bbox jitter can't double-count.
- **Packing insight without extra sensors**: while a box is parked at the
  station, arm reaches into it are detected (band around the box + motion
  inside it) and timed — pieces per box and pack time come from the same
  camera ([docs/PACKING.md](docs/PACKING.md)).
- **Arm-proof counting**: the packer's arm sweeping over the belt can never be
  mistaken for a box (arms stay connected to the frame edge; boxes at the
  line don't).
- **Locked exposure**: auto-exposure is frozen after startup so the image
  stays stable for subtraction.
- **Restart-safe**: totals persist in SQLite; the systemd service auto-restarts.

## Quick start (on the Pi)

```bash
# Raspberry Pi OS Lite has no git preinstalled:
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/JJgithu/box_count_rpi5.git   # public repo: no auth
cd box_count_rpi5
bash scripts/install.sh                      # apt packages + systemd unit
python3 -m boxcounter --check                # verify install and config
python3 tools/station_setup.py               # once per station: empty spot, a BIG box, the outlet
python3 -m boxcounter                        # run; dashboard at http://<pi>:8080
sudo systemctl enable --now boxcounter       # run at every boot
```

Already installed and updating from an older version? See
[docs/STATION.md §1](docs/STATION.md#1-update-the-pi-to-this-version).
(Boxes of every size with one setup, and the picture of every box, are on
the branch `multiple_box_sizes` until merged: `git clone -b
multiple_box_sizes …`, or — in an existing clone — the steps of STATION.md
§1 (`git fetch origin` first, then `git checkout multiple_box_sizes`).)

**Conveyor mode, not counting anything?** The wizard replays the real
detection chain and tells you the exact stage that fails, then sets the
geometry for you:

```bash
python3 tools/wizard.py --diagnose     # where does the chain break?
python3 tools/wizard.py --live         # see what the camera sees, in the terminal
python3 tools/wizard.py --geometry     # learn ROI/line/zone from real boxes
```

No browser or file copying needed — the camera view is drawn as text, so it
works over SSH. Full procedure: [docs/CALIBRATION.md](docs/CALIBRATION.md).

> If the repo is **private**, authenticate first (token / SSH key / gh). For an
> offline target the cleanest route is to **not clone on the Pi at all** — copy
> the code across with `scp`/USB from a machine that already has it. All paths
> (git install, auth, air-gapped apt) are in
> [docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) §4.

## Try it without any hardware

```bash
pip install -r requirements.txt
python3 tools/make_station_video.py --out data/station.mp4 --pads 3 2 4
python3 -m boxcounter --source data/station.mp4 --no-web
python3 -m pytest tests/                     # unit + exact-count end-to-end tests
```

The synthetic station video has a packer resting a hand on the empty rollers
and waving across the view (neither may count), a pad hanging from the
machine, and boxes sliding in and out along the rollers.

## Documentation

| Document | Contents |
|---|---|
| [docs/STATION.md](docs/STATION.md) | **Packing station (default mode)** — update, setup, what the screen says, tuning, recording a clip |
| [docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) | Complete step-by-step deployment walkthrough |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | Conveyor mode: hyper-detailed calibration procedure |
| [docs/RUNNING.md](docs/RUNNING.md) | Day-to-day operation: starting, stopping, logs, reading counts |
| [docs/PACKING.md](docs/PACKING.md) | Pieces-per-box + pack-time monitoring: concept, layout, tuning |
| [docs/HARDWARE_SETUP.md](docs/HARDWARE_SETUP.md) | Mounting height/FoV math, lighting, wiring, GPIO to PLC |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | Every tunable parameter, with symptom → fix tables |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common problems and their causes |

## Repository layout

```
boxcounter/          the application package
  camera.py            Picamera2 / video / USB frame sources
  detector.py          color background subtraction + open-box fusion
  tracker.py           predictive centroid tracker
  station.py           packing-station mode: boxes, pads at the outlet or per reach, pack time
  counter.py           directional line counter with hysteresis (conveyor)
  packing.py           pieces-per-box + pack-time monitor (conveyor)
  pipeline.py          main loop wiring it all together
  storage.py           SQLite + daily CSV persistence
  photos.py            one picture of every packed box: names, saving, clearing out
  gpio_out.py          one pulse per box (PLC / stack light)
  webui.py             offline LAN dashboard with live MJPEG view
  status.py            live terminal panel (totals, averages, last box)
  asciiview.py         camera view as text, for calibrating over SSH
  configedit.py        comment-preserving config writer
config/config.yaml   all tunables, heavily commented
tools/               station_setup + station_report + station_sheet (station mode), wizard (conveyor mode),
                     calibrate, export_csv, capture background, synthetic
                     videos (make_station_video / make_test_video), benchmark
tests/               unit + exact-count end-to-end tests
scripts/, systemd/   installer and boot service
```
