# Packing station mode — boxes, pads and pack time at the paper machine

This is the default mode (`counting.mode: station` in `config/config.yaml`).
It is made for a packing station like this one: a roller conveyor in front of
a paper-pad machine (Storopack PAPERplus), the camera on an arm above the
machine looking down at the spot where the box is filled.

```
                      packer
                         ▼
   ║║║║║║║║║║║║║║║║┌────────────┐║║║║║║║║║║║║║║║║
   ║║║║║ box ──▶ ║║│ the box is ││║║║ ──▶ box ║║║║    rollers
   ║║║║║║║║║║║║║║║║│   packed   │║║║║║║║║║║║║║║║║    (either way)
   ║║║║║║║║║║║║║║║║└─────╥╥─────┘║║║║║║║║║║║║║║║║
   ║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║║    ◀ the stretch watched
   ═══════════════════════╬╬═══════════════════════     for pads: paper on
              ┌───────────╨╨───────────┐               rollers and rail
              │     paper machine      │
              └────────────────────────┘
```

That is what the camera sees (it may be turned any way round): the pad
comes out from under the machine's edge, runs across the rail and the
rollers, over the wall of the box and far into the box. From the camera it
covers the middle of a big box — and all of a small one.

**One setup, boxes of every size.** The setup measures the station (where
boxes stand, where the pad comes out), not the box:

- A box **wider than the pad** shows left and right of it. It is seen all the
  time it stands there — also when it is bigger than the picture.
- A box **narrower than the pad** stands *under* the pad, and the camera sees
  next to nothing of it. It shows each time the pad is pulled out, until the
  machine has pushed out the next one: that is when it is found (section 8).

## What it counts, and how

| | How the camera decides |
|---|---|
| **A box** | Something in the **packing zone** that is not the empty rollers, **stands still**, is **box-sized** and looks like **cardboard**. Counted when it **leaves** the spot, either way along the rollers or lifted off. A small box that stands under the pad: cardboard standing still at the spot **while the pad is pulled away** (section 8). |
| **Pads in that box** | **At the machine**: the stretch of paper between the machine and the box is watched. There the pad lies on rollers and rail, so paper can be told from no paper by its colour. The paper gone from that stretch — or a clearly *different* pad lying there — means one pad was pulled out. If the camera cannot see such a stretch: per **reach** into the box (see section 9). |
| **Pack time** | From the moment the box was set down on the spot to the moment it left. |
| **A picture** | One picture of every box as it stood packed, named after its pads and its seconds (section 7). |

What is deliberately ignored:
- **Everything outside the packing zone.** After a setup that found the
  stretch of paper, the zone is the whole box side of the machine, so that
  boxes of every size fit in it — the machine's own side of the picture is
  outside.
- **A box the pad does not come out into.** The box being packed stands in
  the pad's path. One standing beside it — the next box queueing up behind
  it, or one put aside after packing — is not counted where it stands
  (`ignoring an object at the spot: it stands beside the pad's path …`) and
  is not part of the box being packed. It needs a gap to that box, a couple
  of fingers wide: two boxes touching look like one.
- **The packer and people walking by**: not cardboard-coloured, and never
  still for long.
- **Hands and arms**: they do not stand still, they are smaller than a box,
  and an arm lying across a box is cut off its outline, not added to it.
- **The pad lying from the machine into the box**: paper on cardboard
  hardly differs from paper on rollers, so the box shows as two halves left
  and right of it. They are one box.
- For pads counted at the machine: the same pad lying a little differently
  (its end dragged along by a box, lifted into the next box, pushed aside by
  a hand), paper being re-arranged in the box, and the machine pushing out
  the next pad.

---

## 1. Update the Pi to this version

On the Pi:

```bash
cd ~/box_count_rpi5
sudo systemctl stop boxcounter                       # if it runs as a service
cp config/config.yaml ~/config-before-station.yaml   # keep your old settings
git checkout -- config/config.yaml                   # undo local edits so the
git fetch origin                                     #   update can come in
git checkout multiple_box_sizes                      # the branch this version is on
git pull                                             # (its later updates)
python3 -m boxcounter --check
```

`--check` must show a line `photos   : on -> data/photos …` — only this
version prints it. The `git checkout --` line is needed because the setup
tool edits `config/config.yaml` on the Pi and the update changes that file
too; it puts the file back to the one that ships. If you had changed other
settings in it by hand (camera flip, `flicker_hz`, `roi`, GPIO, the web
port), they are in `~/config-before-station.yaml`: make them again in the
new file.

**Then run the setup again** (next section): the settings are measured
afresh, including where the pads come out. The service must be stopped for
that — only one program can use the camera at a time — and is started again
afterwards with `sudo systemctl start boxcounter`. After the setup,
`--check` shows a line `sizes    : one setup for every box size …`.

To go back to the version before:

```bash
git checkout -- config/config.yaml
git checkout main
cp ~/config-before-station.yaml config/config.yaml
```

**Later updates of this branch** (do not run the block at the top a second
time: it would overwrite `~/config-before-station.yaml` and throw the
measured setup away). Keep the measured settings and put them back:

```bash
cd ~/box_count_rpi5
sudo systemctl stop boxcounter
cp config/config.yaml ~/config-station.yaml
git checkout -- config/config.yaml
git pull
cp ~/config-station.yaml config/config.yaml
python3 -m boxcounter --check
sudo systemctl start boxcounter
```

The setup need not be repeated for that.

## 2. Set up — three pictures

```bash
python3 tools/station_setup.py
```

1. It asks you to **clear the spot**: no box on the rollers in front of the
   machine, hands away — and no other box waiting next to the spot, in any
   of the three pictures. Leave the pad lying there as it normally comes
   out of the machine. Press Enter.
2. It asks you to put an **empty box exactly where it stands while it is
   packed**, the **same pad** lying into it the way it does when you pack,
   then step back. Press Enter. **Take a big box for this**, clearly wider
   than the pad, the pad coming out into its middle (cardboard showing on
   both sides of the pad): a box that stands under the pad gives the setup
   nothing to measure (it says so and asks for a bigger one).
3. It asks you to **pull that pad out and put it aside** (not in the box,
   not on the rollers), and let the machine push out the next one. When the
   new pad lies still and your hands are away, press Enter.

From these it finds where boxes stand, and the **stretch of paper between
the machine and the box**: that is where pads are counted. It then says one
of:

- `pads will be counted at the machine: every pad pulled out counts once`
  — good.
- `I cannot see paper between the machine and the box` — the camera does
  not see the pad where it comes out, or the box hides it, or the box
  stands right against the machine. Pads are then counted per reach into
  the box, which is not exact at a station where the pad lies into the
  box. Turn the camera so that it sees the machine's edge, some rollers,
  and the box — and leave a hand's width of rollers between the machine
  and the box (see below).
- `the stretch between machine and box does not show paper in both
  pictures — was the next pad out when you pressed Enter?` — the third
  picture was taken before the machine had pushed out the next pad. Run the
  setup again and wait for the pad in step 3.
- `the paper found lies over the box, not between the machine and the box`
  — what the camera took for the paper is not the stretch between machine
  and box: the box shows on one side of the pad only, or the pad lies at
  the very end of the box, or another box stands right next to it. Put the
  box so that the pad comes out into its middle, cardboard showing on both
  sides of the pad, clear the rollers beside it, and run the setup again.
- `the first picture does not show the pad going on from that stretch
  towards the box` (a note under an otherwise good result) — in step 1 the
  pad did not lie on the rollers where it later lies into the box, so the
  setup could not make sure it found the right paper. If pads are counted
  right afterwards, all is well; if not, run the setup again as it says.
- `the box hardly shows: only N% of the picture` or `I can't see a box` —
  the box stands under the pad. Nothing is saved; do the setup with a big
  box.

It then draws what it found in the terminal (the box as `@#`, the packing
zone as `:.:`) and tells you:

- how much of the picture the box fills,
- whether the whole box is in view (with the stretch of paper found, a box
  that runs out of the picture is fine; without it, turn or raise the camera
  if you can),
- whether the box looks cardboard-coloured to the camera.

If the stretch of paper was **not** found, the settings are those of the box
you showed: only boxes of about that size count, and none that stands under
the pad. The tool says so.

Answer **Y** to save. A backup of the previous config is kept next to it
(`config/config.backup-<date>.yaml`). The pictures are saved in `data/`
(`setup_empty.jpg`, `setup_box.jpg`, `setup_outlet.jpg`, and
`setup_result.jpg` with the box, the packing zone and the watched stretch
— `PAD OUTLET` — drawn on it).

Run the setup again whenever the camera or the machine is moved. **It does
not have to be repeated for other box sizes**: with the stretch found, the
settings it writes are those of the station — boxes are looked for on the
whole box side of the machine (`zone`), a box beside the pad may fill the
picture (`max_box_frac: 0.98`) and must show at least `min_box_frac` of the
picture there (so that a pad lying on the empty rollers is never a box);
anything smaller is found under the pad.

Two things to keep free for every box size:

- **The stretch between the machine and the box** (the rectangle marked
  `PAD` on the dashboard). A box standing on it hides the rollers there, and
  a pad can no longer be told from no pad. Leave a hand's width of rollers
  between the machine and the box.
- **The view to both sides of the pad** (do not narrow `zone` to the spot
  where small boxes are packed): that is where a small box is seen sliding
  in under the pad and out again.

## 3. Run it and watch

```bash
python3 -m boxcounter
```

The panel shows the totals, the last box and the recent boxes. Under them
are two lines that tell you what the camera is doing **right now**:

```
 now: box at the station: 2 pads, 14 s  (hand in box)
 last: reach: 23% of the box changed -> +1 pad
```

| `now:` says | Meaning |
|---|---|
| `learning the empty packing spot — keep it clear` | First second after start: it is taking the picture of the empty spot. |
| `waiting for a box` | Spot empty. |
| `waiting for a box (ignoring what is at the spot: …)` | Something stands there that is not taken as a box, and why: `too small to be a box (7% of the picture, boxes are at least 9%)`, `too big …`, `not cardboard-coloured`, `it reaches in from the picture edge like an arm`. If this shows while a real box stands there, that reason is what to fix (see section 5). |
| `something stopped at the spot — checking (0.4 s)` | A box arrived; it is making sure (well under a second). |
| `box at the station: 2 pads, 14 s` | Packing. `(hand in box)` during a reach. |
| `box under the pad: 1 pad, 6 s` | Packing a small box that stands under the pad. It was found when the pad was pulled out; on the dashboard its outline is marked `UNDER THE PAD`. |
| `ignoring an object at the spot: …` | Something stopped there that is not counted, and why. |

`last:` says what was decided last, for example `a pad was taken from the
machine`, or (per reach) `reach: 3% of the box changed -> no pad`.

On the dashboard picture the watched stretch is drawn as a rectangle:
yellow `PAD` while paper lies on it, red `NO PAD` while it is bare. Pull a
pad out and watch it: it should turn red for a moment and yellow again when
the next pad has come — and the box's pad count goes up by one.

The CSV (one row per box: box number, time, pads, pack seconds, and the
picture of the box) is in `data/events_<date>.csv`. On the day of the update
it continues in `events_<date>_v2.csv`, because of the new picture column.

**Every** box and reach, with the reason for each decision, is also written to
`data/boxcounter.log`:

```bash
tail -n 30 data/boxcounter.log
```

The web dashboard (if the Pi is on your network) shows the same thing on a
phone or PC: `http://<pi-address>:8080` — find the address with
`hostname -I`. The live picture shows the packing zone, the box, its pads and
time, and `HAND` during a reach; the second picture shows what the counter
"sees" (white = box, orange = something new, red = movement).

## 4. Check it against reality

Pack 3–5 boxes while counting the pads yourself, then compare with the
`RECENT BOXES` table. If something is off, the log says exactly what happened
for every reach.

## 5. Tuning — symptom → setting

All in the `station:` section of `config/config.yaml`; restart the counter
after editing.

| Symptom | Change |
|---|---|
| A box is not recognised; `now:` says `… not cardboard-coloured` | `box_color: any` (boxes under the pad are still found by their cardboard colour only) |
| … says `too small to be a box (N% …)` | Nothing to do if it stands under the pad: it is found when the pad is pulled out. If it clearly shows beside the pad: `min_box_frac` → a little below N% |
| … says `too big to be a box` | Run the setup again (it sets `max_box_frac: 0.98`) |
| … says nothing at all (`waiting for a box`) | Run `tools/station_setup.py` again: the camera or the spot has moved |
| A box standing beside the one being packed gets counted, or the two count as one | It should not: only a box in the pad's path is one. Leave a gap between the boxes, and keep the waiting one out of the pad's path. If that cannot be done, narrow `zone` by hand to the spot ([x, y, w, h] as parts of the picture) — at the price of small boxes: they are seen coming and going beside the pad, inside the zone |
| A **small box under the pad** is not counted | Look at `data/boxcounter.log` after packing one. No line `Outlet: a pad was taken` → the box stands on the stretch between machine and box: move it a hand's width away from the machine. That line but no `Box under the pad, seen as the pad was pulled out` → record a clip (section 6) and send the sheet |
| Small boxes are counted twice, or two as one | Record a clip (section 6); meanwhile `boxes_under_pad: false` switches this off (small boxes are then not counted at all) |
| A quick stop (not a real box) gets counted | `min_pack_seconds: 3.0` → higher (a box found under the pad that got a pad counts from 1 second, whatever this says) |
| A box packed in under 3 seconds is not counted (log: `Not counted: something stood at the spot only 2.8 s`) | `min_pack_seconds` → lower (`2.0`) |
| Box recognised late while you are already working on it | `confirm_busy_seconds: 1.2` → `0.8` |
| **Pads at the machine** not counted: the `PAD` / `NO PAD` rectangle on the dashboard (`PAD OUTLET` in `data/setup_result.jpg`) is not on the paper between machine and box | Run the setup again |
| … the rectangle never turns red (`NO PAD`) when a pad is pulled out | The next pad follows at once. Then each pad must lie still for a moment before it is pulled: `outlet_quiet_seconds: 0.4` → `0.25` |
| Pads at the machine counted too high | Record a clip (section 6); meanwhile `pad_method: reach` |
| **Pads per reach** too low: two quick pads become one | `quiet_seconds: 0.5` → `0.4` |
| Pads per reach too high: one pad counts twice | `quiet_seconds` → `0.7` |
| Reaches that add no pad are counted (log shows small %, e.g. 7%) | `pad_min_change: 0.06` → `0.10` |
| Each pad taken is really a fixed bundle of N | `pieces_per_visit: N` |

## 6. Show what the counter saw (to tune it to your station)

When the counts are wrong, the run that went wrong is the most useful thing
there is: it can be replayed through the counter, frame by frame, as often
as needed. Three things, from quick to thorough:

**1. The report** — settings and the last decisions, as text to paste, plus
the setup pictures in one image:

```bash
python3 tools/station_report.py
```

Every box, every pad, and every time something at the spot was *not* taken
as a box (with the reason) is in there. The image is
`data/report/setup.jpg`.

**2. A snapshot** — while the counter runs, open
`http://<pi-address>:8080/snapshot.jpg` on a phone or PC on the same network
(`hostname -I` on the Pi shows the address): the camera picture with what
the counter drew on it, next to what the counter "sees". Save the picture.

**3. A recorded clip** — the real thing. While the counter runs:

```bash
python3 -m boxcounter --record
```

Pack 2–3 boxes as usual (count the pads yourself), then press Ctrl-C. The
clip is saved in `data/recordings/` (about 10 MB per minute, so keep it to
a minute or two) and replays any time with exactly the same counts:

```bash
python3 -m boxcounter --source "$(ls -t data/recordings/*.mp4 | head -1)" --no-web
```

To turn it into pictures (one moment per second, camera picture next to
what the counter sees, and every decision in `data/sheets/decisions.txt`):

```bash
python3 tools/station_sheet.py "$(ls -t data/recordings/*.mp4 | head -1)"
```

**Getting the files off the Pi.** While the counter runs, open
`http://<pi-address>:8080/files` in a browser on the same network and tap
the file: clips, sheets, setup pictures, the log. Or, from a Windows PC
(PowerShell):

```powershell
scp pi@countbox.local:box_count_rpi5/data/recordings/*.mp4 .
```

## 7. A picture of every packed box

With `photos: enabled: true` (the default) the counter keeps **one picture of
every box**, taken as the box stood packed and saved when the box leaves:

```
data/photos/2026-12-08/2026-12-08_143107_box42_3pads_17s.jpg
                       date       time   box   pads  pack seconds
```

Look at them on the dashboard: **pictures of the boxes**
(`http://<pi-address>:8080/photos`), newest first; the last one is also on
the dashboard's front page. The CSV row of each box names its picture.

**Which moment is the picture?** A moment after the last pad went into the
box the machine pushes out the next pad, and that pad lies over the box and
hides most of it. So the counter keeps looking, while the box stands there,
for the moment that shows it best after its last pad:

1. the box at rest with **nothing lying over it** — where the machine leaves
   time for that;
2. otherwise nothing lying over it and only **a hand on its way out** — the
   last look at the open box before the next pad covers it (also when
   something was done in the box once more after it stood at rest: that
   later look shows the box as it left);
3. otherwise the box at rest with the next pad lying over it;
4. otherwise (the box was pushed on the instant its last pad was in) the
   least busy of its last moments — one with nothing lying over the box,
   if there was one.

A picture is never taken once the box itself has begun to move (a box that
was only shoved a little, and stands again, is photographed where it
stands), and one from before hands were at work in the box again is put
aside — it is used only if no better one followed and the box was gone a
moment later (the hands had come to take the box away). If no moment at
all was caught after the last pad — rare — the picture is the newest one
from before: the log then says `from before the last pad went in`, and the
picture shows one pad fewer than its name says.

**A small box under the pad** shows only while the pad is pulled out. Its
picture is taken then, usually with a hand still in it; where the next pad
is back before the hand has left, the picture shows that pad lying over the
box. Things the camera cannot tell there: if the pad is **bunched up
beside the box** first and goes in just as the machine pushes out the next
one — or the box is taken away the moment its pad is in — the picture may
show the box open *before* its last pad went in; and a box that slides out
slowly from under a pad lying still may be on its way already in its
picture.

`data/boxcounter.log` says for every box which it was (`Picture of the box:
…`). If you would rather not have a hand in the picture, at the price of
the next pad lying over the box: `photos: prefer: calm` (a hand resting
perfectly still in the box can still get into it).

A picture is about 100 kB, so a thousand boxes take about 100 MB. Pictures
are on unless `photos: enabled: false` — also with an older `config.yaml`
that has no `photos:` section yet.

Settings (`photos:` in `config/config.yaml`): `enabled`, `prefer`, `dir`
(another folder, for example a USB stick), `jpeg_quality`, `keep_days`
(delete pictures older than this; 0 keeps them all) and `min_free_mb` (when
the card has less free space than this, the oldest pictures are deleted, so
that the card can never fill up). `station: name:` puts the name or number
of the station in front of every picture's name.

## 8. Boxes of every size — and small ones under the pad

There is nothing to set per box size. What decides how a box is found is
whether it shows **beside the pad**:

- **It does** (clearly wider than the pad, up to bigger than the picture):
  it is found within a second of standing still, as before.
- **It does not** (narrower than the pad, or only a little wider, so the pad
  lies over nearly all of it): as long as a pad lies there the camera cannot
  see it. It is found the first time **the pad is pulled out** — cardboard
  standing still at the spot, uncovered by the pad going — and from then on
  taken to stand under the pad. It has left when **a box is seen sliding out
  from under the pad to the side of the picture, or the next one sliding in
  under it from there**, or when its spot shows bare rollers the next time
  the pad is away — and a box a little wider than the pad, which shows on
  both sides of it, when the rollers are back in both places. Its pack
  time starts when it was seen sliding in.
  What does *not* end it: a pad being folded or bunched up beside the box,
  an arm, a box waiting beside the pad or taken away from there — none of
  them comes out from under the pad *and* goes out of the picture at its
  side. (A pad bunched up right at the side edge of the picture, half out
  of view, and then put into the box does look like the next box sliding
  in: bunch it up next to the box.)

What a small box needs:

- **Cardboard colour.** Under the pad a box is told from rollers, hands and
  sleeves by its colour — also with `box_color: any`.
- **A pad pulled out of the machine while it stands there.** A box that
  gets no pad is never uncovered, and not counted. (Where no pad lies there
  when the box comes — a machine that waits for a pedal — it is seen
  standing on the bare rollers, and counted if it gets a pad or stays
  `min_pack_seconds`.)
- **The stretch between machine and box kept free**, and the view to both
  sides of the pad (see section 2).
- **To come and go along the rollers**, sideways from under the pad to the
  side of the picture **in one go**, where the camera sees it move. A small
  box lifted straight off, staying in the pad's path — or pulled out from
  under the pad and left standing beside it for a moment — is noticed only
  when the next pad is pulled and the spot is seen empty (its time then
  ends shortly after it was last seen), or when the next box slides in —
  and if the next box has been set down by hand by then, the two count as
  one.
- **Nothing cardboard- or paper-coloured left lying at the spot.** A pad
  pulled out and laid down there, in the pad's path, looks like a small box
  to the camera.
- The rollers showing for a moment between one pad and the next (as for
  counting pads at all, see section 9).

`boxes_under_pad: false` switches this off.

## 9. Known limits

- **Boxes need a gap.** If the next box is pushed in so closely behind the
  packed one that the spot is never empty for about half a second, the two
  are taken as one box.
- **One box at a time**: the spot packs one box; anything else that stops
  next to it waits until that box has left.
- **A box is one the pad comes out into.** A box standing beside the pad's
  path — waiting its turn, or put aside after packing — is left alone, also
  while another box is being packed. One that reaches into the pad's path,
  one that touches the box being packed, or one that is pushed in together
  with it and comes to rest within about a second of it counts as (part
  of) the box at the station: keep waiting boxes clear of the pad, with a
  gap to the box in front (section 5).
- **Small boxes (under the pad)**: see section 8 for what they need. In
  short — cardboard-coloured, a pad pulled while they stand there, sliding
  in and out sideways in one go, and nothing paper-coloured left lying at
  the spot. Two small boxes swapped by hand under the pad, without a pad
  pulled between, count as one. A box waiting beside the pad and then moved
  under it is found at its first pad: its pack time starts there. Their
  pictures: see the end of section 7.
- **Slow boxes**: a box that takes more than a few seconds to slide in or
  out is still one box, but its pack time is less exact.
- **A box already standing on the spot when the counter starts** becomes part
  of the "empty" picture: it is not counted (the spot is repaired when it is
  taken away; the next boxes count normally).
- **Pads at the machine need the stretch between machine and box in
  view**: the camera must see the pad where it comes out, lying on rollers
  or rail before it reaches the box.
- **Pads at the machine: the rollers must show for a moment** (a fifth of
  a second) between one pad and the next. If the next pad follows without
  any gap, each pad has to lie still for a moment (about a third of a
  second) before it is pulled, so it can be told from the one before.
- **Pads at the machine: kraft-brown paper.** The counter tells paper from
  rollers, rail and machine by its colour. With white paper, use
  `pad_method: reach`.
- **A pad pulled out but not put in the box** (thrown away, put aside)
  still counts for the box standing there.
- **Pads per reach** (`pad_method: reach`, or no stretch in view) is not
  exact where the pad lies into the box: hands and paper over the box never
  go quiet between pads, so several pads count as one.

## 10. Would a different camera help?

Not by itself. The counter works on a picture reduced to 320 pixels wide,
compares it with the empty spot, and needs **colour** (cardboard and kraft
paper against grey rollers and dark clothes) and a **steady** picture far
more than speed or sharpness:

- A monochrome global-shutter camera (OV9281 and the like) would take away
  the colour, and its strengths — no distortion of fast-moving things,
  hundreds of frames per second — do not matter for a box that stands
  still while it is packed.
- What does matter: the camera **must not move** (a shaking arm shifts the
  whole picture), the **whole box with a margin** and the **machine's
  outlet** must be in view, and the light should be even. The counter
  already locks exposure and white balance after start-up and keeps the
  exposure to whole periods of the mains flicker (`camera.flicker_hz`).
- If the box does not fit in the picture from where the camera can be
  mounted, a **wider colour camera** helps (for example the Raspberry Pi
  Camera Module 3 Wide); it needs no change in the software.
