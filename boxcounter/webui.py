"""Offline web dashboard: live count, rate, MJPEG preview, debug mask view,
and the pictures of the packed boxes (/photos).

Served on the local network only — no external assets, no internet needed.
JPEG encoding happens in the web server thread, per connected viewer, so the
counting loop pays nothing when nobody is watching.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

from .config import WebConfig
from .photos import PhotoFolder, parse_photo_name, photo_caption

log = logging.getLogger(__name__)


class SharedState:
    """Thread-safe hand-off point between the pipeline and the web server."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None
        self._stats: dict = {}

    def update(self, frame: Optional[np.ndarray], mask: Optional[np.ndarray],
               stats: dict) -> None:
        with self._lock:
            if frame is not None:
                self._frame = frame
            if mask is not None:
                self._mask = mask
            self._stats = dict(stats)

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def get_mask(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._mask is None else self._mask.copy()

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Box Counter</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #14171c; color: #e8eaed; }
  header { padding: 10px 16px; background: #1d232b; display: flex; align-items: baseline; gap: 16px; }
  h1 { font-size: 18px; margin: 0; }
  #status { color: #9aa4b0; font-size: 13px; }
  main { display: flex; flex-wrap: wrap; gap: 16px; padding: 16px; }
  .card { background: #1d232b; border-radius: 10px; padding: 14px 18px; }
  .big { font-size: 64px; font-weight: 700; line-height: 1.1; }
  .label { color: #9aa4b0; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }
  .metrics { display: flex; gap: 28px; margin-top: 10px; }
  .metric b { font-size: 22px; display: block; }
  img { max-width: 100%; border-radius: 8px; display: block; }
  button { background: #2b3542; color: #e8eaed; border: 0; border-radius: 6px;
           padding: 8px 14px; cursor: pointer; margin-top: 12px; }
  button:hover { background: #38455a; }
  table { border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  td, th { padding: 3px 10px; text-align: left; color: #c4ccd6; }
  th { color: #9aa4b0; font-weight: 500; }
  a { color: #7ab3ef; }
</style>
</head>
<body>
<header><h1>&#128230; Box Counter</h1><span id="status">connecting&hellip;</span></header>
<main>
  <div class="card">
    <div class="label">Total count</div>
    <div class="big" id="total">&ndash;</div>
    <div class="metrics">
      <div class="metric"><span class="label">boxes/min</span><b id="rate">&ndash;</b></div>
      <div class="metric"><span class="label">camera fps</span><b id="fps">&ndash;</b></div>
      <div class="metric"><span class="label">uptime</span><b id="uptime">&ndash;</b></div>
    </div>
    <div id="statenow" style="margin-top:10px;color:#7fd1b9;font-size:14px"></div>
    <div id="notenow" style="margin-top:2px;color:#9aa4b0;font-size:13px"></div>
    <div style="margin-top:8px;font-size:13px"><a href="/snapshot.jpg" style="color:#7fd1b9">snapshot</a> &middot; <a href="/files" style="color:#7fd1b9">files (clips, setup pictures, log)</a> &middot; <a href="/photos" style="color:#7fd1b9">pictures of the boxes</a></div>
    <div id="packcard" style="display:none">
      <div class="label" style="margin-top:16px">Packing</div>
      <div class="metrics">
        <div class="metric"><span class="label">pads total</span><b id="pieces">&ndash;</b></div>
        <div class="metric"><span class="label">last box</span><b id="lastbox">&ndash;</b></div>
        <div class="metric"><span class="label">avg pack</span><b id="avgpack">&ndash;</b></div>
        <div class="metric"><span class="label">avg pads/box</span><b id="avgpcs">&ndash;</b></div>
      </div>
      <div id="packnow" style="margin-top:8px;color:#f0b429;font-size:14px"></div>
    </div>
    <button onclick="resetCount()">Reset count</button>
    <div class="label" style="margin-top:16px">Recent events</div>
    <table id="events"><tr><th>time</th><th>track</th><th>size</th></tr></table>
  </div>
  <div class="card">
    <div class="label">Live view (<a href="#" onclick="return swap()" id="swap">show mask</a>)</div>
    <img id="stream" src="/stream.mjpg" width="640">
  </div>
  <div class="card" id="lastcard" style="display:none">
    <div class="label">Last packed box</div>
    <a id="lastlink" href="/photos"><img id="lastimg" width="480" alt="picture of the last packed box" style="margin-top:8px"></a>
    <div id="lastcap" style="margin-top:8px;font-size:14px"></div>
    <div style="margin-top:4px;font-size:13px"><a href="/photos" style="color:#7fd1b9">all pictures of the boxes</a></div>
  </div>
</main>
<script>
let mask = false;
let lastPhoto = null;      // the picture the "Last packed box" card shows
let lastPhotoGone = false; // ... and whether that file could not be loaded
function swap() {
  mask = !mask;
  document.getElementById('stream').src = mask ? '/mask.mjpg' : '/stream.mjpg';
  document.getElementById('swap').textContent = mask ? 'show camera' : 'show mask';
  return false;
}
function fmtUp(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h + 'h ' + m + 'm';
}
async function tick() {
  try {
    const r = await fetch('/api/stats');
    const s = await r.json();
    document.getElementById('total').textContent = s.total;
    document.getElementById('rate').textContent = s.rate_per_min.toFixed(1);
    document.getElementById('fps').textContent = s.fps.toFixed(1);
    document.getElementById('uptime').textContent = fmtUp(s.uptime_s);
    document.getElementById('status').textContent = 'live';
    document.getElementById('statenow').textContent =
      s.station_state ? 'now: ' + s.station_state : '';
    document.getElementById('notenow').textContent =
      s.station_note ? 'last: ' + s.station_note : '';
    const packing = !!s.packing;
    document.getElementById('packcard').style.display = packing ? '' : 'none';
    if (packing) {
      document.getElementById('pieces').textContent = s.pieces_total ?? 0;
      document.getElementById('lastbox').textContent =
        s.last_pieces != null ? `${s.last_pieces} pads / ${(s.last_pack_s ?? 0).toFixed(1)}s` : '–';
      document.getElementById('avgpack').textContent =
        s.avg_pack_s != null ? s.avg_pack_s.toFixed(1) + 's' : '–';
      document.getElementById('avgpcs').textContent = s.avg_pieces ?? '–';
      document.getElementById('packnow').textContent = (s.packing_now && !s.station_state)
        ? `packing now: ${s.current_pieces} pads, ${s.current_elapsed_s}s` +
          (s.hand_in ? ' — hand in box' : '')
        : '';
    }
    // The picture of the last packed box. It is loaded once per box (when
    // last_photo changes), not on every tick.
    const newest = (s.photos && s.last_photo) || null;
    if (newest !== lastPhoto) {
      lastPhoto = newest;
      lastPhotoGone = false;
      if (lastPhoto) {
        const url = '/photo/' + encodeURI(lastPhoto);
        const img = document.getElementById('lastimg');
        img.onerror = () => { lastPhotoGone = true; };
        img.src = url;
        document.getElementById('lastlink').href = url;
        document.getElementById('lastcap').textContent = s.last_photo_caption || '';
      }
    }
    document.getElementById('lastcard').style.display =
      (lastPhoto && !lastPhotoGone) ? '' : 'none';
    const head = packing
      ? '<tr><th>time</th><th>track</th><th>size</th><th>pads</th><th>pack</th><th></th></tr>'
      : '<tr><th>time</th><th>track</th><th>size</th><th></th></tr>';
    const rows = [head];
    for (const e of s.recent || []) {
      let extra = '';
      if (packing) {
        const bad = s.expected_pieces && e.pieces != null && e.pieces !== s.expected_pieces;
        const pcs = e.pieces != null ? e.pieces : '–';
        const pk = e.pack_seconds != null ? e.pack_seconds.toFixed(1) + 's' : '–';
        extra = `<td${bad ? ' style="color:#e5484d;font-weight:600"' : ''}>${pcs}</td><td>${pk}</td>`;
      }
      // a box that has a picture gets a link to it
      const pic = e.photo ? `<a href="/photo/${encodeURI(e.photo)}">picture</a>` : '';
      rows.push(`<tr><td>${e.time.replace('T',' ')}</td><td>#${e.track_id}</td><td>${e.w}&times;${e.h}</td>${extra}<td>${pic}</td></tr>`);
    }
    document.getElementById('events').innerHTML = rows.join('');
  } catch (err) {
    document.getElementById('status').textContent = 'disconnected';
  }
}
async function resetCount() {
  if (confirm('Reset the running total to zero?'))
    await fetch('/api/reset', {method: 'POST'});
  tick();
}
setInterval(tick, 1000);
tick();
</script>
</body>
</html>
"""


# What the dashboard hands out from the data folder: pictures, recorded
# clips, the decision log, the CSVs.
_SHAREABLE = (".jpg", ".jpeg", ".png", ".mp4", ".txt", ".log", ".csv")

_FILES_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Box counter files</title>
<style>body{font-family:system-ui,sans-serif;background:#0f1419;color:#e6e6e6;
margin:16px} a{color:#7fd1b9} td{padding:4px 12px 4px 0;font-size:14px}
p{color:#9aa4b0;font-size:14px;max-width:60em}</style></head><body>
<h3>Files from this counter</h3>
<p>Tap a file to download it: setup pictures (setup_*.jpg), recorded clips
(recordings/), picture sheets (sheets/), the decision log (boxcounter.log).
<a href="/snapshot.jpg">snapshot.jpg</a> is the camera picture right now,
next to what the counter sees. The pictures of the packed boxes have their
own page: <a href="/photos">pictures of the boxes</a>.
<a href="/">Back to the dashboard</a></p>
<table>%ROWS%</table></body></html>"""

# The pictures of the packed boxes, newest first, this many to a page.
_PHOTOS_PER_PAGE = 48

_PHOTOS_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pictures of the boxes</title>
<style>body{font-family:system-ui,sans-serif;background:#0f1419;color:#e6e6e6;
margin:16px} a{color:#7fd1b9} p{color:#9aa4b0;font-size:14px;max-width:60em}
code{color:#c4ccd6;overflow-wrap:anywhere} .nav{color:#e6e6e6;font-size:15px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
gap:12px}
.pic{display:block;background:#1d232b;border-radius:8px;padding:6px;
color:#c4ccd6;font-size:13px;text-decoration:none}
.pic img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;
background:#000;border-radius:6px;margin-bottom:6px}
.when{white-space:nowrap}</style></head><body>
<h3>Pictures of the packed boxes</h3>
%BODY%
</body></html>"""

_PHOTOS_OFF = """<p>No pictures of the boxes are being taken. To turn them on,
open config/config.yaml, set <code>enabled: true</code> under
<code>photos:</code> (and keep <code>mode: station</code> under
<code>counting:</code> &mdash; pictures are taken in station mode), then
restart the counter: <code>sudo systemctl restart boxcounter</code>.
<a href="/">Back to the dashboard</a></p>"""

_PHOTOS_NONE_YET = """<p>No pictures yet: one appears here for every box that
is counted. <a href="/">Back to the dashboard</a></p>"""


class WebUI:
    def __init__(self, cfg: WebConfig, state: SharedState,
                 reset_cb: Optional[Callable[[], None]] = None,
                 recent_cb: Optional[Callable[[int], list]] = None,
                 data_dir: Optional[str] = None,
                 photos: Optional[PhotoFolder] = None):
        self.cfg = cfg
        self.state = state
        self.reset_cb = reset_cb
        self.recent_cb = recent_cb
        self.data_dir = data_dir
        # The pictures of the packed boxes (the pipeline's PhotoStore), or
        # None when none are taken.
        self.photos = photos
        self._thread: Optional[threading.Thread] = None

    def _mjpeg_generator(self, getter):
        import cv2
        import numpy as np
        boundary = b"--frame\r\n"
        # Placeholder shown before the first frame (camera still starting) or
        # during an outage. Yielding it — rather than silently sleeping — lets
        # werkzeug notice a closed connection and reap the thread instead of
        # leaking one per disconnected viewer.
        placeholder = np.zeros((240, 320, 3), np.uint8)
        cv2.putText(placeholder, "no signal", (90, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        while True:
            img = getter()
            if img is None:
                img = placeholder
            ok, jpg = cv2.imencode(".jpg", img,
                                   [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
            if ok:
                yield (boundary + b"Content-Type: image/jpeg\r\n"
                       + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                       + jpg.tobytes() + b"\r\n")
            time.sleep(0.1)  # ~10 fps per viewer is plenty for monitoring

    def _snapshot(self) -> Optional[bytes]:
        """One JPEG: the camera picture with what the counter drew on it,
        next to what the counter "sees". Easy to save and send."""
        import cv2
        frame, mask = self.state.get_frame(), self.state.get_mask()
        if frame is None:
            return None
        if mask is not None:
            if mask.ndim == 2:
                mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if mask.shape[:2] != frame.shape[:2]:
                mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            frame = cv2.hconcat([frame, mask])
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return jpg.tobytes() if ok else None

    def _file_list(self) -> list:
        """What can be downloaded from the data folder: (path, bytes)."""
        import os
        if not self.data_dir or not os.path.isdir(self.data_dir):
            return []
        # The pictures of the boxes are left out: there can be tens of
        # thousands, and they have their own page (/photos).
        boxes = (os.path.abspath(str(self.photos.dir))
                 if self.photos is not None else None)
        out = []
        for root, dirs, files in os.walk(self.data_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".")
                       and os.path.abspath(os.path.join(root, d)) != boxes]
            for name in files:
                if name.lower().endswith(_SHAREABLE):
                    full = os.path.join(root, name)
                    out.append((os.path.relpath(full, self.data_dir).replace(os.sep, "/"),
                                os.path.getsize(full), os.path.getmtime(full)))
        out.sort(key=lambda f: -f[2])
        return out[:200]

    def _photos_body(self, page: int) -> str:
        """What the /photos page shows: one page of the pictures of the
        packed boxes, newest first, each a link to the full picture."""
        import html
        from urllib.parse import quote
        if self.photos is None:
            return _PHOTOS_OFF
        per = _PHOTOS_PER_PAGE
        total = self.photos.count()
        pages = max(1, -(-total // per))
        page = min(page, pages)             # past the end: show the last page
        # One more than fits on the page: that tells whether there are older ones.
        found = self.photos.recent(per + 1, (page - 1) * per)
        older = len(found) > per
        found = found[:per]
        if not found and page == 1:
            return _PHOTOS_NONE_YET
        nav = [f"Page {page} of {pages}"]
        if page > 1:
            nav.append(f'<a href="/photos?page={page - 1}">&larr; newer</a>')
        if older:
            nav.append(f'<a href="/photos?page={page + 1}">older &rarr;</a>')
        nav.append('<a href="/">back to the dashboard</a>')
        nav_line = '<p class="nav">' + " &middot; ".join(nav) + "</p>"
        tiles = []
        for p in found:
            url = "/photo/" + quote(p["path"])
            # "Box 42 · 3 pads · 17 s · 2026-12-08 14:31:07"; the day and
            # time stay together when the line has to break.
            what, dot, when = photo_caption(p).rpartition(" · ")
            tiles.append(
                f'<a class="pic" href="{url}" title="{html.escape(p["name"])}">'
                f'<img loading="lazy" src="{url}" alt="">{html.escape(what + dot)}'
                f'<span class="when">{html.escape(when)}</span></a>')
        folder = html.escape(str(self.photos.dir.resolve()))
        return (
            f"<p>One picture of every box that was counted, newest first: "
            f"{total} in all. Tap a picture to see it full size. On the Pi "
            f"the files are in <code>{folder}</code>, a folder per day, and "
            f"each file is named after its box: day, time, box number, pads "
            f"and the seconds it took to pack.</p>\n{nav_line}\n"
            + ('<div class="grid">\n' + "\n".join(tiles) + "\n</div>\n" + nav_line
               if tiles else "<p>There are no older pictures.</p>"))

    def _build_app(self):
        from flask import (Flask, Response, abort, jsonify, request,
                           send_from_directory)

        app = Flask(__name__)
        logging.getLogger("werkzeug").setLevel(logging.WARNING)

        @app.route("/")
        def index():
            return _PAGE

        @app.route("/api/stats")
        def stats():
            s = self.state.get_stats()
            if self.recent_cb is not None:
                s["recent"] = self.recent_cb(10)
            # What to write under the picture of the last packed box: read
            # off the picture's file name.
            newest = str(s.get("last_photo") or "").rpartition("/")[2]
            info = parse_photo_name(newest)
            if info is not None:
                s["last_photo_caption"] = photo_caption(info)
            return jsonify(s)

        @app.route("/api/reset", methods=["POST"])
        def reset():
            if self.reset_cb is not None:
                self.reset_cb()
            return jsonify({"ok": True})

        @app.route("/stream.mjpg")
        def stream():
            return Response(self._mjpeg_generator(self.state.get_frame),
                            mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/mask.mjpg")
        def mask():
            return Response(self._mjpeg_generator(self.state.get_mask),
                            mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/snapshot.jpg")
        def snapshot():
            jpg = self._snapshot()
            if jpg is None:
                abort(503)
            return Response(jpg, mimetype="image/jpeg",
                            headers={"Cache-Control": "no-store"})

        @app.route("/files")
        def files():
            rows = "".join(
                f'<tr><td><a href="/files/{path}">{path}</a></td>'
                f'<td style="text-align:right">{size / 1e6:.1f} MB</td>'
                f'<td>{time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))}</td></tr>'
                for path, size, mtime in self._file_list())
            return _FILES_PAGE.replace("%ROWS%", rows or
                                       '<tr><td colspan="3">nothing yet</td></tr>')

        @app.route("/files/<path:name>")
        def file(name):
            if not self.data_dir or not name.lower().endswith(_SHAREABLE):
                abort(404)
            import os
            return send_from_directory(os.path.abspath(self.data_dir), name,
                                       as_attachment=True)

        @app.route("/photos")
        def photos():
            try:
                page = int(request.args.get("page", "1"))
            except ValueError:
                page = 1
            page = min(max(1, page), 100000)
            return _PHOTOS_PAGE.replace("%BODY%", self._photos_body(page))

        @app.route("/photo/<path:name>")
        def photo(name):
            # Only "<day>/<file name>" of a picture of a box that is there:
            # nothing else, in the picture folder or outside it, can be asked
            # for this way.
            if self.photos is None or self.photos.find(name) is None:
                abort(404)
            import os
            # Shown in the browser, not handed over as a download ("save
            # picture as" still offers the file's own name).
            return send_from_directory(os.path.abspath(str(self.photos.dir)),
                                       name, mimetype="image/jpeg", max_age=3600)

        return app

    def start(self) -> None:
        app = self._build_app()

        def serve():
            try:
                app.run(host=self.cfg.host, port=self.cfg.port,
                        threaded=True, use_reloader=False, debug=False)
            except Exception:
                log.exception("Web UI stopped")

        self._thread = threading.Thread(target=serve, name="webui", daemon=True)
        self._thread.start()
        log.info("Web dashboard on http://%s:%d/", self.cfg.host, self.cfg.port)
