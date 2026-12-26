"""Local dark-mode Web UI for orrery3d (``orrery3d studio``), stdlib http.server only."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from orrery3d.export import render_to_file
from orrery3d.observations import mars_observations, observation_table
from orrery3d.presets import PRESET_NAMES, PRESETS
from orrery3d.render import SceneOptions, render_frame

PREVIEW_W, PREVIEW_H = 960, 540

_STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>orrery3d studio — Keplerian Orrery &amp; Eclipse Simulator</title>
<style>
  :root { --bg:#07070b; --panel:#0e0d12; --card:#15131a; --border:#2c261c; --text:#f0e9da;
          --muted:#a1967f; --accent:#d8b36a; --accent2:#f1dca6; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:16px 26px;
           background:var(--panel); border-bottom:1px solid var(--border); }
  .brand { display:flex; align-items:baseline; gap:12px; }
  h1 { margin:0; font-size:19px; letter-spacing:.22em; font-weight:600; color:var(--accent2); }
  .brand small { color:var(--muted); font-size:12px; letter-spacing:.04em; }
  .badge { font-size:12px; color:var(--accent2); background:#1d1810; padding:5px 12px; border-radius:999px;
           border:1px solid #4a3b20; letter-spacing:.04em; }
  main { display:grid; grid-template-columns: 320px 1fr; gap:20px; padding:20px 26px; max-width:1520px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }
  h2 { margin:0 0 10px; font-size:11px; letter-spacing:.16em; color:var(--muted); text-transform:uppercase; font-weight:600; }
  .plist { display:flex; flex-direction:column; gap:6px; margin-bottom:18px; }
  .pbtn { text-align:left; padding:9px 12px; border-radius:9px; border:1px solid var(--border); background:var(--card);
          color:var(--text); cursor:pointer; font-size:13px; display:flex; gap:10px; align-items:center; }
  .pbtn .n { color:var(--accent); font-variant-numeric: tabular-nums; font-size:11px; width:18px; }
  .pbtn:hover { border-color:#5a4a2c; }
  .pbtn.active { border-color:var(--accent); background:#221b10; box-shadow: inset 0 0 0 1px #4a3b20; }
  .control { margin-bottom:13px; }
  .control label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:5px; }
  .control label strong { color:var(--text); font-weight:600; font-variant-numeric: tabular-nums; }
  select, input[type=number] { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border);
           background:var(--card); color:var(--text); font-size:13px; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .check { display:flex; gap:8px; align-items:center; font-size:13px; color:var(--muted); }
  .stage { position:relative; background:#030305; border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .stage img { display:block; width:100%; aspect-ratio:16/9; object-fit:contain; background:#030305; }
  .hud { align-items:center; position:absolute; right:14px; top:12px; display:flex; gap:8px; }
  #marsTools { margin-top:14px; }
  #marsTools nav { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  #marsTools a { color:var(--accent2); font-size:13px; padding:6px; }
  #marsTools p { color:var(--muted); font-size:13px; margin:12px 0 0; }
  .chip { font-size:11px; padding:4px 9px; border-radius:6px; background:rgba(8,7,5,.72); border:1px solid rgba(216,179,106,.35);
          color:var(--accent2); letter-spacing:.06em; }
  .busy { font-size:11px; color:var(--muted); opacity:0; transition:opacity .2s; }
  .busy.on { opacity:1; }
  .transport { display:flex; align-items:center; gap:12px; margin-top:14px; padding:12px 16px; }
  .btn { padding:9px 16px; border-radius:9px; border:1px solid var(--border); background:var(--card); color:var(--text);
         cursor:pointer; font-size:13px; }
  .btn:hover { border-color:#5a4a2c; }
  .btn.primary { background:linear-gradient(180deg,#8a6a2e,#5e471d); border-color:#b08d45; color:#fff; font-weight:600; }
  .btn:disabled { opacity:.5; cursor:progress; }
  .transport input[type=range] { flex:1; }
  .time { font-variant-numeric: tabular-nums; color:var(--muted); font-size:12px; width:90px; }
  .export { margin-top:14px; display:grid; grid-template-columns: 1fr 1fr 1fr 1fr auto; gap:12px; align-items:end; }
  .desc { margin:14px 4px 0; color:var(--muted); font-size:13px; }
  .status { margin-top:8px; font-size:12px; color:var(--accent2); min-height:16px; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } .export { grid-template-columns: 1fr 1fr; } }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
</style>
</head>
<body>
<header>
  <div class="brand"><h1>ORRERY3D</h1><small>studio · Keplerian orrery, retrograde loops &amp; eclipses</small></div>
  <div class="badge">CPU · NumPy + Pillow</div>
</header>
<main>
  <aside class="panel">
    <h2>Presets</h2>
    <div class="plist" id="presets"></div>
    <h2>Camera &amp; motion</h2>
    <div class="control"><label for="tilt">Tilt <strong id="tiltV"></strong></label><input type="range" id="tilt" min="5" max="90" step="1"></div>
    <div class="control"><label for="azimuth">Azimuth <strong id="azV"></strong></label><input type="range" id="azimuth" min="-180" max="180" step="1"></div>
    <div class="control"><label for="speed">Speed <strong id="speedV"></strong></label><input type="range" id="speed" min="0" max="4" step="0.05" value="1"></div>
    <div class="control"><label for="trails">Trails <strong id="trailsV"></strong></label><input type="range" id="trails" min="0" max="2" step="0.05" value="1"></div>
    <div class="control"><label for="days"><span id="epochLabel">Epoch offset</span> <strong id="daysV"></strong></label><input type="range" id="days" min="-180" max="180" step="1" value="0"></div>
    <label class="check"><input type="checkbox" id="labels" checked> Show labels</label>
    <p class="desc" id="desc"></p>
  </aside>
  <section>
    <div class="stage">
      <img id="preview" alt="preview" />
      <div class="hud"><span class="busy" id="busy">rendering…</span><span class="chip" id="chip">inner-solar</span></div>
    </div>
    <div class="panel transport">
      <button class="btn" id="play">▶ Play</button>
      <input type="range" aria-label="Animation time" id="timeline" min="0" max="1000" step="1" value="0">
      <span class="time" id="timeV">0.00 s</span>
    </div>
    <div class="panel" id="marsTools" hidden>
      <h2>Observe Mars from Earth</h2>
      <nav id="events" aria-label="Set the start to a model event"></nav>
      <p>Jump to a model event or compare closest approach and opposition in the full table.
        <a href="/api/mars.csv" download>CSV</a><a href="/api/mars.json" download>JSON</a></p>
    </div>
    <div class="panel export">
      <div class="control"><label for="format">Format</label><select id="format"><option>png</option><option>gif</option><option selected>mp4</option></select></div>
      <div class="control"><label for="resolution">Resolution</label><select id="resolution"><option>640x360</option><option>960x540</option><option selected>1280x720</option><option>1920x1080</option></select></div>
      <div class="control"><label for="duration">Duration (s)</label><input type="number" id="duration" min="1" max="60" step="0.5" value="6"></div>
      <div class="control"><label for="fps">FPS</label><input type="number" id="fps" min="5" max="60" step="1" value="24"></div>
      <button class="btn primary" id="exportBtn">Export</button>
    </div>
    <div class="status" id="status"></div>
  </section>
</main>
<script>
let meta = null, preset = "inner-solar", playing = false, t = 0, timer = null, pending = null, seq = 0;
const $ = (id) => document.getElementById(id);

function isOrbit() {
  return ["inner", "outer"].includes(meta.presets[preset].scene);
}

function currentDays() {
  const p = meta.presets[preset];
  const off = parseFloat($("days").value);
  return isOrbit() ? p.still_days + off : off;
}

function params() {
  const q = new URLSearchParams();
  q.set("preset", preset);
  q.set("tilt", $("tilt").value);
  q.set("azimuth", $("azimuth").value);
  q.set("speed", $("speed").value);
  q.set("trails", $("trails").value);
  q.set("days", currentDays());
  q.set("labels", $("labels").checked ? "1" : "0");
  q.set("t", t);
  q.set("duration", $("duration").value);
  q.set("animate", (playing || t > 0) ? "1" : "0");
  return q;
}

function refresh() {
  seq++;
  $("tiltV").textContent = $("tilt").value + "°";
  $("azV").textContent = $("azimuth").value + "°";
  $("speedV").textContent = parseFloat($("speed").value).toFixed(2) + "×";
  $("trailsV").textContent = parseFloat($("trails").value).toFixed(2);
  $("daysV").textContent = isOrbit() ? $("days").value + " d" : (currentDays() * 100).toFixed(2) + "%";
  $("timeV").textContent = t.toFixed(2) + " s";
  if (pending) clearTimeout(pending);
  pending = setTimeout(loadFrame, playing ? 0 : 80);
}

function loadFrame() {
  const my = ++seq;
  $("busy").classList.add("on");
  const img = new Image();
  img.onload = () => {
    if (my !== seq) return;
    img.id = "preview";
    img.alt = meta.presets[preset].title;
    $("preview").replaceWith(img);
    $("busy").classList.remove("on");
    if (playing) {
      const dur = parseFloat($("duration").value) || 6;
      t = (t + 1 / 12) % dur;
      $("timeline").value = Math.round(t / dur * 1000);
      refresh();
    }
  };
  img.onerror = () => {
    if (my !== seq) return;
    $("busy").classList.remove("on");
    playing = false;
    $("play").textContent = "▶ Play";
    $("status").textContent = "Preview failed. Check duration and scene settings.";
  };
  img.src = "/api/frame?" + params().toString();
}

function resetTime() {
  playing = false;
  $("play").textContent = "▶ Play";
  t = 0;
  $("timeline").value = 0;
}

function selectPreset(name) {
  preset = name;
  const p = meta.presets[name];
  $("tilt").value = p.tilt;
  $("azimuth").value = p.azimuth;
  $("epochLabel").textContent = isOrbit() ? "Epoch offset" : "Start progress";
  Object.assign($("days"), isOrbit() ? {min:-180, max:180, step:1} : {min:0, max:1, step:"any"});
  $("days").value = 0;
  $("marsTools").hidden = p.scene !== "retrograde";
  $("tilt").disabled = $("azimuth").disabled = ["eclipse", "ptolemaic"].includes(p.scene);
  $("trails").disabled = p.scene === "eclipse";
  $("chip").textContent = name;
  $("desc").textContent = p.description;
  document.querySelectorAll(".pbtn").forEach(b => b.classList.toggle("active", b.dataset.name === name));
  resetTime();
  refresh();
}

async function init() {
  meta = await (await fetch("/api/meta")).json();
  const eventNames = {station_1:"Station I", closest_approach:"Closest approach",
                      opposition:"Opposition", station_2:"Station II"};
  for (const event of meta.mars_events) {
    const button = document.createElement("button");
    button.className = "btn";
    button.textContent = eventNames[event.event];
    button.title = "J2000 + " + event.day_j2000.toFixed(2) + " days";
    button.onclick = () => {
      resetTime();
      $("days").value = event.progress;
      refresh();
    };
    $("events").appendChild(button);
  }
  const list = $("presets");
  meta.names.forEach((name, i) => {
    const b = document.createElement("button");
    b.className = "pbtn";
    b.dataset.name = name;
    b.innerHTML = `<span class="n">${String(i + 1).padStart(2, "0")}</span><span>${meta.presets[name].title}</span>`;
    b.onclick = () => selectPreset(name);
    list.appendChild(b);
  });
  ["tilt", "azimuth", "speed", "trails", "labels"].forEach(id => $(id).addEventListener("input", refresh));
  ["days", "duration"].forEach(id => $(id).addEventListener("input", () => {
    resetTime();
    refresh();
  }));
  $("timeline").addEventListener("input", () => {
    const dur = parseFloat($("duration").value) || 6;
    t = parseInt($("timeline").value) / 1000 * dur;
    refresh();
  });
  $("play").onclick = () => {
    playing = !playing;
    $("play").textContent = playing ? "❚❚ Pause" : "▶ Play";
    refresh();
  };
  $("exportBtn").onclick = async () => {
    const btn = $("exportBtn");
    btn.disabled = true;
    $("status").textContent = "Exporting…";
    const [w, h] = $("resolution").value.split("x").map(Number);
    const body = {
      preset, format: $("format").value, width: w, height: h,
      duration: parseFloat($("duration").value), fps: parseFloat($("fps").value),
      tilt: parseFloat($("tilt").value), azimuth: parseFloat($("azimuth").value),
      speed: parseFloat($("speed").value), trails: parseFloat($("trails").value),
      days: currentDays(), labels: $("labels").checked,
    };
    if (body.format === "png") {
      const visibleTime = new URL($("preview").src || location.href).searchParams.get("t");
      body.snapshot_time = playing && visibleTime !== null ? Number(visibleTime) : t;
    }
    try {
      const res = await fetch("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `orrery3d-${preset}.${body.format}`;
      a.click();
      $("status").textContent = `Saved ${a.download}`;
    } catch (e) {
      $("status").textContent = "Export failed: " + e.message;
    }
    btn.disabled = false;
  };
  selectPreset(preset);
}
init();
</script>
</body>
</html>
"""


def _float(q: dict, key: str, default: float | None) -> float | None:
    if key not in q or q[key][0] == "":
        return default
    return float(q[key][0])


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "orrery3d-studio/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quiet by default
        pass

    def _send(self, data: bytes, ctype: str, status: HTTPStatus = HTTPStatus.OK,
              filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if url.path == "/api/meta":
            meta = {
                "names": list(PRESET_NAMES),
                "mars_events": [asdict(row) for row in mars_observations(events_only=True)],
                "presets": {
                    n: {
                        "title": p.title,
                        "description": p.description,
                        "tilt": p.tilt,
                        "azimuth": p.azimuth,
                        "still_days": p.still_days,
                        "scene": p.scene,
                    }
                    for n, p in PRESETS.items()
                },
            }
            self._send(json.dumps(meta).encode(), "application/json")
            return
        if url.path in ("/api/mars.csv", "/api/mars.json"):
            fmt = url.path.rsplit(".", 1)[1]
            ctype = "text/csv; charset=utf-8" if fmt == "csv" else "application/json"
            self._send(observation_table(fmt).encode(), ctype, filename=f"mars.{fmt}")
            return
        if url.path == "/api/frame":
            q = parse_qs(url.query)
            try:
                preset = q.get("preset", ["inner-solar"])[0]
                if preset not in PRESETS:
                    raise ValueError(f"unknown preset {preset!r}")
                animate = q.get("animate", ["0"])[0] == "1"
                opts = SceneOptions(
                    preset=preset,
                    width=PREVIEW_W,
                    height=PREVIEW_H,
                    tilt=_float(q, "tilt", None),
                    azimuth=_float(q, "azimuth", None),
                    trails=_float(q, "trails", 1.0) or 0.0,
                    days=_float(q, "days", None),
                    speed=_float(q, "speed", 1.0) or 0.0,
                    labels=q.get("labels", ["1"])[0] != "0",
                )
                frame = render_frame(opts, t=_float(q, "t", 0.0) or 0.0,
                                     duration=_float(q, "duration", 6.0), still=not animate)
            except (ValueError, TypeError) as exc:
                self._send(str(exc).encode(), "text/plain", HTTPStatus.BAD_REQUEST)
                return
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, "JPEG", quality=90)
            self._send(buf.getvalue(), "image/jpeg")
            return
        self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path != "/api/export":
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            preset = body.get("preset", "inner-solar")
            fmt = body.get("format", "mp4")
            if preset not in PRESETS:
                raise ValueError(f"unknown preset {preset!r}")
            if fmt not in ("png", "gif", "mp4"):
                raise ValueError(f"unknown format {fmt!r}")
            width, height = int(body.get("width", 1280)), int(body.get("height", 720))
            with tempfile.TemporaryDirectory(prefix="orrery3d-studio-") as tmp:
                out = Path(tmp) / f"export.{fmt}"
                render_to_file(
                    out,
                    preset,
                    fmt=fmt,
                    width=width,
                    height=height,
                    duration=float(body.get("duration", 6.0)),
                    fps=float(body.get("fps", 24.0)),
                    tilt=body.get("tilt"),
                    azimuth=body.get("azimuth"),
                    speed=float(body.get("speed", 1.0)),
                    trails=float(body.get("trails", 1.0)),
                    days=body.get("days"),
                    labels=bool(body.get("labels", True)),
                    **({"snapshot_time": body.get("snapshot_time")} if fmt == "png" else {}),
                )
                data = out.read_bytes()
        except (ValueError, TypeError, RuntimeError, json.JSONDecodeError) as exc:
            self._send(str(exc).encode(), "text/plain", HTTPStatus.BAD_REQUEST)
            return
        ctype = {"png": "image/png", "gif": "image/gif", "mp4": "video/mp4"}[fmt]
        self._send(data, ctype, filename=f"orrery3d-{preset}.{fmt}")


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    server = make_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"orrery3d studio: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
