"""
record_app.py - Web local: quay video bằng webcam, cắt đoạn, lưu vào video/

Chạy:
    pip install flask imageio-ffmpeg      # imageio-ffmpeg chỉ cần nếu máy chưa có ffmpeg
    python record_app.py
Rồi mở http://localhost:5050 trên trình duyệt (Chrome/Edge).

Luồng: Quay -> (Tạm dừng / Tiếp tục) -> Dừng -> kéo thanh Start/End để chọn đoạn -> "Lưu đoạn này".
Mỗi lần lưu ra 1 file: video/YYYYMMDD_HHMMSS_N.mp4 (N tăng dần cho các đoạn
cắt từ cùng một lần quay). Video được lật gương (mirror) giống khung xem trước, tắt tiếng, 30 fps, H.264.
"""
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "video"
TMP_DIR = ROOT / ".record_tmp"
PORT = 5050
FPS = 30

VIDEO_DIR.mkdir(exist_ok=True)
shutil.rmtree(TMP_DIR, ignore_errors=True)  # dọn file tạm của lần chạy trước
TMP_DIR.mkdir(exist_ok=True)


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit(
            "Không tìm thấy ffmpeg. Cài bằng: sudo apt install ffmpeg "
            "hoặc: pip install imageio-ffmpeg"
        )


FFMPEG = find_ffmpeg()
SESSIONS: dict[str, str] = {}  # session id -> tên gốc (YYYYMMDD_HHMMSS)

app = Flask(__name__)


def run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg lỗi")


@app.get("/")
def index():
    return Response(HTML, mimetype="text/html")


@app.post("/upload")
def upload():
    """Nhận video thô từ trình duyệt (webm/mp4), chuyển sang mp4 chuẩn để xem và cắt."""
    data = request.get_data()
    if not data:
        return jsonify(error="Không nhận được dữ liệu video"), 400
    ext = "mp4" if "mp4" in (request.content_type or "") else "webm"
    sid = uuid.uuid4().hex[:8]
    raw = TMP_DIR / f"{sid}_raw.{ext}"
    out = TMP_DIR / f"{sid}.mp4"
    raw.write_bytes(data)
    try:
        run_ffmpeg([
            "-i", str(raw),
            "-vf", f"hflip,fps={FPS}",  # hflip: lật gương, giống khung xem trước
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
            str(out),
        ])
    except Exception as e:
        return jsonify(error=str(e)), 500
    finally:
        raw.unlink(missing_ok=True)
    SESSIONS[sid] = datetime.now().strftime("%Y%m%d_%H%M%S")
    return jsonify(id=sid, url=f"/media/{sid}.mp4")


@app.get("/media/<name>")
def media(name: str):
    resp = send_from_directory(TMP_DIR, name, conditional=True)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/clip")
def clip():
    """Cắt đoạn [start, end] giây và lưu vào video/."""
    body = request.get_json(force=True)
    sid = body.get("id")
    if sid not in SESSIONS:
        return jsonify(error="Phiên quay không tồn tại, hãy quay lại"), 404
    try:
        start = float(body["start"])
        end = float(body["end"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="start/end không hợp lệ"), 400
    if start < 0 or end - start < 0.1:
        return jsonify(error="Đoạn cắt phải dài ít nhất 0.1 giây"), 400

    base = SESSIONS[sid]
    n = 1
    while (VIDEO_DIR / f"{base}_{n}.mp4").exists():
        n += 1
    dest = VIDEO_DIR / f"{base}_{n}.mp4"
    try:
        run_ffmpeg([
            "-ss", f"{start:.3f}", "-i", str(TMP_DIR / f"{sid}.mp4"),
            "-t", f"{end - start:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
            str(dest),
        ])
    except Exception as e:
        return jsonify(error=str(e)), 500
    return jsonify(file=f"video/{dest.name}")


HTML = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quay video cử chỉ</title>
<style>
  :root { color-scheme: light dark; --bg:#f6f6f4; --fg:#1d1d1b; --muted:#6b6b66; --card:#fff; --line:#d9d9d4; --acc:#1f6feb; --rec:#d62839; }
  @media (prefers-color-scheme: dark) { :root { --bg:#161616; --fg:#ececea; --muted:#9a9a94; --card:#202020; --line:#383836; --acc:#5b9dff; --rec:#ff5468; } }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, sans-serif; background:var(--bg); color:var(--fg); }
  main { max-width:820px; margin:0 auto; padding:24px 16px 48px; }
  h1 { font-size:20px; margin:0 0 16px; }
  section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin-bottom:16px; }
  video { width:100%; max-height:60vh; background:#000; border-radius:6px; display:block; }
  #live { transform: scaleX(-1); } /* xem trước lật gương, video lưu cũng được lật gương (hflip ở server) */
  .stage { position:relative; }
  .timer { position:absolute; top:10px; left:10px; padding:2px 10px; border-radius:999px; background:rgba(0,0,0,.65); color:#fff; font-variant-numeric:tabular-nums; }
  .timer.on::before { content:"●"; color:var(--rec); margin-right:6px; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:12px; }
  button, select { font:inherit; padding:8px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }
  button:hover:not(:disabled) { border-color:var(--acc); }
  button:disabled { opacity:.45; cursor:not-allowed; }
  button.primary { background:var(--acc); border-color:var(--acc); color:#fff; }
  button.rec { background:var(--rec); border-color:var(--rec); color:#fff; }
  button:focus-visible, select:focus-visible, input:focus-visible { outline:2px solid var(--acc); outline-offset:2px; }
  .trim { margin-top:14px; display:grid; grid-template-columns:56px 1fr 90px; gap:8px 10px; align-items:center; }
  .trim input[type=range] { width:100%; }
  .trim output { font-variant-numeric:tabular-nums; text-align:right; }
  .muted { color:var(--muted); }
  #status { min-height:1.5em; margin-top:10px; }
  #status.err { color:var(--rec); }
  ul { margin:8px 0 0; padding-left:20px; }
</style>
</head>
<body>
<main>
  <h1>Quay video cử chỉ</h1>

  <section id="recBox">
    <div class="row" style="margin-top:0"><label for="cam" class="muted">Camera</label><select id="cam"></select></div>
    <div class="stage" style="margin-top:12px">
      <video id="live" autoplay muted playsinline></video>
      <div id="timer" class="timer">0:00</div>
    </div>
    <div class="row">
      <button id="btnRec" class="rec">Quay</button>
      <button id="btnPause" disabled>Tạm dừng</button>
      <button id="btnStop" disabled>Dừng</button>
    </div>
  </section>

  <section id="editBox" hidden>
    <video id="player" controls playsinline></video>
    <div class="trim">
      <label for="s">Start</label><input id="s" type="range" min="0" max="1" step="0.01" value="0"><output id="sOut">0:00.00</output>
      <label for="e">End</label><input id="e" type="range" min="0" max="1" step="0.01" value="1"><output id="eOut">0:00.00</output>
    </div>
    <div class="row">
      <button id="btnSetS">Start = vị trí hiện tại</button>
      <button id="btnSetE">End = vị trí hiện tại</button>
      <button id="btnPrev">Xem thử đoạn</button>
    </div>
    <div class="row">
      <button id="btnSave" class="primary">Lưu đoạn này</button>
      <button id="btnNew">Quay video mới</button>
      <span class="muted" id="lenOut"></span>
    </div>
    <div id="saved"></div>
  </section>

  <div id="status" class="muted" role="status"></div>
</main>

<script>
const $ = id => document.getElementById(id);
let stream, recorder, chunks = [], t0 = 0, elapsed = 0, paused = false, tick, sid = null, dur = 0, previewing = false;

const fmt = t => { const m = Math.floor(t / 60), s = (t - m * 60).toFixed(2).padStart(5, "0"); return m + ":" + s; };
const status = (msg, err = false) => { $("status").textContent = msg; $("status").className = err ? "err" : "muted"; };

async function openCam(deviceId) {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  $("live").srcObject = stream;
}

async function init() {
  try {
    await openCam();
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
    const cur = stream.getVideoTracks()[0].getSettings().deviceId;
    $("cam").innerHTML = cams.map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === cur ? "selected" : ""}>${c.label || "Camera " + (i + 1)}</option>`).join("");
  } catch (e) {
    status("Không mở được camera: " + e.message + ". Hãy cho phép truy cập camera trong trình duyệt.", true);
    $("btnRec").disabled = true;
  }
}
$("cam").onchange = e => openCam(e.target.value).catch(err => status(err.message, true));

$("btnRec").onclick = () => {
  chunks = [];
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find(m => MediaRecorder.isTypeSupported(m));
  recorder = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 6000000 } : {});
  recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  recorder.onstop = onStopped;
  recorder.start(1000);
  elapsed = 0; paused = false; t0 = Date.now();
  $("timer").classList.add("on");
  tick = setInterval(() => {
    const s = Math.floor((elapsed + (paused ? 0 : Date.now() - t0)) / 1000);
    $("timer").textContent = Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
  }, 250);
  $("btnRec").disabled = true; $("btnStop").disabled = false; $("btnPause").disabled = false; $("cam").disabled = true;
  $("btnPause").textContent = "Tạm dừng";
  status("Đang quay...");
};
$("btnPause").onclick = () => {
  if (!paused) {
    recorder.pause(); paused = true; elapsed += Date.now() - t0;
    $("timer").classList.remove("on");
    $("btnPause").textContent = "Tiếp tục";
    status("Đang tạm dừng. Bấm Tiếp tục để quay tiếp, hoặc Dừng để kết thúc.");
  } else {
    recorder.resume(); paused = false; t0 = Date.now();
    $("timer").classList.add("on");
    $("btnPause").textContent = "Tạm dừng";
    status("Đang quay...");
  }
};
$("btnStop").onclick = () => { recorder.stop(); };

async function onStopped() {
  clearInterval(tick);
  $("timer").classList.remove("on"); $("timer").textContent = "0:00";
  $("btnStop").disabled = true; $("btnPause").disabled = true; $("btnPause").textContent = "Tạm dừng"; paused = false;
  $("btnRec").disabled = false; $("cam").disabled = false;
  const blob = new Blob(chunks, { type: recorder.mimeType });
  status("Đang xử lý video...");
  try {
    const res = await fetch("/upload", { method: "POST", headers: { "Content-Type": blob.type }, body: blob });
    const j = await res.json();
    if (!res.ok) throw new Error(j.error || "Upload lỗi");
    sid = j.id;
    $("saved").innerHTML = "";
    $("player").src = j.url;
    $("editBox").hidden = false;
    $("player").onloadedmetadata = setupTrim;
    status("");
  } catch (e) { status("Lỗi: " + e.message, true); }
}

function setupTrim() {
  dur = $("player").duration;
  for (const id of ["s", "e"]) $(id).max = dur;
  $("s").value = 0; $("e").value = dur;
  updateTrim();
}
function updateTrim() {
  $("sOut").textContent = fmt(+$("s").value);
  $("eOut").textContent = fmt(+$("e").value);
  $("lenOut").textContent = "Đoạn dài " + (+$("e").value - +$("s").value).toFixed(2) + "s";
}
$("s").oninput = () => { if (+$("s").value > +$("e").value - 0.1) $("s").value = Math.max(0, +$("e").value - 0.1); $("player").currentTime = +$("s").value; previewing = false; updateTrim(); };
$("e").oninput = () => { if (+$("e").value < +$("s").value + 0.1) $("e").value = Math.min(dur, +$("s").value + 0.1); $("player").currentTime = +$("e").value; previewing = false; updateTrim(); };
$("btnSetS").onclick = () => { $("s").value = Math.min($("player").currentTime, +$("e").value - 0.1); updateTrim(); };
$("btnSetE").onclick = () => { $("e").value = Math.max($("player").currentTime, +$("s").value + 0.1); updateTrim(); };
$("btnPrev").onclick = () => { previewing = true; $("player").currentTime = +$("s").value; $("player").play(); };
$("player").ontimeupdate = () => { if (previewing && $("player").currentTime >= +$("e").value) { $("player").pause(); previewing = false; } };

$("btnSave").onclick = async () => {
  $("btnSave").disabled = true; status("Đang lưu...");
  try {
    const res = await fetch("/clip", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: sid, start: +$("s").value, end: +$("e").value }) });
    const j = await res.json();
    if (!res.ok) throw new Error(j.error || "Lưu lỗi");
    let ul = $("saved").querySelector("ul");
    if (!ul) { $("saved").innerHTML = '<p class="muted" style="margin:12px 0 0">Đã lưu:</p><ul></ul>'; ul = $("saved").querySelector("ul"); }
    ul.insertAdjacentHTML("beforeend", `<li>${j.file}</li>`);
    status("Đã lưu " + j.file);
  } catch (e) { status("Lỗi: " + e.message, true); }
  $("btnSave").disabled = false;
};
$("btnNew").onclick = () => { $("player").pause(); $("editBox").hidden = true; status(""); window.scrollTo(0, 0); };

init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(f"Mở http://localhost:{PORT}  (lưu video vào {VIDEO_DIR})")
    app.run(host="127.0.0.1", port=PORT, debug=False)