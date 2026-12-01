import json
import shutil
import subprocess
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from subtitles import DEFAULT_STYLE, build_ass

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

app = FastAPI(title="Shorts Clipper")
JOBS: dict[str, dict] = {}   # project id -> state
CLIPS: dict[str, dict] = {}  # clip id -> state
_models: dict = {}
_model_lock = threading.Lock()


def pdir(pid: str) -> Path:
    if not pid.isalnum():
        raise HTTPException(400, "bad id")
    return DATA / pid


def save_meta(pid):
    j = JOBS[pid]
    (pdir(pid) / "meta.json").write_text(
        json.dumps({k: v for k, v in j.items() if k != "transcript"}), encoding="utf-8")


def load_project(pid):
    if pid in JOBS:
        return JOBS[pid]
    d = pdir(pid)
    if not (d / "meta.json").exists():
        raise HTTPException(404, "project not found")
    j = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if (d / "transcript.json").exists():
        j["transcript"] = json.loads((d / "transcript.json").read_text(encoding="utf-8"))
    JOBS[pid] = j
    return j


def get_model(name, force_cpu=False):
    with _model_lock:
        key = (name, force_cpu)
        if key not in _models:
            from faster_whisper import WhisperModel
            try:
                import ctranslate2
                cuda = ctranslate2.get_cuda_device_count() > 0 and not force_cpu
            except Exception:
                cuda = False
            _models[key] = WhisperModel(
                name, device="cuda" if cuda else "cpu",
                compute_type="float16" if cuda else "int8")
        return _models[key]


def duration_of(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def run_project(pid, url, model, language):
    j = JOBS[pid]
    d = pdir(pid)

    def setj(**kw):
        j.update(kw)
        save_meta(pid)

    try:
        if url:
            setj(status="downloading", message="Mengunduh video…", progress=0)
            import yt_dlp

            def hook(h):
                if h["status"] == "downloading":
                    tot = h.get("total_bytes") or h.get("total_bytes_estimate") or 0
                    if tot:
                        j["progress"] = round(h["downloaded_bytes"] / tot * 100)

            opts = {
                "format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
                "merge_output_format": "mp4",
                "outtmpl": str(d / "source.%(ext)s"),
                "progress_hooks": [hook],
                "noplaylist": True,
                "quiet": True,
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            setj(title=info.get("title", "video"))

        src = next(d.glob("source.*"))
        dur = duration_of(src)
        setj(video=src.name, duration=dur, status="transcribing",
             message="Memuat model & transkripsi kata per kata…", progress=0)

        # extract 16k mono audio for whisper
        import numpy as np
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
             "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, dtype=np.float32)
        def transcribe(force_cpu):
            wm = get_model(model, force_cpu)
            segs, info = wm.transcribe(
                audio, language=None if language in ("", "auto") else language,
                word_timestamps=True, vad_filter=True, beam_size=5)
            res = []
            for s in segs:
                words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)}
                         for w in (s.words or []) if w.word.strip()]
                if words:
                    res.append({"s": round(s.start, 3), "e": round(s.end, 3),
                                "text": s.text.strip(), "words": words})
                if dur:
                    j["progress"] = min(99, round(s.end / dur * 100))
            return res, info

        try:
            out, info = transcribe(False)
        except Exception as ge:  # e.g. CUDA libs missing -> fall back to CPU
            print("GPU gagal, pakai CPU:", ge)
            j["progress"] = 0
            out, info = transcribe(True)
        j["transcript"] = out
        (d / "transcript.json").write_text(json.dumps(out), encoding="utf-8")
        setj(status="ready", message="Siap", progress=100, language=info.language)
    except Exception as e:
        traceback.print_exc()
        setj(status="error", message=str(e)[:500])


@app.post("/api/projects")
async def create_project(url: str = Form(""), model: str = Form("small"),
                         language: str = Form("auto"), file: UploadFile | None = File(None)):
    pid = uuid.uuid4().hex[:10]
    d = pdir(pid)
    d.mkdir(parents=True)
    title = url or "video"
    if file is not None and file.filename:
        ext = Path(file.filename).suffix or ".mp4"
        with open(d / f"source{ext}", "wb") as f:
            shutil.copyfileobj(file.file, f)
        title = file.filename
        url = ""
    elif not url.strip():
        raise HTTPException(400, "Isi URL atau upload file")
    JOBS[pid] = {"id": pid, "title": title, "status": "queued", "message": "Antre…", "progress": 0}
    save_meta(pid)
    threading.Thread(target=run_project, args=(pid, url.strip(), model, language), daemon=True).start()
    return {"id": pid}


@app.get("/api/projects/{pid}")
def get_project(pid: str, with_transcript: bool = True):
    j = load_project(pid)
    if not with_transcript:
        return {k: v for k, v in j.items() if k != "transcript"}
    return j


@app.get("/api/projects/{pid}/video")
def project_video(pid: str):
    j = load_project(pid)
    return FileResponse(pdir(pid) / j["video"])


class RenderReq(BaseModel):
    start: float
    end: float
    style: dict = {}
    crop: str = "fill"      # fill | blur | original
    crop_x: float = 50      # % horizontal focus for 'fill'
    subtitles: bool = True
    resolution: str = "1080x1920"
    title: str = ""


class SuggestReq(BaseModel):
    count: int = 5
    min_len: int = 20
    max_len: int = 60
    api_key: str = ""
    provider: str = "zai"       # auto | zai | gemini | openai
    model: str = ""
    base_url: str = ""
    zai_endpoint: str = "standard"   # standard | coding


@app.post("/api/projects/{pid}/suggest")
def suggest_clips(pid: str, req: SuggestReq):
    from analyzer import suggest
    j = load_project(pid)
    if j.get("status") != "ready":
        raise HTTPException(400, "project belum siap")
    return suggest(j["transcript"], j.get("duration", 0), max(1, min(req.count, 20)),
                   req.min_len, req.max_len, j.get("language", "auto"), req.provider,
                   req.api_key, req.model, req.base_url, req.zai_endpoint)


@app.get("/api/ai-status")
def ai_status():
    from analyzer import load_env_key
    f = load_env_key()
    return {"has_key": bool(f), "provider": f[0] if f else None}


_render_lock = threading.Semaphore(1)  # render one clip at a time (CPU heavy)


@app.post("/api/projects/{pid}/render")
def render(pid: str, req: RenderReq):
    j = load_project(pid)
    if j.get("status") != "ready":
        raise HTTPException(400, "project belum siap")
    if req.end - req.start < 1:
        raise HTTPException(400, "klip terlalu pendek")
    cid = uuid.uuid4().hex[:10]
    CLIPS[cid] = {"id": cid, "pid": pid, "status": "queued", "progress": 0,
                  "start": req.start, "end": req.end, "title": req.title}
    threading.Thread(target=run_render, args=(cid, pid, req), daemon=True).start()
    return {"id": cid}


def run_render(cid, pid, req: RenderReq):
    c = CLIPS[cid]
    c["status"] = "queued"
    with _render_lock:
        c["status"] = "rendering"
        _do_render(cid, pid, req)


def _do_render(cid, pid, req: RenderReq):
    c = CLIPS[cid]
    try:
        j = load_project(pid)
        d = pdir(pid)
        out_dir = d / "clips" / cid
        out_dir.mkdir(parents=True, exist_ok=True)
        W, H = (int(x) for x in req.resolution.split("x"))
        words = [w for seg in j["transcript"] for w in seg["words"]]
        ass = build_ass(words, req.start, req.end, req.style, W, H)
        (out_dir / "subs.ass").write_text(ass, encoding="utf-8-sig")

        px = max(0, min(100, req.crop_x)) / 100
        if req.crop == "blur":
            vf = (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,"
                  f"crop={W}:{H},boxblur=25:5[bg];[b]scale={W}:-2[fg];"
                  f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
        elif req.crop == "original":
            vf = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black"
        else:
            vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
                  f"crop={W}:{H}:(iw-{W})*{px}:(ih-{H})/2")
        if req.subtitles:
            vf += ",ass=subs.ass"
        vf += "[v]"

        src = (d / j["video"]).resolve()
        dur = req.end - req.start
        cmd = ["ffmpeg", "-y", "-ss", str(req.start), "-i", str(src), "-t", str(dur),
               "-filter_complex", vf, "-map", "[v]", "-map", "0:a?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
               "-progress", "pipe:1", "-nostats", "out.mp4"]
        errf = open(out_dir / "ffmpeg.log", "w+", encoding="utf-8", errors="ignore")
        p = subprocess.Popen(cmd, cwd=out_dir, stdout=subprocess.PIPE, stderr=errf, text=True)
        for line in p.stdout:
            if line.startswith("out_time_us="):
                try:
                    c["progress"] = min(99, round(int(line.split("=")[1]) / 1e6 / dur * 100))
                except ValueError:
                    pass
        rc = p.wait()
        errf.seek(0)
        err = errf.read()
        errf.close()
        if rc != 0:
            raise RuntimeError(err[-600:])
        c.update(status="done", progress=100, file=str(out_dir / "out.mp4"))
    except Exception as e:
        traceback.print_exc()
        c.update(status="error", message=str(e)[:600])


@app.get("/api/clips/{cid}")
def clip_status(cid: str):
    if cid not in CLIPS:
        raise HTTPException(404)
    return {k: v for k, v in CLIPS[cid].items() if k != "file"}


@app.get("/api/clips/{cid}/file")
def clip_file(cid: str, download: bool = False):
    c = CLIPS.get(cid)
    if not c or c["status"] != "done":
        raise HTTPException(404)
    import re as _re
    name = _re.sub(r"[^\w\- ]", "", c.get("title") or "", flags=_re.UNICODE).strip()[:60] or f"clip_{cid}"
    return FileResponse(c["file"], media_type="video/mp4",
                        filename=f"{name}.mp4" if download else None)


@app.get("/api/default-style")
def default_style():
    return DEFAULT_STYLE


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
