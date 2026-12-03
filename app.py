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

from subtitles import DEFAULT_STYLE, build_ass, build_ass_multi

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
    crop: str = "auto"      # auto | fill | blur | original
    crop_x: float = 50      # % horizontal focus for 'fill' (and 'auto' fallback)
    subtitles: bool = True
    resolution: str = "1080x1920"
    title: str = ""
    intro_text: str = ""        # hook/thumbnail card text shown before the clip, e.g. "POV: ..."
    intro_seconds: float = 1.8  # intro card duration (used only when intro_text is set)
    intro_bg: str = "blur"      # blur = blurred first frame | black = solid dark


class SuggestReq(BaseModel):
    count: int = 5
    min_len: int = 20
    max_len: int = 60
    api_key: str = ""
    provider: str = "zai"       # auto | zai | gemini | openai
    model: str = ""
    base_url: str = ""
    zai_endpoint: str = "standard"   # standard | coding
    target_language: str = ""   # e.g. "en" = titles/descriptions/hashtags in English for an international audience


@app.post("/api/projects/{pid}/suggest")
def suggest_clips(pid: str, req: SuggestReq):
    from analyzer import suggest
    j = load_project(pid)
    if j.get("status") != "ready":
        raise HTTPException(400, "project belum siap")
    return suggest(j["transcript"], j.get("duration", 0), max(1, min(req.count, 20)),
                   req.min_len, req.max_len, j.get("language", "auto"), req.provider,
                   req.api_key, req.model, req.base_url, req.zai_endpoint,
                   req.target_language)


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


class Segment(BaseModel):
    start: float
    end: float


class RenderMultiReq(BaseModel):
    segments: list[Segment]          # in playback order; ranges may be non-contiguous
    style: dict = {}
    crop: str = "auto"      # auto | fill | blur | original
    crop_x: float = 50
    subtitles: bool = True
    resolution: str = "1080x1920"
    title: str = ""
    intro_text: str = ""
    intro_seconds: float = 1.8
    intro_bg: str = "blur"      # blur | black


@app.post("/api/projects/{pid}/render-multi")
def render_multi(pid: str, req: RenderMultiReq):
    """Stitch several manually picked ranges into ONE clip, in the order given."""
    j = load_project(pid)
    if j.get("status") != "ready":
        raise HTTPException(400, "project belum siap")
    if not req.segments:
        raise HTTPException(400, "tambah minimal satu segmen")
    if len(req.segments) > 20:
        raise HTTPException(400, "maksimal 20 segmen per klip gabungan")
    dur_src = j.get("duration") or 0
    total = 0.0
    for s in req.segments:
        if s.end - s.start < 0.5:
            raise HTTPException(400, "setiap segmen minimal 0,5 detik")
        if s.start < 0 or (dur_src and s.end > dur_src + 0.5):
            raise HTTPException(400, "segmen di luar durasi video")
        total += s.end - s.start
    if total < 1:
        raise HTTPException(400, "klip gabungan terlalu pendek")
    cid = uuid.uuid4().hex[:10]
    CLIPS[cid] = {"id": cid, "pid": pid, "status": "queued", "progress": 0,
                  "segments": [{"start": s.start, "end": s.end} for s in req.segments],
                  "title": req.title, "combined": True}
    threading.Thread(target=run_render_multi, args=(cid, pid, req), daemon=True).start()
    return {"id": cid}


def run_render_multi(cid, pid, req: RenderMultiReq):
    c = CLIPS[cid]
    c["status"] = "queued"
    with _render_lock:
        c["status"] = "rendering"
        _do_render_multi(cid, pid, req)


def _has_audio(path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    return bool(out.stdout.strip())


INTRO_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _fps_of(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        num, den = out.stdout.strip().split("/")
        return round(float(num) / float(den), 3) if float(den) else 30.0
    except Exception:
        return 30.0


def _run_ffmpeg(cmd, cwd, logname):
    with open(cwd / logname, "w+", encoding="utf-8", errors="ignore") as lf:
        rc = subprocess.run(cmd, cwd=cwd, stdout=lf, stderr=lf).returncode
        if rc != 0:
            lf.seek(0)
            raise RuntimeError(lf.read()[-600:])


def _add_intro(out_dir: Path, main_file: Path, req, W, H, src_video: Path, frame_time: float):
    """Prepend a hook/thumbnail card (big text over a blurred first frame or a
    dark background) in front of main_file and write the result to out.mp4."""
    import textwrap
    text = (req.intro_text or "").strip()
    seconds = max(0.5, min(5.0, float(req.intro_seconds or 1.8)))
    final = out_dir / "out.mp4"
    if not text:
        shutil.move(str(main_file), str(final))
        return
    fontsize = int(W * 0.088)
    per_line = max(10, int(W * 0.86 / (fontsize * 0.60)))
    wrapped = "\n".join(line for para in text.splitlines() or [text]
                        for line in (textwrap.wrap(para, per_line) or [""]))
    (out_dir / "intro_text.txt").write_text(wrapped, encoding="utf-8")

    audio = _has_audio(main_file)
    fps = _fps_of(main_file)
    frame_ok = False
    if req.intro_bg != "black":
        frame_ok = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", str(max(0.0, frame_time)),
             "-i", str(src_video), "-frames:v", "1", "-q:v", "3", "frame.jpg"],
            cwd=out_dir, capture_output=True).returncode == 0 and (out_dir / "frame.jpg").exists()
    if frame_ok:
        inputs = ["-loop", "1", "-t", str(seconds), "-i", "frame.jpg"]
        bg_filter = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                     f"boxblur=18:4,eq=brightness=-0.30")
    else:
        inputs = ["-f", "lavfi", "-i", f"color=c=0x101014:s={W}x{H}:d={seconds}:r={fps}"]
        bg_filter = "[0:v]null"
    drawtext = (f"drawtext=fontfile={INTRO_FONT}:textfile=intro_text.txt:fontsize={fontsize}:"
                f"fontcolor=white:borderw={max(2, fontsize // 16)}:bordercolor=black:"
                f"line_spacing={fontsize // 4}:x=(w-text_w)/2:y=(h-text_h)/2")
    cmd = ["ffmpeg", "-y", *inputs]
    if audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
    cmd += ["-filter_complex", f"{bg_filter},{drawtext},fps={fps},format=yuv420p[v]",
            "-map", "[v]"]
    if audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "160k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-t", str(seconds), "intro.mp4"]
    _run_ffmpeg(cmd, out_dir, "intro.log")

    if audio:
        fc = ("[0:v]setsar=1[iv];[1:v]setsar=1[mv];"
              "[1:a]aformat=sample_fmts=fltp:channel_layouts=stereo,aresample=44100[ma];"
              "[iv][0:a][mv][ma]concat=n=2:v=1:a=1[v][a]")
        cmd = ["ffmpeg", "-y", "-i", "intro.mp4", "-i", str(main_file),
               "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "out.mp4"]
    else:
        cmd = ["ffmpeg", "-y", "-i", "intro.mp4", "-i", str(main_file),
               "-filter_complex", "[0:v]setsar=1[iv];[1:v]setsar=1[mv];[iv][mv]concat=n=2:v=1:a=0[v]",
               "-map", "[v]",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "out.mp4"]
    _run_ffmpeg(cmd, out_dir, "concat.log")


def _frame_filter(req, W, H, src_label, out_label, uid="", focus=None):
    """The 9:16 framing filter for one input stream (no subtitles, no [v] suffix).

    focus: optional crop_x percent overriding req.crop_x (used by 'auto').
    'auto' uses the fill framing with the given/static focus."""
    px = max(0, min(100, focus if focus is not None else req.crop_x)) / 100
    if req.crop == "blur":
        return (f"{src_label}split[a{uid}][b{uid}];[a{uid}]scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H},boxblur=25:5[bg{uid}];[b{uid}]scale={W}:-2[fg{uid}];"
                f"[bg{uid}][fg{uid}]overlay=(W-w)/2:(H-h)/2{out_label}")
    if req.crop == "original":
        return (f"{src_label}scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black{out_label}")
    return (f"{src_label}scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H}:(iw-{W})*{px}:(ih-{H})/2{out_label}")


def _do_render_multi(cid, pid, req: RenderMultiReq):
    c = CLIPS[cid]
    try:
        j = load_project(pid)
        d = pdir(pid)
        out_dir = d / "clips" / cid
        out_dir.mkdir(parents=True, exist_ok=True)
        W, H = (int(x) for x in req.resolution.split("x"))
        segs = [(s.start, s.end) for s in req.segments]
        total = sum(e - s for s, e in segs)
        words = [w for seg in j["transcript"] for w in seg["words"]]
        # 'auto': split each segment at focus changes (per-sub-segment focus);
        # subtitles are built over the flattened ranges so timing stays aligned.
        part_segs = [(s, e, None) for s, e in segs]
        if req.crop == "auto":
            from autotrack import analyze_focus
            flat = []
            for s, e in segs:
                tl = analyze_focus(d / j["video"], s, e, W, H)
                if tl:
                    flat.extend((a, b, p) for a, b, p in tl)
                else:
                    flat.append((s, e, None))
            if any(p is not None for _, _, p in flat):
                part_segs = flat
        ass = build_ass_multi(words, [(s, e) for s, e, _ in part_segs], req.style, W, H)
        (out_dir / "subs.ass").write_text(ass, encoding="utf-8-sig")

        src = (d / j["video"]).resolve()
        audio = _has_audio(src)
        parts, concat_in = [], ""
        for i, (s, e, foc) in enumerate(part_segs):
            parts.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[raw{i}]")
            parts.append(_frame_filter(req, W, H, f"[raw{i}]", f"[vf{i}]", uid=f"s{i}", focus=foc))
            parts.append(f"[vf{i}]setsar=1[v{i}]")
            concat_in += f"[v{i}]"
            if audio:
                parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")
                concat_in += f"[a{i}]"
        if audio:
            parts.append(f"{concat_in}concat=n={len(part_segs)}:v=1:a=1[vc][ac]")
        else:
            parts.append(f"{concat_in}concat=n={len(part_segs)}:v=1:a=0[vc]")
        if req.subtitles:
            parts.append("[vc]ass=subs.ass[v]")
        else:
            parts.append("[vc]null[v]")
        vf = ";".join(parts)

        cmd = ["ffmpeg", "-y", "-i", str(src), "-filter_complex", vf,
               "-map", "[v]"] + (["-map", "[ac]"] if audio else []) + [
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
               "-progress", "pipe:1", "-nostats", "main.mp4"]
        errf = open(out_dir / "ffmpeg.log", "w+", encoding="utf-8", errors="ignore")
        p = subprocess.Popen(cmd, cwd=out_dir, stdout=subprocess.PIPE, stderr=errf, text=True)
        for line in p.stdout:
            if line.startswith("out_time_us="):
                try:
                    c["progress"] = min(99, round(int(line.split("=")[1]) / 1e6 / total * 100))
                except ValueError:
                    pass
        rc = p.wait()
        errf.seek(0)
        err = errf.read()
        errf.close()
        if rc != 0:
            raise RuntimeError(err[-600:])
        _add_intro(out_dir, out_dir / "main.mp4", req, W, H, src, segs[0][0])
        c.update(status="done", progress=100, file=str(out_dir / "out.mp4"))
    except Exception as e:
        traceback.print_exc()
        c.update(status="error", message=str(e)[:600])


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

        src = (d / j["video"]).resolve()
        dur = req.end - req.start
        audio = _has_audio(src)
        timeline = None
        if req.crop == "auto":
            from autotrack import analyze_focus
            timeline = analyze_focus(src, req.start, req.end, W, H)
        if timeline:
            # Render sub-segments at each focus, concat, then burn the
            # full-range subtitle track once on the joined output.
            parts, concat_in = [], ""
            for i, (s, e, foc) in enumerate(timeline):
                parts.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[raw{i}]")
                parts.append(_frame_filter(req, W, H, f"[raw{i}]", f"[vf{i}]", uid=f"a{i}", focus=foc))
                parts.append(f"[vf{i}]setsar=1[v{i}]")
                concat_in += f"[v{i}]"
                if audio:
                    parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[au{i}]")
                    concat_in += f"[au{i}]"
            if audio:
                parts.append(f"{concat_in}concat=n={len(timeline)}:v=1:a=1[vc][ac]")
            else:
                parts.append(f"{concat_in}concat=n={len(timeline)}:v=1:a=0[vc]")
            parts.append("[vc]ass=subs.ass[v]" if req.subtitles else "[vc]null[v]")
            vf = ";".join(parts)
            cmd = ["ffmpeg", "-y", "-i", str(src),
                   "-filter_complex", vf, "-map", "[v]"] + (["-map", "[ac]"] if audio else []) + [
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                   "-progress", "pipe:1", "-nostats", "main.mp4"]
        else:
            # static path (also the 'auto' fallback when no faces are found)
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
            cmd = ["ffmpeg", "-y", "-ss", str(req.start), "-i", str(src), "-t", str(dur),
                   "-filter_complex", vf, "-map", "[v]", "-map", "0:a?",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                   "-progress", "pipe:1", "-nostats", "main.mp4"]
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
        _add_intro(out_dir, out_dir / "main.mp4", req, W, H, src, req.start)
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
