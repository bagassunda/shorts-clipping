"""Auto speaker-tracking focus for 9:16 'fill' renders.

Samples frames from a source range, finds faces (YuNet via OpenCV), tracks
them across samples and scores each track per second by how much its mouth
keeps changing (people move while they talk, so upper-body motion backs that
up) — the speaking face scores highest. The winning track per window becomes
the camera focus.

Returns camera keyframes [(source_time, crop_x_percent), ...]: the crop moves
linearly between consecutive keyframes and eases onto a new focus when the
speaker changes. crop_x_percent uses the same semantics as the static render
(0-100 = fraction of the available horizontal crop offset).

Any failure (no model, no faces, unreadable video) returns None so callers can
fall back to the existing static crop_x behaviour. Never raises.
"""

import hashlib
import math
import subprocess
import traceback
import urllib.request
from pathlib import Path

SAMPLE_FPS = 10.0          # frames sampled per second of source video
ANALYSIS_WIDTH = 640       # frames are downscaled to this width for detection
WIDE_WIDTH = 1280          # higher-resolution look for wide shots (tiny faces)
MIN_COVERAGE = 0.5         # fraction of samples with a face before the whole clip is re-read wide
LOOKBACK = 20.0            # seconds before the clip that are read too, to learn each face's rest level
MIN_GAP = 8                # samples without a face before that stretch is re-read wide
GAP_PAD = 3                # samples of context on each side of such a stretch
MAX_RETRY = 600            # sample budget for wide re-reads (60 s of video)

WINDOW = 1.0               # decision window, seconds
MIN_PRESENCE = 0.3         # a face must be seen in this fraction of a window to be eligible
MIN_SPEAK = 0.35           # window score a challenger needs before it can take the focus
SWITCH_RATIO = 1.4         # ... and it must beat the current focus by this factor
IDLE = 0.12                # ... unless the current focus has dropped below this score
MIN_RUN = 2                # a new focus must win this many windows (switch is backdated)
MAX_MISS = 1               # ... and may lose this many windows in between
MIN_HOLD = 2               # windows a focus is kept before a challenger may replace it
PAN = 0.6                  # seconds the camera takes to move to a new focus
JUMP = 0.1                 # ... unless the source itself cuts, then it is near-instant

MOUTH_WEIGHT = 2.0        # ... against 1 for upper-body motion, when the face is big enough to show it
LIP_NOISE, LIP_RANGE = 0.04, 0.10         # mouth change: rest level, and what counts as clear speech
BODY_NOISE, BODY_RANGE = 0.012, 0.035     # same for upper-body motion
MOUTH_MIN_FACE, MOUTH_FULL_FACE = 28.0, 50.0   # face width (px at ANALYSIS_WIDTH) where the mouth signal becomes useful
BODY_MIN_VIS = 0.35        # fraction of the torso area that must be inside the frame
CUT_DIFF = 30.0            # mean frame difference (0-255) between samples that always means a cut
CUT_MIN, CUT_RATIO = 8.0, 4.0          # ... or clearly above the recent level in a shot that also changed tone
CUT_TONE = 0.04            # histogram distance that goes with CUT_MIN
CUT_HIST = 0.3             # histogram distance between samples that alone means a cut (dark scenes)
MOTION_DIFF = 0.02         # mean frame difference (0-1) above which body motion is just camera motion
CAMERA_HZ = 30             # resolution of the camera path before it is simplified
KEY_TOL = 0.25             # crop_x percent the simplified path may deviate

MODEL_DIR = Path(__file__).resolve().parent / "data" / "models"
_YUNET = "face_detection_yunet_2023mar.onnx"       # Apache-2.0, github.com/opencv/opencv_zoo
_YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
              "models/face_detection_yunet/" + _YUNET)
_YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
_detectors = {}
_model_problem = None      # None = not tried yet, "" = usable, else a short reason


def detector_status():
    """'' when face detection is usable, else a short reason why it is not."""
    global _model_problem
    if _model_problem is None:
        _model_problem = _fetch_model()
    return _model_problem


def _fetch_model():
    path = MODEL_DIR / _YUNET
    try:
        if not path.exists():
            data = urllib.request.urlopen(_YUNET_URL, timeout=30).read()
            if hashlib.sha256(data).hexdigest() != _YUNET_SHA256:
                return "model wajah gagal diunduh"
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        return ""
    except Exception:
        return "model wajah belum terunduh (butuh internet sekali)"


def _crop_pct_for_center(fx_frac, src_w, src_h, out_w, out_h):
    """crop_x percent that centres the crop window on fx_frac of the width."""
    if src_w <= 0 or src_h <= 0:
        return 50.0
    scaled_w = src_w * (out_h / src_h)
    travel = scaled_w - out_w
    if travel <= 0:
        return 50.0
    offset = fx_frac * scaled_w - out_w / 2
    return max(0.0, min(100.0, offset / travel * 100.0))


def analyze_focus(src_path, start, end, out_w, out_h, debug=None):
    """Camera keyframes [(time, crop_x_percent)] for [start, end] of src_path, or None."""
    try:
        return _analyze(str(src_path), float(start), float(end), int(out_w), int(out_h), debug)
    except Exception:
        traceback.print_exc()      # the caller falls back to a static crop; say why
        return None


def _analyze(src, start, end, out_w, out_h, debug):
    dur = end - start
    if dur < 1.0 or detector_status():
        return None
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    src_w, src_h = _probe(src)
    if src_w <= 0 or src_h <= 0:
        return None

    back = min(LOOKBACK, start)          # the shot before the clip too: who rests there, who talks
    t0, i0 = start - back, int(round(back * SAMPLE_FPS))     # i0 = first sample of the clip itself
    scan = _track(cv2, np, src, t0, dur + back, src_w, src_h, ANALYSIS_WIDTH)
    wide = _coverage(scan, i0) < MIN_COVERAGE
    if wide:
        # tiny faces everywhere (wide shot): read the whole range at the higher resolution
        retry = _track(cv2, np, src, t0, dur + back, src_w, src_h, WIDE_WIDTH)
        if _coverage(retry, i0) > _coverage(scan, i0):
            scan = retry
        else:
            wide = False
    if not wide:
        # only the clip itself gets the high-resolution re-read of its face-less stretches
        scan["covered"] |= set(range(min(i0, scan["n_samples"])))
        _fill_gaps(cv2, np, src, t0, src_w, src_h, scan)
    res = _finish(np, scan, start, dur, src_w, src_h, out_w, out_h, i0)
    if debug is not None:
        debug.update(res)
    return res["keys"]


def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    w, h = out.stdout.strip().split(",")[:2]
    return int(w), int(h)


def _detector(cv2, w, h):
    if (w, h) not in _detectors:
        _detectors[(w, h)] = cv2.FaceDetectorYN.create(
            str(MODEL_DIR / _YUNET), "", (w, h), score_threshold=0.6, nms_threshold=0.3, top_k=5000)
    return _detectors[(w, h)]


def _frames(src, start, dur, w, h, np):
    """Yield BGR frames of size (w, h), sampled every 1/SAMPLE_FPS s from start."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{dur:.3f}",
           "-vf", f"fps={SAMPLE_FPS},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                  f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        if p.poll() is None:
            p.kill()
        p.wait()


def _clip(x):
    return max(0.0, min(1.0, x))


def _rect(gray, x0, y0, x1, y1):
    """Clip a float rectangle to the frame: (int x0, y0, x1, y1, visible fraction)."""
    h, w = gray.shape
    cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), float(min(w, x1)), float(min(h, y1))
    vis = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0) / ((x1 - x0) * (y1 - y0))
    x0, y0 = int(cx0), int(cy0)
    return x0, y0, max(x0 + 1, int(cx1)), max(y0 + 1, int(cy1)), vis


def _patch(cv2, np, gray, x0, y0, x1, y1, pw, ph):
    """Zero-mean / unit-variance grayscale patch plus its contrast (std).
    None when the centre of the rectangle lies outside the frame."""
    h, w = gray.shape
    if not (0 <= (x0 + x1) / 2.0 < w and 0 <= (y0 + y1) / 2.0 < h):
        return None, 0.0
    x0, y0, x1, y1, _ = _rect(gray, x0, y0, x1, y1)
    p = cv2.resize(gray[y0:y1, x0:x1], (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    std = float(p.std())
    return (p - float(p.mean())) / (std + 1.0), std


def _body(cv2, np, gray, x0, y0, x1, y1):
    """Dark-to-light (0..1) patch of the torso under a face, None when too
    little of it is inside the frame (close-ups)."""
    x0, y0, x1, y1, vis = _rect(gray, x0, y0, x1, y1)
    if vis < BODY_MIN_VIS:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (24, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _tone_diff(np, a, b):
    """Bhattacharyya distance between two 32-bin grey histograms."""
    return math.sqrt(max(0.0, 1.0 - float(np.sqrt(a * b).sum())))


class _Face:
    __slots__ = ("cx", "cy", "bw", "bh", "fx", "area", "mouth", "mstd", "thumb", "body")

    def __init__(self, cx, cy, bw, bh, fx, area, mouth, mstd, thumb, body):
        self.cx, self.cy, self.bw, self.bh = cx, cy, bw, bh       # analysis px
        self.fx, self.area = fx, area                             # fraction of the source width, source px^2
        self.mouth, self.mstd, self.thumb, self.body = mouth, mstd, thumb, body


class _Track:
    def __init__(self, n, f, k6, aw):
        self.cx, self.cy, self.bw, self.bh = f.cx, f.cy, f.bw, f.bh
        self.bw6 = f.bw * k6          # face width as it would be at ANALYSIS_WIDTH
        self.aw = aw                  # analysis width of the pass that made this track
        self.mouth, self.mstd, self.thumb, self.body = f.mouth, f.mstd, f.thumb, f.body
        self.last = n
        self.seen = [(n, f.fx, f.area)]   # (sample, centre x as fraction of the source width, box area)
        self.lip = {}       # sample -> how much the mouth changed since the previous sample
        self.bod = {}       # sample -> same for the torso
        self.ev = {}        # sample -> speech evidence 0..1


def _track(cv2, np, src, t0, dur, src_w, src_h, width, i0=0):
    """Sample [t0, t0 + dur] and track the faces across the samples. Sample
    indices start at i0 so that extra passes line up with the main one."""
    step = 1.0 / SAMPLE_FPS
    aw = max(2, min(width, src_w) // 2 * 2)
    ah = max(2, int(round(src_h * aw / src_w)) // 2 * 2)
    scale = min(aw / src_w, ah / src_h)           # analysis px per source px
    cw = src_w * scale                            # letterboxed content
    pad_x = (aw - cw) / 2.0
    k6 = ANALYSIS_WIDTH / (scale * src_w)
    det = _detector(cv2, aw, ah)
    max_gap = int(round(SAMPLE_FPS))          # a track unseen for this long is dead
    tracks, cuts, covered = [], set(), set()
    prev_small = prev_hist = None
    recent = []                               # frame differences of the last few samples
    n = -1
    for n, frame in enumerate(_frames(src, t0, dur, aw, ah, np)):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        hist = np.bincount((gray >> 3).ravel(), minlength=32).astype(np.float32)
        hist /= hist.sum()
        gdiff = 0.0 if prev_small is None else float(cv2.absdiff(small, prev_small).mean())
        tone = 0.0 if prev_hist is None else _tone_diff(np, prev_hist, hist)
        base = sorted(recent)[len(recent) // 2] if recent else 0.0
        # a cut is a jump in frame difference, a change of tone, or both at a lower level
        cut = (gdiff > CUT_DIFF or tone > CUT_HIST
               or (gdiff > max(CUT_MIN, CUT_RATIO * base) and tone > CUT_TONE))
        prev_small, prev_hist = small, hist
        recent.append(gdiff)
        del recent[:-20]
        i = n + i0
        if cut:
            cuts.add(i)
        _, rows = det.detect(frame)
        faces = []
        for r in ([] if rows is None else rows):
            r = r.flatten()
            bx, by, bw, bh = float(r[0]), float(r[1]), float(r[2]), float(r[3])
            if bw < 12 or bh < 12:
                continue
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            lm = r[4:14].reshape(5, 2)
            mcx, mcy = float(lm[3, 0] + lm[4, 0]) / 2.0, float(lm[3, 1] + lm[4, 1]) / 2.0
            if abs(float(lm[3, 0]) - float(lm[4, 0])) < 0.25 * bw:
                # profile: the mouth sits on the silhouette, move the patch into the face
                mcx += 0.15 * bw * (1.0 if cx > mcx else -1.0)
            mouth, mstd = _patch(cv2, np, gray, mcx - 0.4 * bw, mcy - 0.3 * bw,
                                 mcx + 0.4 * bw, mcy + 0.4 * bw, 16, 12)
            thumb, _ = _patch(cv2, np, gray, bx, by, bx + bw, by + bh, 24, 28)
            body = _body(cv2, np, gray, cx - 0.8 * bw, cy + 0.5 * bh, cx + 0.8 * bw, cy + 3.5 * bh)
            if mouth is not None and thumb is not None:
                faces.append(_Face(cx, cy, bw, bh, (cx - pad_x) / cw, bw * bh / (scale * scale),
                                   mouth, mstd, thumb, body))
        if faces:
            covered.add(i)

        # match to the nearest live track (by look after a cut, when positions mean nothing)
        pairs = []
        for fi, f in enumerate(faces):
            for ti, tr in enumerate(tracks):
                if i - tr.last > max_gap:
                    continue
                if cut:
                    sim = (float((f.thumb * tr.thumb).mean())
                           / math.sqrt(float((f.thumb ** 2).mean() * (tr.thumb ** 2).mean()) + 1e-6))
                    if sim >= 0.6 and 0.5 < f.bw / tr.bw < 2.0:
                        pairs.append((1.0 - sim, fi, ti))
                else:
                    d = math.hypot(f.cx - tr.cx, f.cy - tr.cy) / max(f.bw, tr.bw, 24.0)
                    if d <= 1.0:
                        pairs.append((d, fi, ti))
        pairs.sort(key=lambda p: p[0])
        used_f, used_t = set(), set()
        for _, fi, ti in pairs:
            if fi in used_f or ti in used_t:
                continue
            used_f.add(fi)
            used_t.add(ti)
            tr, f = tracks[ti], faces[fi]
            if not cut and i - tr.last == 1:
                # a flat patch has no mouth detail
                tr.lip[i] = (float(np.abs(f.mouth - tr.mouth).mean()) / 2.0
                             * _clip((min(f.mstd, tr.mstd) - 3.0) / 6.0))
                if f.body is not None and tr.body is not None and gdiff < MOTION_DIFF * 255.0:
                    tr.bod[i] = float(np.abs(f.body - tr.body).mean())
            tr.cx, tr.cy = 0.6 * tr.cx + 0.4 * f.cx, 0.6 * tr.cy + 0.4 * f.cy
            tr.bw, tr.bh = 0.7 * tr.bw + 0.3 * f.bw, 0.7 * tr.bh + 0.3 * f.bh
            tr.bw6 = 0.7 * tr.bw6 + 0.3 * f.bw * k6
            tr.thumb = 0.7 * tr.thumb + 0.3 * f.thumb
            tr.mouth, tr.mstd, tr.body, tr.last = f.mouth, f.mstd, f.body, i
            tr.seen.append((i, f.fx, f.area))
        for fi, f in enumerate(faces):
            if fi not in used_f:
                tracks.append(_Track(i, f, k6, aw))
    n_samples = n + 1
    return {"tracks": tracks, "cuts": cuts, "covered": covered, "n_samples": n_samples,
            "aw": aw, "ah": ah}


def _coverage(scan, i0=0):
    """Fraction of the samples from i0 on in which a face was found."""
    n = scan["n_samples"] - i0
    return sum(1 for i in range(i0, scan["n_samples"]) if i in scan["covered"]) / n if n > 0 else 0.0


def _fill_gaps(cv2, np, src, t0, src_w, src_h, scan):
    """Stretches without a single face get a second look at the higher
    resolution: faces too small for the main pass (wide shots) show up there.
    Sample indices are relative to t0, like everything else in 'scan'."""
    step = 1.0 / SAMPLE_FPS
    covered, n, budget = scan["covered"], scan["n_samples"], MAX_RETRY
    g = 0
    while g < n and budget > 0:
        if g in covered:
            g += 1
            continue
        g1 = g
        while g1 < n and g1 not in covered:
            g1 += 1
        if g1 - g >= MIN_GAP:
            lo, hi = max(0, g - GAP_PAD), min(n, g1 + GAP_PAD)
            extra = _track(cv2, np, src, t0 + lo * step, (hi - lo) * step, src_w, src_h, WIDE_WIDTH, lo)
            scan["cuts"] |= extra["cuts"]
            for tr in extra["tracks"]:
                tr.seen = [s for s in tr.seen if s[0] not in covered]   # the main pass owns those
                for d in (tr.lip, tr.bod):
                    for i in [i for i in d if i in covered]:
                        del d[i]
                if tr.seen:
                    scan["tracks"].append(tr)
            budget -= hi - lo
        g = g1


def _median3(ev):
    """Median of each sample's value with its adjacent samples (mean of two,
    the value itself alone), so single-sample spikes disappear."""
    out = {}
    for i, v in ev.items():
        nb = [v]
        if i - 1 in ev:
            nb.append(ev[i - 1])
        if i + 1 in ev:
            nb.append(ev[i + 1])
        out[i] = sorted(nb)[1] if len(nb) == 3 else sum(nb) / len(nb)
    return out


def _floor(vals, default):
    """20th percentile: what a face does while its owner is not talking."""
    v = sorted(vals.values())
    return v[int(0.2 * (len(v) - 1))] if len(v) >= 30 else default


def _finish(np, scan, start, dur, src_w, src_h, out_w, out_h, i0):
    """Speech evidence, per-window scores, focus decision and camera path for
    the clip (samples from i0 on); what came before only calibrates rest levels."""
    tracks, step = scan["tracks"], 1.0 / SAMPLE_FPS
    res = {"keys": None, "coverage": _coverage(scan, i0), "width": scan["aw"], "height": scan["ah"],
           "n_samples": scan["n_samples"] - i0, "cuts": sorted(c - i0 for c in scan["cuts"]), "tracks": tracks}
    if not tracks:
        return res
    for tr in tracks:      # sample indices relative to the clip start (negative = look-back)
        tr.seen = [(i - i0, fx, area) for i, fx, area in tr.seen]
        tr.lip = {i - i0: v for i, v in tr.lip.items()}
        tr.bod = {i - i0: v for i, v in tr.bod.items()}
        tr.last -= i0

    # speech evidence per sample: the mouth (the direct cue, weighted) and the upper
    # body. The mouth only counts for faces big enough to show it; each face is
    # measured against its own rest level.
    for tr in tracks:
        mw = _clip((tr.bw6 - MOUTH_MIN_FACE) / (MOUTH_FULL_FACE - MOUTH_MIN_FACE))
        lip, bod = _median3(tr.lip), _median3(tr.bod)
        fl, fb = _floor(tr.lip, LIP_NOISE), _floor(tr.bod, BODY_NOISE)
        for i, fx, area in tr.seen:
            parts = []
            if mw > 0.0 and i in lip:
                parts.append((MOUTH_WEIGHT * mw, _clip((lip[i] - fl) / LIP_RANGE)))
            if i in bod:
                parts.append((1.0, _clip((bod[i] - fb) / BODY_RANGE)))
            if parts:
                tr.ev[i] = sum(w * v for w, v in parts) / sum(w for w, _ in parts)

    # per window of the clip: [samples seen, evidence sum, centre-x sum, area sum]
    per_win = max(1, int(round(SAMPLE_FPS * WINDOW)))
    n_win = max(1, int(math.ceil(dur / WINDOW)))
    stats = []
    for tr in tracks:
        st = [[0, 0.0, 0.0, 0.0] for _ in range(n_win)]
        for (i, fx, area) in tr.seen:
            if 0 <= i // per_win < n_win:
                s = st[i // per_win]
                s[0] += 1
                s[1] += tr.ev.get(i, 0.0)
                s[2] += fx
                s[3] += area
        stats.append(st)

    focus, switches = _decide(tracks, stats, n_win, per_win, set(res["cuts"]), step, dur)
    res.update(n_win=n_win, per_win=per_win, stats=stats, focus=focus, switches=switches,
               keys=_camera(np, stats, focus, switches, n_win, dur, src_w, src_h, out_w, out_h, start))
    return res


def _decide(tracks, stats, n_win, per_win, cuts, step, dur):
    """Focus track per window plus [(first window, switch time, cut nearby)] per
    change. Decided offline, so a speaker change is applied from the moment the
    new speaker starts talking, not from the moment the decision got confirmed."""
    focus = [None] * n_win
    switches = []
    since = 0                 # window the current focus took over
    min_seen = max(1, int(math.ceil(MIN_PRESENCE * per_win)))

    def eligible(w):
        return [ti for ti in range(len(tracks)) if stats[ti][w][0] >= min_seen]

    def pick(w):
        """Nobody to hold on to: the face that is clearly talking, else the
        biggest, most present one."""
        elig = eligible(w)
        if not elig:
            return None
        active = [ti for ti in elig if stats[ti][w][1] >= MIN_SPEAK * per_win]
        if active:
            return max(active, key=lambda ti: (stats[ti][w][1], stats[ti][w][3]))
        return max(elig, key=lambda ti: (stats[ti][w][0] * stats[ti][w][3], stats[ti][w][1]))

    # start on whoever is clearly talking in the first seconds, else on the biggest face
    head = list(range(min(n_win, MIN_RUN + MIN_HOLD)))
    talk = [sum(stats[ti][w][1] for w in head) for ti in range(len(tracks))]
    cur = max(range(len(tracks)), key=lambda ti: talk[ti], default=None)
    if not talk or max(talk) < MIN_SPEAK * per_win * len(head) / 2:
        cur = next((pick(w) for w in range(n_win) if eligible(w)), None)
    since = -MIN_HOLD if cur is not None else 0

    def raw(w):
        """Who deserves window w while 'cur' is the focus."""
        elig = eligible(w)
        if not elig:
            return None
        if cur is None or cur not in elig:
            return pick(w)
        best = max((ti for ti in elig if ti != cur),
                   key=lambda ti: (stats[ti][w][1], stats[ti][w][3]), default=None)
        if best is not None:
            chal, inc = stats[best][w][1], stats[cur][w][1]
            if chal >= MIN_SPEAK * per_win and (chal >= SWITCH_RATIO * inc or inc < IDLE * per_win):
                return best
        return cur

    w = 0
    while w < n_win:
        first = raw(w)
        if first is None or first == cur:
            focus[w] = cur
            w += 1
            continue
        forced = cur is None or cur not in eligible(w)
        start = max(w, since + MIN_HOLD) if not forced else w
        s0 = start                  # first window the challenger may take over
        if s0 >= n_win or raw(s0) != first:   # still on hold, and no longer winning once it ends
            focus[w] = cur
            w += 1
            continue
        if cur is None:
            t = 0.0
        elif forced:
            # when the previous face disappeared, not when its replacement got confirmed
            lim = (s0 + 1) * per_win
            gone = next((i for i, *_ in reversed(tracks[cur].seen) if i < lim), -1) + 1
            t = gone * step if (s0 - 1) * per_win <= gone <= lim else s0 * WINDOW
        else:
            # the sample where the new speaker became clearly active, with a little lead
            on = next((i for i in range(s0 * per_win, min((s0 + 1) * per_win, int(dur * SAMPLE_FPS)))
                       if tracks[first].ev.get(i, 0.0) >= 0.3), None)
            t = min(s0 * WINDOW + WINDOW - step, on * step - 0.15) if on is not None else s0 * WINDOW
        t = max(0.0, min(t, dur))
        near = any(t - 0.15 <= c * step <= t + 0.25 for c in cuts)
        # a shot change needs no second opinion; a face that merely went missing does
        need = 1 if cur is None or (forced and near) else MIN_RUN
        # the challenger must win 'need' windows; a few lost ones in between are tolerated
        wins, w1 = 1, s0 + 1
        while w1 < n_win and wins < need and w1 - s0 <= need - 1 + MAX_MISS and raw(w1) is not None:
            wins += raw(w1) == first
            w1 += 1
        if wins < need:   # a brief interjection / dropout: stay put
            focus[w] = cur
            w += 1
            continue
        cur, since = first, s0
        focus[s0:w1] = [cur] * (w1 - s0)
        switches.append((s0, round(t, 3), near))
        w = w1
    # windows before the first focus / with no face at all: keep the nearest known focus
    known = next((x for x in focus if x is not None), None)
    if known is not None:
        for k in range(n_win):
            known = focus[k] if focus[k] is not None else known
            focus[k] = known
    return focus, switches


def _camera(np, stats, focus, switches, n_win, dur, src_w, src_h, out_w, out_h, start):
    """Fine-grained camera path from the per-window focus -> simplified [(t, crop_x%)]."""
    if all(ti is None for ti in focus):
        return None
    # crop percent for the focus face's mean centre in each window (last known while unseen)
    last, pct = [None] * len(stats), []
    for w, ti in enumerate(focus):
        s = stats[ti][w]
        if s[0]:
            last[ti] = _crop_pct_for_center(s[2] / s[0], src_w, src_h, out_w, out_h)
        pct.append(last[ti])
    first = next(p for p in pct if p is not None)
    pct = [first if p is None else p for p in pct]

    # focus stretches: (first window, when the camera moves there, whether over a cut)
    segs = [[w, w * WINDOW, False] for w in range(n_win) if w == 0 or focus[w] != focus[w - 1]]
    for w, t, near in switches:
        for seg in segs:
            if seg[0] == w:
                seg[1], seg[2] = t, near

    # one lightly smoothed position track per stretch
    ts = np.minimum(np.arange(int(math.ceil(dur * CAMERA_HZ)) + 1) / CAMERA_HZ, dur)
    path = None
    for k, (a, t0, cut_near) in enumerate(segs):
        b = segs[k + 1][0] if k + 1 < len(segs) else n_win
        q = [pct[a]]
        for w in range(a + 1, b):
            q.append(0.5 * q[-1] + 0.5 * pct[w])
        seg = np.interp(ts, [(a + 0.5 + i) * WINDOW for i in range(b - a)], q, left=q[0], right=q[-1])
        if path is None:
            path = seg
            continue
        u = np.clip((ts - t0) / (JUMP if cut_near else PAN) + 0.5, 0.0, 1.0)
        ease = u * u * u * (u * (6.0 * u - 15.0) + 10.0)      # smootherstep
        path = path * (1.0 - ease) + seg * ease
    return [(round(start + t, 3), round(p, 2)) for t, p in _simplify(np, ts, path, KEY_TOL)]


def _simplify(np, ts, vs, tol):
    """Ramer-Douglas-Peucker with vertical error: linear interpolation between
    the kept points stays within tol of vs."""
    keep = np.zeros(len(ts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(ts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        err = np.abs(vs[a + 1:b] - (vs[a] + (vs[b] - vs[a]) * (ts[a + 1:b] - ts[a]) / (ts[b] - ts[a])))
        k = a + 1 + int(err.argmax())
        if err.max() > tol:
            keep[k] = True
            stack += [(a, k), (k, b)]
    return [(float(t), float(v)) for t, v, m in zip(ts, vs, keep) if m]

