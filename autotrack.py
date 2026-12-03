"""Auto speaker-tracking focus for 9:16 'fill' renders.

Samples frames from a source range, detects faces (OpenCV Haar cascades),
tracks them by position, and scores each track by how much its lower-face
(mouth) region moves between samples — the speaking face moves most.
Returns a smoothed focus timeline: [(start, end, crop_x_percent), ...] in
SOURCE seconds, where crop_x_percent uses the same semantics as the static
render (0-100 = fraction of the available horizontal crop offset).

Any failure (no cv2, no faces, unreadable video) returns None so callers can
fall back to the existing static crop_x behaviour. Never raises.
"""

import math

SAMPLE_FPS = 2.5          # frames sampled per second of source video
WINDOW = 1.0              # decision window, seconds
MIN_HOLD = 1.5            # a focus must be held at least this long
PERSIST_WINDOWS = 2       # a challenger must win this many windows in a row
ANALYSIS_WIDTH = 480      # frames are downscaled to this width for detection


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


def _smooth(winners):
    """winners: list of track ids (or None) per window -> list of track ids.

    A switch happens only when a challenger wins PERSIST_WINDOWS consecutive
    windows and the current focus has been held at least MIN_HOLD seconds.
    """
    if not winners:
        return []
    out = []
    cur = None
    held = 0.0
    pending, pending_n = None, 0
    for w in winners:
        if cur is None:
            cur = w
            held = WINDOW
            out.append(cur)
            continue
        if w == cur or w is None:
            pending, pending_n = None, 0
            held += WINDOW
            out.append(cur)
            continue
        if w == pending:
            pending_n += 1
        else:
            pending, pending_n = w, 1
        if pending_n >= PERSIST_WINDOWS and held >= MIN_HOLD:
            cur = pending
            held = WINDOW * pending_n
            pending, pending_n = None, 0
        else:
            held += WINDOW
        out.append(cur)
    # windows before the first detected face: keep the first known focus
    first = next((x for x in out if x is not None), None)
    return [x if x is not None else first for x in out]


def analyze_focus(src_path, start, end, out_w, out_h):
    """Focus timeline for [start, end] of src_path, or None on any failure."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    try:
        return _analyze(cv2, np, str(src_path), float(start), float(end),
                        int(out_w), int(out_h))
    except Exception:
        return None


def _analyze(cv2, np, src_path, start, end, out_w, out_h):
    dur = end - start
    if dur < 1.0:
        return None
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        return None
    try:
        src_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        src_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if src_w <= 0 or src_h <= 0:
            return None
        base = cv2.data.haarcascades
        frontal = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        profile = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
        if frontal.empty():
            return None

        step = 1.0 / SAMPLE_FPS
        n_samples = max(2, int(dur * SAMPLE_FPS))
        tracks = []  # {cx, cy, last_mouth (small gray array), wins: {window: score}}
        prev_gray = None
        got_any = False

        for i in range(n_samples):
            t = start + i * step
            if t >= end:
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h0, w0 = frame.shape[:2]
            scale = ANALYSIS_WIDTH / w0
            small = cv2.resize(frame, (ANALYSIS_WIDTH, max(1, int(h0 * scale))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = list(frontal.detectMultiScale(gray, 1.2, 5, minSize=(30, 30)))
            if not faces and not profile.empty():
                faces = list(profile.detectMultiScale(gray, 1.2, 5, minSize=(30, 30)))
                flipped = profile.detectMultiScale(cv2.flip(gray, 1), 1.2, 5, minSize=(30, 30))
                for (x, y, w, h) in flipped:
                    faces.append((gray.shape[1] - x - w, y, w, h))
            win = int((t - start) // WINDOW)
            used = set()
            for (x, y, w, h) in faces:
                cx, cy = x + w / 2, y + h / 2
                # mouth region: lower-middle of the face box
                mx0, my0 = int(x + 0.2 * w), int(y + 0.55 * h)
                mx1, my1 = int(x + 0.8 * w), int(y + 0.95 * h)
                mouth = gray[my0:my1, mx0:mx1]
                if mouth.size == 0:
                    continue
                mouth = cv2.resize(mouth, (24, 12)).astype(np.float32)
                # nearest existing track (by centre distance), else new track
                best, best_d = None, 0.10 * ANALYSIS_WIDTH
                for ti, tr in enumerate(tracks):
                    if ti in used:
                        continue
                    d = math.hypot(tr["cx"] - cx, tr["cy"] - cy)
                    if d < best_d:
                        best, best_d = ti, d
                if best is None:
                    tracks.append({"cx": cx, "cy": cy, "mouth": mouth, "wins": {}})
                    best = len(tracks) - 1
                tr = tracks[best]
                move = 0.0
                if tr["mouth"] is not None and prev_gray is not None:
                    move = float(np.mean(np.abs(mouth - tr["mouth"]))) / 255.0
                tr["wins"][win] = tr["wins"].get(win, 0.0) + move + 0.002  # presence bonus
                tr["cx"] = 0.6 * tr["cx"] + 0.4 * cx
                tr["cy"] = 0.6 * tr["cy"] + 0.4 * cy
                tr["mouth"] = mouth
                used.add(best)
                got_any = True
            prev_gray = gray

        if not got_any or not tracks:
            return None

        n_win = max(1, math.ceil(dur / WINDOW))
        winners = []
        for win in range(n_win):
            best, best_s = None, 0.0
            for ti, tr in enumerate(tracks):
                s = tr["wins"].get(win, 0.0)
                if s > best_s:
                    best, best_s = ti, s
            winners.append(best)
        smoothed = _smooth(winners)
        if all(x is None for x in smoothed):
            return None

        timeline = []
        for win, ti in enumerate(smoothed):
            if ti is None:
                continue
            fx = tracks[ti]["cx"] / ANALYSIS_WIDTH
            pct = _crop_pct_for_center(fx, src_w, src_h, out_w, out_h)
            ws = start + win * WINDOW
            we = min(end, ws + WINDOW)
            if timeline and abs(timeline[-1][2] - pct) < 0.5 and timeline[-1][1] >= ws - 0.01:
                timeline[-1] = (timeline[-1][0], we, timeline[-1][2])
            else:
                timeline.append((ws, we, pct))
        return timeline or None
    finally:
        cap.release()
