"""Generate ASS subtitles with per-word sync from word-level timestamps."""

DEFAULT_STYLE = {
    "font": "Arial",
    "font_size": 64,
    "bold": True,
    "uppercase": True,
    "mode": "karaoke",          # karaoke | word | static
    "words_per_line": 3,
    "active_color": "#FFFF00",  # yellow (default)
    "other_color": "#FFFFFF",
    "outline_color": "#000000",
    "outline": 4,
    "shadow": 1,
    "position": "bottom",       # bottom | center | top
    "margin_v": 260,
    "active_scale": 110,        # % size of the active word
}


def _bgr(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper().replace("&H00", "&H00")


def _t(sec: float) -> str:
    sec = max(sec, 0)
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _header(st, width, height):
    align = {"bottom": 2, "center": 5, "top": 8}.get(st["position"], 2)
    margin_v = int(st["margin_v"]) if st["position"] != "center" else 0
    scale = height / 1920  # keep user's sizes relative to a 1080x1920 canvas
    fs = int(int(st["font_size"]) * scale)
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{st['font']},{fs},{_bgr(st['other_color'])},{_bgr(st['active_color'])},{_bgr(st['outline_color'])},&H80000000,{-1 if st['bold'] else 0},0,0,0,100,100,0,0,1,{st['outline']},{st['shadow']},{align},60,60,{int(margin_v * scale)},1

[Events]
Format: Layer, Start, End, Style, Name, Effect, Text
"""


def _dialogue_lines(words, clip_start, clip_end, st, offset=0.0):
    """Dialogue lines for one source range, shifted so clip_start maps to `offset`."""
    words = [w for w in words if w["e"] > clip_start and w["s"] < clip_end]

    def fmt(w):
        t = w["w"].strip()
        return _esc(t.upper() if st["uppercase"] else t)

    lines = []
    n = max(1, int(st["words_per_line"]))
    if st["mode"] == "word":
        n = 1
    groups = [words[i:i + n] for i in range(0, len(words), n)]
    act = _bgr(st["active_color"])
    oth = _bgr(st["other_color"])
    sc = int(st["active_scale"])

    for gi, g in enumerate(groups):
        # each word stays highlighted until the next word starts (no flicker gaps)
        for wi, w in enumerate(g):
            s = max(w["s"], clip_start)
            if wi + 1 < len(g):
                e = g[wi + 1]["s"]
            else:
                nxt = groups[gi + 1][0]["s"] if gi + 1 < len(groups) else w["e"]
                e = min(max(w["e"], s + 0.15), nxt if nxt - w["e"] < 0.6 else w["e"] + 0.3)
            e = min(e, clip_end)
            if e <= s:
                continue
            if st["mode"] == "karaoke":
                parts = []
                for j, x in enumerate(g):
                    if j == wi:
                        parts.append(f"{{\\c{act}\\fscx{sc}\\fscy{sc}}}{fmt(x)}{{\\r}}")
                    else:
                        parts.append(f"{{\\c{oth}}}{fmt(x)}")
                text = " ".join(parts)
            elif st["mode"] == "word":
                text = f"{{\\c{act}}}{fmt(w)}"
            else:  # static: whole group in active colour, appears at its first word
                text = f"{{\\c{act}}}" + " ".join(fmt(x) for x in g)
                if wi > 0:
                    continue
                s = max(g[0]["s"], clip_start)
                e = min(g[-1]["e"], clip_end)
            lines.append(f"Dialogue: 0,{_t(s - clip_start + offset)},{_t(e - clip_start + offset)},Default,,,{text}")
    return lines


def build_ass(words, clip_start, clip_end, style, width=1080, height=1920):
    """words: list of {w, s, e} in source-video seconds. Times are shifted to clip start."""
    st = {**DEFAULT_STYLE, **(style or {})}
    lines = _dialogue_lines(words, clip_start, clip_end, st, offset=0.0)
    return _header(st, width, height) + "\n".join(lines) + "\n"


def build_ass_multi(words, segments, style, width=1080, height=1920):
    """Subtitles for a clip stitched from several source ranges.

    segments: list of (start, end) in source seconds, in playback order.
    Each segment's words are remapped onto the combined timeline: segment 2
    starts right after segment 1 ends, and so on. Word groups never span a cut.
    """
    st = {**DEFAULT_STYLE, **(style or {})}
    lines = []
    offset = 0.0
    for start, end in segments:
        lines.extend(_dialogue_lines(words, start, end, st, offset=offset))
        offset += end - start
    return _header(st, width, height) + "\n".join(lines) + "\n"
