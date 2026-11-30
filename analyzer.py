"""Pick the most viral-worthy clips from a transcript and write title + hashtags.

Uses Gemini when an API key is available (GEMINI_API_KEY env var, `.env` file, or a key
passed from the UI). Falls back to a local heuristic so the feature always works.
"""
import json
import os
import re
from collections import Counter

MODEL = "gemini-3.8-flash"

STOP = set("""a an the and or but if so to of in on at for with is are was were be been it this that these those i you he
she we they me my your our their there here as by from not no yes do does did have has had will would can could just
yang dan di ke dari ini itu untuk dengan pada adalah juga tidak ya nya aja sih lah kan jadi kalo kalau saya aku kamu
kita mereka ada akan sudah udah bisa gak ga nggak apa gimana karena sama atau tapi tetapi lebih banyak sangat very
really like what when how then them than out up about get got one more some""".split())
HOOKS = ("why", "how", "secret", "never", "always", "mistake", "truth", "best", "worst", "biggest", "stop", "rahasia",
         "kenapa", "mengapa", "bagaimana", "jangan", "penting", "gila", "ternyata", "bayangkan", "imagine", "crazy",
         "amazing", "shocking", "free", "gratis", "money", "uang", "wow", "important", "warning", "bahaya")


def load_env_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    env = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    return v.strip().strip('"\'')
    return None


def _clean_tags(tags):
    out = []
    for t in tags or []:
        t = "#" + re.sub(r"[^\w]", "", str(t).lstrip("#"), flags=re.UNICODE)
        if len(t) > 1 and t.lower() not in [x.lower() for x in out]:
            out.append(t)
    return out[:8]


def _snap(words, start, end):
    """Snap start/end to word boundaries so a clip never cuts a word in half."""
    ws = [w for w in words if w["e"] > start - 0.05 and w["s"] < end + 0.05]
    if not ws:
        return start, end
    return max(0.0, ws[0]["s"] - 0.1), ws[-1]["e"] + 0.25


# ---------------------------------------------------------------- Gemini
def _gemini(transcript, count, min_len, max_len, language, api_key):
    from google import genai

    lines = [f"[{s['s']:.1f}-{s['e']:.1f}] {s['text']}" for s in transcript]
    prompt = f"""You are an expert short-form video editor (TikTok, Reels, YouTube Shorts) who knows what goes viral.
Below is a timestamped transcript of a long video. Pick the {count} best self-contained moments to turn into vertical shorts.

Rules:
- Each clip must be between {min_len} and {max_len} seconds long (end - start).
- Start on a strong hook (a bold claim, question, surprise, story start, emotional moment) and end on a natural conclusion or punchline. Never start or end mid-sentence.
- Clips must not overlap. Prefer moments that make sense without extra context.
- Use the exact timestamps from the transcript (seconds).
- Score each clip's viral potential from 1 to 100 and explain briefly why in "reason".
- Write the title (max 70 chars, catchy, curiosity-driven, no clickbait lies) and description in the SAME language as the transcript ({language}).
- Give 5-8 relevant hashtags (without spaces), mixing broad and niche tags.
- Sort by score, highest first.

TRANSCRIPT:
{chr(10).join(lines)}"""
    schema = {
        "type": "object",
        "properties": {"clips": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "start": {"type": "number"}, "end": {"type": "number"},
                "title": {"type": "string"}, "description": {"type": "string"},
                "hashtags": {"type": "array", "items": {"type": "string"}},
                "score": {"type": "integer"}, "reason": {"type": "string"}},
            "required": ["start", "end", "title", "hashtags", "score", "reason"]}}},
        "required": ["clips"]}
    client = genai.Client(api_key=api_key)
    it = client.interactions.create(
        model=MODEL, input=prompt,
        response_format={"type": "text", "mime_type": "application/json", "schema": schema})
    return json.loads(it.output_text)["clips"]


# ---------------------------------------------------------------- heuristic
def _heuristic(transcript, count, min_len, max_len):
    segs = transcript
    cands = []
    for i in range(len(segs)):
        j = i
        while j < len(segs) and segs[j]["e"] - segs[i]["s"] <= max_len:
            j += 1
        j -= 1
        if j < i or segs[j]["e"] - segs[i]["s"] < min_len:
            continue
        text = " ".join(s["text"] for s in segs[i:j + 1])
        dur = segs[j]["e"] - segs[i]["s"]
        low = text.lower()
        n_words = len(text.split())
        score = (
            min(n_words / dur, 3.5) * 8                       # speech density
            + low.count("?") * 4 + low.count("!") * 3
            + sum(low.count(h) for h in HOOKS) * 5
            + len(re.findall(r"\d+", text)) * 1.5
            + (6 if re.search(r"[?!]", segs[i]["text"]) or any(h in segs[i]["text"].lower() for h in HOOKS) else 0)
        )
        cands.append((score, i, j, text, dur))
    cands.sort(reverse=True)
    chosen = []
    for sc, i, j, text, dur in cands:
        a, b = segs[i]["s"], segs[j]["e"]
        if all(b <= c["start"] or a >= c["end"] for c in chosen):
            first = re.split(r"(?<=[.!?])\s", segs[i]["text"])[0]
            title = first if len(first) <= 70 else first[:67].rsplit(" ", 1)[0] + "…"
            tokens = [w for w in re.findall(r"\w{4,}", text.lower()) if w not in STOP]
            tags = [w for w, _ in Counter(tokens).most_common(5)] + ["shorts", "viral", "fyp"]
            chosen.append({"start": a, "end": b, "title": title, "description": text[:140],
                           "hashtags": tags, "score": int(min(95, 40 + sc)),
                           "reason": "Local heuristic: high speech density, hooks and questions."})
        if len(chosen) >= count:
            break
    return sorted(chosen, key=lambda c: -c["score"])


def suggest(transcript, duration, count=5, min_len=20, max_len=60, language="auto", api_key=None):
    words = [w for s in transcript for w in s["words"]]
    api_key = api_key or load_env_key()
    engine, note = "heuristic", ""
    clips = None
    if api_key:
        try:
            clips = _gemini(transcript, count, min_len, max_len, language, api_key)
            engine = "gemini"
        except Exception as e:  # network / key / quota -> fall back
            note = f"Gemini failed ({str(e)[:160]}); used local heuristic instead."
    else:
        note = "No Gemini API key set; used local heuristic. Add a key for much better picks."
    if clips is None:
        clips = _heuristic(transcript, count, min_len, max_len)

    out = []
    for c in clips:
        s, e = float(c["start"]), float(c["end"])
        if e <= s:
            continue
        s, e = _snap(words, s, e)
        e = min(e, duration or e)
        if e - s < 5:
            continue
        out.append({"start": round(s, 2), "end": round(e, 2), "title": c["title"].strip(),
                    "description": (c.get("description") or "").strip(),
                    "hashtags": _clean_tags(c.get("hashtags")), "score": int(c.get("score", 50)),
                    "reason": c.get("reason", "")})
    out.sort(key=lambda c: -c["score"])
    return {"engine": engine, "note": note, "clips": out[:count]}
