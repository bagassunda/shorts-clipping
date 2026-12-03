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


def env_value(*names):
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    env = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() in names and v.strip():
                    return v.strip().strip('"\'')
    return None


ZAI_URLS = {"standard": "https://api.z.ai/api/paas/v4",
            "coding": "https://api.z.ai/api/coding/paas/v4"}
ZAI_MODEL = "glm-4.6"


def load_env_key():
    """Back-compat helper: returns (provider, key) found in env/.env, or None."""
    k = env_value("ZAI_API_KEY")
    if k:
        return "zai", k
    k = env_value("GEMINI_API_KEY", "GOOGLE_API_KEY")
    if k:
        return "gemini", k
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


# ---------------------------------------------------------------- LLM providers
def _prompt(transcript, count, min_len, max_len, language, target_language=""):
    lines = [f"[{s['s']:.1f}-{s['e']:.1f}] {s['text']}" for s in transcript]
    lang_rule = (f"- Write the title (max 70 chars, catchy, curiosity-driven, no clickbait lies) and description in the SAME language as the transcript ({language})."
                 if not target_language else
                 f"- Write the title (max 70 chars, catchy, curiosity-driven, no clickbait lies), description AND hashtags in {target_language} — the target audience is international, even if the transcript is in another language. Keep them natural and idiomatic, not a literal translation.")
    return f"""You are an expert short-form video editor (TikTok, Reels, YouTube Shorts) who knows what goes viral.
Below is a timestamped transcript of a long video. Pick the {count} best self-contained moments to turn into vertical shorts.

Rules:
- Each clip must be between {min_len} and {max_len} seconds long (end - start).
- Start on a strong hook (a bold claim, question, surprise, story start, emotional moment) and end on a natural conclusion or punchline. Never start or end mid-sentence.
- Clips must not overlap. Prefer moments that make sense without extra context.
- Use the exact timestamps from the transcript (seconds).
- Score each clip's viral potential from 1 to 100 and explain briefly why in "reason".
{lang_rule}
- Give 5-8 relevant hashtags (without spaces), mixing broad and niche tags.
- Sort by score, highest first.

TRANSCRIPT:
{chr(10).join(lines)}"""


SCHEMA = {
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


def _parse_json(text):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    if not text.startswith("{"):
        text = text[text.find("{"): text.rfind("}") + 1]
    return json.loads(text)["clips"]


def _gemini(prompt, api_key, model=None):
    from google import genai
    client = genai.Client(api_key=api_key)
    it = client.interactions.create(
        model=model or MODEL, input=prompt,
        response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA})
    return json.loads(it.output_text)["clips"]


def _openai_compatible(prompt, api_key, model, base_url):
    """Works with Z.ai (GLM), OpenAI, OpenRouter, DeepSeek, Groq, Ollama, ... (any /chat/completions API)."""
    import urllib.request
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You reply with a single valid JSON object only, no prose, no markdown."},
            {"role": "user", "content": prompt + "\n\nReturn JSON exactly in this shape:\n"
             '{"clips":[{"start":0.0,"end":0.0,"title":"","description":"","hashtags":["#tag"],"score":80,"reason":""}]}'}],
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='ignore')[:200]}")
    return _parse_json(data["choices"][0]["message"]["content"])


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


def suggest(transcript, duration, count=5, min_len=20, max_len=60, language="auto",
            provider="auto", api_key=None, model="", base_url="", zai_endpoint="standard",
            target_language=""):
    """provider: auto | gemini | zai | openai (any OpenAI-compatible API, needs base_url)."""
    words = [w for s in transcript for w in s["words"]]
    api_key = (api_key or "").strip() or None
    if provider == "auto":
        if api_key:
            provider = "zai" if not api_key.startswith("AIza") else "gemini"
        else:
            found = load_env_key()
            if found:
                provider, api_key = found
    elif not api_key:
        api_key = env_value(*{"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "zai": ("ZAI_API_KEY",),
                               "openai": ("LLM_API_KEY", "OPENAI_API_KEY")}.get(provider, ()))
    engine, note, clips = "heuristic", "", None
    if api_key and provider != "auto":
        try:
            prompt = _prompt(transcript, count, min_len, max_len, language, target_language)
            if provider == "gemini":
                clips = _gemini(prompt, api_key, model.strip() or None)
                engine = "Gemini"
            elif provider == "zai":
                clips = _openai_compatible(prompt, api_key, model.strip() or ZAI_MODEL,
                                           ZAI_URLS.get(zai_endpoint, ZAI_URLS["standard"]))
                engine = "Z.ai " + (model.strip() or ZAI_MODEL)
            else:
                if not base_url.strip() or not model.strip():
                    raise ValueError("base URL and model are required for a custom provider")
                clips = _openai_compatible(prompt, api_key, model.strip(), base_url.strip())
                engine = model.strip()
        except Exception as e:  # network / key / quota -> fall back
            note = f"{provider} failed ({str(e)[:200]}); used local heuristic instead."
    else:
        note = "No API key set; used local heuristic. Add a Z.ai or Gemini key for much better picks."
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
