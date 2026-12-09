# 🎬 Shorts Clipper

A local web app that turns long videos (YouTube links or uploaded files) into **9:16 Shorts/Reels/TikTok clips** with **word-by-word synced subtitles** (yellow by default).

## Features

- **AI Viral Clips**: automatically picks the N best moments (hook → natural ending), each with a **score, title, description and hashtags**. Edit them, copy them, and render only the ones you choose.
- Video sources: **YouTube link** (via `yt-dlp`) or **file upload**.
- Automatic transcription with **per-word timestamps** (`faster-whisper`), running locally.
- Word-synced subtitles: the spoken word is highlighted (default **yellow**), other words are white.
- Subtitle settings in the UI: style (karaoke / one word at a time / static line), words per line, colors, outline, font, size, position, uppercase, etc. Settings are saved automatically.
- Clip selection: click a word in the transcript, or generate automatic clip suggestions every N seconds.
- Live 9:16 preview with subtitles before rendering.
- Frame modes: center crop (with a horizontal focus you set, or an **automatic** one that follows whoever is talking), fit + blurred background, fit + black background.
- MP4 output (H.264 + AAC), 1080×1920 or 720×1280.

## Requirements

| Component | Requirement |
|---|---|
| OS | Windows 10/11 (macOS/Linux should also work) |
| Python | 3.10 or newer (tested on 3.12) |
| FFmpeg + FFprobe | Required, must be on your `PATH` (check with `ffmpeg -version`) |
| Internet | Needed to download YouTube videos, the Whisper model on first use, the face-detection model on first use of the automatic focus, and (optionally) for Gemini clip analysis. Transcription itself runs offline |
| RAM | At least 4 GB (`small` model); 8 GB+ recommended for `medium` |
| Disk | ~1 GB for models, plus space for source videos and rendered clips (`data/` folder) |
| GPU (optional) | NVIDIA GPU with CUDA 12 for faster transcription. Without it the app automatically falls back to CPU |

Python dependencies are listed in [requirements.txt](requirements.txt): `fastapi`, `uvicorn`, `python-multipart`, `faster-whisper`, `yt-dlp`, `opencv-python-headless`.

### Installing FFmpeg (Windows)

```powershell
winget install Gyan.FFmpeg
```

Then open a new terminal and verify with `ffmpeg -version`.

## Getting Started

### Quick start (Windows)

Double-click **`run.bat`**. It installs the dependencies, opens your browser, and starts the server.

### Manual

```bash
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8000** in your browser. Stop the server with `Ctrl+C`.

### AI clip selection (Z.ai, Gemini, or any OpenAI-compatible API)

The **AI Viral Clips** panel picks clips and writes titles/hashtags. Choose a provider in the UI:

| Provider | Key / setup | Default model |
|---|---|---|
| **Z.ai (GLM)** | Z.ai API key. Pick *Standard* or *Coding Plan* endpoint | `glm-4.6` (editable) |
| **Google Gemini** | Key from [Google AI Studio](https://aistudio.google.com/api-keys) | `gemini-3.8-flash` |
| **Custom (OpenAI-compatible)** | Any `/chat/completions` API (OpenAI, OpenRouter, DeepSeek, Groq, Ollama...): enter Base URL, model and key | your choice |
| **Local heuristic** | No key needed (automatic fallback) | basic scoring, generic titles |

Set the key in any one of these ways:
- Paste it into the **API key** field in the UI (kept only in your browser).
- Environment variable or `.env` file next to `app.py` (git-ignored): `ZAI_API_KEY`, `GEMINI_API_KEY`, or `LLM_API_KEY` (custom).

The Z.ai endpoints are `https://api.z.ai/api/paas/v4` (standard) and `https://api.z.ai/api/coding/paas/v4` (Coding Plan). If the model name is rejected, type another one your account supports (e.g. a newer GLM model) in the **Model** field.

Only the transcript text (not the video) is sent to the provider. Without a key, nothing leaves your computer except YouTube downloads.
## How to Use

1. **Source**: paste a YouTube link or choose a file. Pick a model and language, then click **Mulai proses** (Start).
2. **Find viral clips**: set how many clips and the min/max length, then click **Cari klip viral**. Review the suggestions: preview each one, edit its title/hashtags, tick the ones you want, and click **Render yang dipilih** (clips render one at a time). Use **Copy** to grab the title + hashtags for posting.
3. **Or pick a clip manually**: click a word in the transcript to set the *start*, **Shift+click** to set the *end*. Press **Play clip** to check it.
4. **Adjust subtitles and framing** in the right panel. The preview updates instantly and applies to all renders.
5. Click **Render clip** (manual) or **Render** on a suggestion, wait for it to finish, then **Download**.

### Transcription models

| Model | Speed | Accuracy | Notes |
|---|---|---|---|
| tiny | Very fast | Low | For testing |
| base | Fast | Fair | |
| **small** | Medium | Good | **Recommended** (~0.5 GB) |
| medium | Slow on CPU | Very good | |
| large-v3 | Very slow on CPU | Best | GPU recommended |

Set the language manually (e.g. Indonesian) if auto-detection gets it wrong.

### Automatic focus (speaker tracking)

Set the crop focus to **Otomatis — ikuti yang bicara** and the 9:16 crop follows the person who is talking instead of sitting at a fixed position. It is decided per second, so in an interview the crop moves to the other person when they start talking.

- Faces are found with YuNet (OpenCV). The model (~230 KB) is downloaded once from GitHub on first use and cached in `data/models/`; only that first render needs internet.
- Who is talking is estimated from the picture alone (how much each face's mouth and upper body keep moving), not from the audio.
- If no face is found, or the detector cannot run, the render falls back to the manual focus value and says so in a note under the clip.
- Limits: it works from low-resolution frames. On a static two-person shot the choice is usually right, but head turns, nodding and laughter can be mistaken for speech, and a switch to a new speaker can come 1–3 s late. Wide shots with small faces, crowds and people talking over each other are unreliable. Check the result before posting.

## Project Structure

```
shorts-clipping/
├── app.py            # FastAPI backend: download, transcription, rendering
├── analyzer.py       # Viral clip picker + titles/hashtags (Gemini or local fallback)
├── subtitles.py      # Per-word ASS subtitle generator
├── autotrack.py      # Automatic focus: finds faces and follows whoever is talking
├── static/           # Web UI (index.html, app.js, style.css)
├── data/             # Generated output (created automatically, git-ignored)
├── requirements.txt
└── run.bat
```

## Terms of Use

1. **Copyright**: You are responsible for ensuring you have the rights or permission to process and republish any video you use. Do not use this app to infringe copyright.
2. **YouTube Terms of Service**: Downloading videos may violate YouTube's Terms of Service. Use it only with your own content, openly licensed content, or content you have permission to use.
3. **Local use only**: The app listens on `127.0.0.1` and has no authentication. Do not expose it to the internet.
4. **Accuracy**: Automatic transcription can be wrong, especially with noisy audio, multiple speakers, or music. The automatic crop focus can follow the wrong person. Review the result before publishing.
5. **No warranty**: The software is provided "as is", without warranty of any kind. You use it at your own risk.
6. **Data**: All files are stored in the `data/` folder. Delete it to free disk space.

## Troubleshooting

| Problem | Solution |
|---|---|
| `ffmpeg` not recognized | Install FFmpeg and open a new terminal so `PATH` is refreshed |
| YouTube download fails | Update yt-dlp: `pip install -U yt-dlp`. Private or age-restricted videos cannot be downloaded |
| `cublas64_12.dll` not found | Harmless: the app falls back to CPU automatically. Install CUDA 12 if you want GPU |
| Transcription is slow | Use a smaller model (`base` / `small`) |
| Port 8000 already in use | Stop the other process, or change `port=8000` at the bottom of `app.py` |
| Server restarted during processing | Running jobs are lost. Submit the video again |
| Uploaded video does not play in preview | The browser does not support the format (e.g. MKV). Convert to MP4 first |
| Automatic focus stays in the middle, with a note under the clip | No face was detected in the clip, or the face-detection model could not be downloaded (the first automatic render needs internet). Set a manual focus instead |

