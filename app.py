import asyncio
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None

# =============================================================================
# RIVALOGSTUDIO CLIPPING — REAL VIDEO & AI CLIPPING BACKEND
# =============================================================================
# Runs yt-dlp + FFmpeg + YouTube Most-Replayed Heatmap + Audio Peak Detection
# + faster-whisper / YouTube Captions + Multi-Language Translation + ASS Burn-In
# =============================================================================

JOBS_ROOT = Path("/tmp/rivalog_jobs")
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="RivalogStudio Clipping API",
    description="Real YouTube & Livestream AI Viral Reel Clipper (yt-dlp + FFmpeg + Whisper)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: Dict[str, Dict[str, Any]] = {}
WHISPER_MODEL = None

HOOK_KEYWORDS = [
    "secret", "mistake", "never", "always", "truth", "actually", "crazy", "insane",
    "million", "billion", "percent", "%", "why", "how", "stop", "wait", "listen",
    "shocking", "viral", "money", "hack", "exposed", "problem", "biggest", "best",
    "worst", "fact", "finally", "real", "wrong", "right", "watch", "nobody",
]

STYLE_PRESETS = {
    # ASS colors are &HAABBGGRR&
    "hormozi": {"primary": "&H00FFFFFF", "highlight": "&H0038E0FD", "outline": "&H00000000", "back": "&H90000000", "border_style": 1, "outline_w": 4},
    "beast": {"primary": "&H00FFFFFF", "highlight": "&H0099D334", "outline": "&H00000000", "back": "&H90000000", "border_style": 1, "outline_w": 5},
    "neon": {"primary": "&H00F9E867", "highlight": "&H00FCABF0", "outline": "&H004A044E", "back": "&H80000000", "border_style": 1, "outline_w": 4},
    "glass": {"primary": "&H00FFFFFF", "highlight": "&H00F8BD38", "outline": "&H00101018", "back": "&H800F172A", "border_style": 3, "outline_w": 2},
    "karaoke": {"primary": "&H00FFFFFF", "highlight": "&H00ED3A7C", "outline": "&H00000000", "back": "&H80000000", "border_style": 1, "outline_w": 4},
    "editorial": {"primary": "&H00F8FAFC", "highlight": "&H0024BFFB", "outline": "&H00000000", "back": "&HB0060812", "border_style": 3, "outline_w": 2},
}

RATIO_DIMENSIONS = {
    "9:16": (720, 1280),
    "1:1": (960, 960),
    "4:5": (768, 960),
    "16:9": (1280, 720),
}


class AnalyzeRequest(BaseModel):
    url: str
    reelCount: int = Field(default=10, ge=1, le=25)
    maxDuration: int = Field(default=30, ge=10, le=60)
    aspectRatio: str = Field(default="9:16")
    subtitleStyle: str = Field(default="hormozi")
    subtitleLang: str = Field(default="en")
    subtitlePos: str = Field(default="bottom")
    autoEmoji: bool = True
    allCaps: bool = True
    autoReframe: bool = True
    focusTopic: str = ""
    watermarkText: str = "rivalogstudio-clipping.pages.dev"
    showWatermark: bool = True


class SubtitleLine(BaseModel):
    start: float
    end: float
    text: str


class RenderRequest(BaseModel):
    aspectRatio: Optional[str] = None
    subtitleStyle: Optional[str] = None
    subtitlePos: Optional[str] = None
    autoEmoji: Optional[bool] = None
    allCaps: Optional[bool] = None
    watermarkText: Optional[str] = None
    showWatermark: Optional[bool] = None
    subtitles: Optional[List[SubtitleLine]] = None


def cleanup_old_jobs(max_age_sec: int = 3600) -> None:
    now = time.time()
    for job_dir in JOBS_ROOT.iterdir():
        if job_dir.is_dir():
            try:
                if now - job_dir.stat().st_mtime > max_age_sec:
                    shutil.rmtree(job_dir, ignore_errors=True)
            except Exception:
                pass


def run_cmd(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None and WhisperModel is not None:
        WHISPER_MODEL = WhisperModel("tiny", device="cpu", compute_type="int8", download_root="/tmp/.whisper")
    return WHISPER_MODEL


def parse_vtt_subtitles(vtt_path: Path) -> List[Dict[str, Any]]:
    """Parse WebVTT timed captions downloaded by yt-dlp into clean segments."""
    if not vtt_path.exists():
        return []
    raw = vtt_path.read_text(encoding="utf-8", errors="ignore")
    ts_re = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3}|\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3}|\d{2}:\d{2}\.\d{3})")

    def to_sec(ts: str) -> float:
        parts = ts.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return int(parts[0]) * 60 + float(parts[1])

    segments: List[Dict[str, Any]] = []
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        m = ts_re.search(lines[i])
        if m:
            start = to_sec(m.group(1))
            end = to_sec(m.group(2))
            i += 1
            text_lines = []
            while i < len(lines) and lines[i].strip():
                cleaned = re.sub(r"<[^>]+>", "", lines[i]).strip()
                if cleaned:
                    text_lines.append(cleaned)
                i += 1
            text = " ".join(text_lines).strip()
            text = re.sub(r"\s+", " ", text)
            if text and (not segments or segments[-1]["text"] != text):
                if segments and start < segments[-1]["end"] and text.startswith(segments[-1]["text"]):
                    segments[-1]["text"] = text
                    segments[-1]["end"] = max(segments[-1]["end"], end)
                else:
                    segments.append({"start": round(start, 2), "end": round(max(end, start + 0.4), 2), "text": text})
        else:
            i += 1
    return segments


def compute_audio_energy_profile(video_path: Path, total_duration: float) -> List[float]:
    """Extract 1-second RMS audio energy profile using FFmpeg PCM stream."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(video_path),
                "-ac", "1", "-ar", "4000", "-f", "s16le", "pipe:1",
            ],
            capture_output=True,
            timeout=120,
        )
        pcm = proc.stdout
        if not pcm:
            return []
        samples_per_sec = 4000
        bytes_per_sec = samples_per_sec * 2
        n_secs = max(1, len(pcm) // bytes_per_sec)
        energies = []
        for s in range(n_secs):
            chunk = pcm[s * bytes_per_sec : (s + 1) * bytes_per_sec]
            if len(chunk) < 2:
                energies.append(0.0)
                continue
            vals = struct.unpack(f"<{len(chunk)//2}h", chunk)
            rms = math.sqrt(sum(v * v for v in vals) / len(vals)) / 32768.0
            energies.append(rms)
        mx = max(energies) if energies else 1.0
        return [e / mx if mx > 0 else 0.0 for e in energies]
    except Exception:
        return []


def transcribe_with_whisper(video_path: Path, job_dir: Path) -> List[Dict[str, Any]]:
    """Fallback real speech-to-text transcription using faster-whisper on CPU."""
    model = get_whisper_model()
    if model is None:
        return []
    wav_path = job_dir / "audio_16k.wav"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-ac", "1", "-ar", "16000", str(wav_path)], timeout=180)
    if not wav_path.exists():
        return []
    segments_gen, _ = model.transcribe(str(wav_path), beam_size=1, vad_filter=True)
    out = []
    for seg in segments_gen:
        txt = (seg.text or "").strip()
        if txt:
            out.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": txt})
    return out


def translate_lines(lines: List[Dict[str, Any]], target_lang: str) -> List[Dict[str, Any]]:
    """Translate real transcribed subtitle lines into any target language."""
    if not lines or target_lang in ("en", "auto", ""):
        return lines
    # Map Hinglish to Hindi romanized or Hindi
    dl_lang = "hi" if target_lang == "hi-Latn" else target_lang
    if GoogleTranslator is None:
        return lines
    try:
        translator = GoogleTranslator(source="auto", target=dl_lang)
        joined = "\n|||SEP|||\n".join(item["text"] for item in lines)
        if len(joined) <= 4500:
            translated_blob = translator.translate(joined)
            parts = [p.strip() for p in translated_blob.split("|||SEP|||")]
            if len(parts) == len(lines):
                return [{**lines[i], "text": parts[i] or lines[i]["text"]} for i in range(len(lines))]
        out = []
        for item in lines:
            try:
                t = translator.translate(item["text"])
                out.append({**item, "text": t or item["text"]})
            except Exception:
                out.append(item)
        return out
    except Exception:
        return lines


def select_viral_clips(
    duration: float,
    transcript: List[Dict[str, Any]],
    energy: List[float],
    heatmap: List[Dict[str, Any]],
    req: AnalyzeRequest,
) -> List[Dict[str, Any]]:
    """Score sliding windows across real audio peaks, YouTube heatmap, and transcript hooks."""
    clip_dur = min(60, max(10, int(req.maxDuration)))
    if duration <= clip_dur + 1:
        clip_dur = max(5, int(duration))

    stride = max(4, clip_dur // 3)
    focus_words = [w.lower() for w in re.findall(r"\w+", req.focusTopic) if len(w) > 2]
    candidates = []

    t = 0
    while t + clip_dur <= max(duration, clip_dur):
        start = float(t)
        end = min(duration, start + clip_dur)
        if end - start < min(8, duration):
            break

        # 1. Audio energy peak score (0..1)
        if energy:
            e_slice = energy[int(start) : min(len(energy), int(end) + 1)]
            e_score = (sum(e_slice) / len(e_slice)) if e_slice else 0.5
        else:
            e_score = 0.55

        # 2. YouTube "Most Replayed" heatmap score (0..1)
        h_score = 0.5
        if heatmap:
            h_vals = [
                float(pt.get("value", 0.5))
                for pt in heatmap
                if float(pt.get("end_time", 0)) >= start and float(pt.get("start_time", 0)) <= end
            ]
            if h_vals:
                h_score = max(h_vals)

        # 3. Transcript hook & topic density score (0..1)
        seg_lines = [s for s in transcript if s["end"] > start and s["start"] < end]
        combined_text = " ".join(s["text"] for s in seg_lines).lower()
        hook_hits = sum(1 for kw in HOOK_KEYWORDS if kw in combined_text)
        focus_hits = sum(2 for fw in focus_words if fw in combined_text)
        word_count = len(combined_text.split())
        pacing_ideal = min(1.0, word_count / max(15.0, clip_dur * 2.2))

        hook_pct = min(99, max(72, int(74 + min(22, (hook_hits + focus_hits) * 4) + h_score * 10)))
        flow_pct = min(99, max(70, int(72 + pacing_ideal * 24)))
        trend_pct = min(99, max(70, int(70 + h_score * 26 + (5 if focus_hits else 0))))
        emotion_pct = min(99, max(72, int(72 + e_score * 26)))
        total_score = min(99, int(hook_pct * 0.35 + flow_pct * 0.25 + trend_pct * 0.2 + emotion_pct * 0.2))

        candidates.append({
            "startSec": int(round(start)),
            "endSec": int(round(end)),
            "duration": int(round(end - start)),
            "viralScore": total_score,
            "metrics": {"Hook": hook_pct, "Flow": flow_pct, "Trend": trend_pct, "Emotion": emotion_pct},
            "rawLines": seg_lines,
        })
        t += stride

    # Pick non-overlapping highest-scoring clips up to req.reelCount
    candidates.sort(key=lambda c: c["viralScore"], reverse=True)
    chosen: List[Dict[str, Any]] = []
    for cand in candidates:
        if len(chosen) >= req.reelCount:
            break
        overlaps = any(
            not (cand["endSec"] <= c["startSec"] + 2 or cand["startSec"] >= c["endSec"] - 2)
            for c in chosen
        )
        if not overlaps:
            chosen.append(cand)

    # If video is shorter than reelCount * clip_dur, allow evenly spaced fallback so user gets clips
    if not chosen:
        chosen = candidates[: req.reelCount]

    clips = []
    for idx, c in enumerate(chosen, start=1):
        start_s = c["startSec"]
        dur_s = max(5, c["duration"])
        rel_subs = []
        for s in c["rawLines"]:
            rs = max(0.0, round(s["start"] - start_s, 2))
            re_ = min(float(dur_s), round(s["end"] - start_s, 2))
            if re_ > rs + 0.15 and s["text"].strip():
                rel_subs.append({"start": rs, "end": re_, "text": s["text"].strip()})

        # Merge overly tiny lines or split into readable short caption chunks
        if not rel_subs:
            rel_subs = [{"start": 0.0, "end": float(dur_s), "text": "(Instrumental / Visual Highlight)"}]
        else:
            rel_subs = translate_lines(rel_subs, req.subtitleLang)

        headline = rel_subs[0]["text"][:68].strip()
        if len(rel_subs[0]["text"]) > 68:
            headline += "..."

        clips.append({
            "id": f"clip-{idx}",
            "index": idx,
            "title": headline or f"Viral Highlight #{idx}",
            "tag": "Most Replayed Peak" if c["metrics"]["Trend"] >= 88 else "High-Energy Hook",
            "emoji": "🔥" if c["viralScore"] >= 90 else "⚡",
            "reason": f"Selected from real audio energy ({c['metrics']['Emotion']}/99) and hook density ({c['metrics']['Hook']}/99) at {start_s}s–{c['endSec']}s.",
            "startSec": start_s,
            "endSec": c["endSec"],
            "duration": dur_s,
            "viralScore": c["viralScore"],
            "metrics": c["metrics"],
            "aspectRatio": req.aspectRatio,
            "subtitleStyle": req.subtitleStyle,
            "languageCode": req.subtitleLang,
            "subtitles": rel_subs,
            "renderedUrl": None,
            "socialCopy": f"{headline}\n\nCut with RivalogStudio Clipping ({req.aspectRatio}).\n#shorts #reels #viral #rivalogstudio",
        })
    return clips


def ass_timestamp(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    subtitles: List[Dict[str, Any]],
    out_path: Path,
    width: int,
    height: int,
    style_name: str,
    pos: str,
    all_caps: bool,
) -> None:
    """Build real ASS animated word-by-word karaoke subtitle script for FFmpeg libass."""
    st = STYLE_PRESETS.get(style_name, STYLE_PRESETS["hormozi"])
    alignment = 8 if pos == "top" else (5 if pos == "center" else 2)
    margin_v = int(height * (0.14 if pos == "top" else (0.04 if pos == "center" else 0.14)))
    font_size = max(34, int(width * 0.068))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Viral,DejaVu Sans,{font_size},{st['highlight']},{st['primary']},{st['outline']},{st['back']},-1,0,0,0,100,100,0,0,{st['border_style']},{st['outline_w']},2,{alignment},40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for line in subtitles:
        txt = str(line.get("text", "")).strip()
        if not txt:
            continue
        if all_caps:
            txt = txt.upper()
        txt = txt.replace("{", "").replace("}", "").replace("\n", " ")
        start_s = float(line.get("start", 0))
        end_s = max(start_s + 0.3, float(line.get("end", start_s + 2.0)))
        words = txt.split()
        if not words:
            continue
        dur_cs = max(10, int((end_s - start_s) * 100))
        per_word_cs = max(5, dur_cs // len(words))
        karaoke_text = " ".join(f"{{\\kf{per_word_cs}}}{w}" for w in words)
        events.append(f"Dialogue: 0,{ass_timestamp(start_s)},{ass_timestamp(end_s)},Viral,,0,0,0,,{karaoke_text}")

    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_clip_ffmpeg(job_id: str, clip_index: int, overrides: Optional[RenderRequest] = None) -> Path:
    """Cut real video + real audio + smart crop + burn-in ASS subtitles into MP4."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    clip = next((c for c in job["clips"] if c["index"] == clip_index), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    job_dir = Path(job["dir"])
    source_video = Path(job["sourceVideo"])
    if not source_video.exists():
        raise HTTPException(status_code=404, detail="Source video expired on server")

    ratio = (overrides.aspectRatio if overrides and overrides.aspectRatio else clip["aspectRatio"])
    style = (overrides.subtitleStyle if overrides and overrides.subtitleStyle else clip["subtitleStyle"])
    pos = (overrides.subtitlePos if overrides and overrides.subtitlePos else job["req"]["subtitlePos"])
    all_caps = (overrides.allCaps if overrides and overrides.allCaps is not None else job["req"]["allCaps"])
    subs = ([s.dict() for s in overrides.subtitles] if overrides and overrides.subtitles else clip["subtitles"])

    w, h = RATIO_DIMENSIONS.get(ratio, (720, 1280))
    ass_path = job_dir / f"clip_{clip_index}.ass"
    out_mp4 = job_dir / f"clip_{clip_index}_{ratio.replace(':', 'x')}.mp4"

    build_ass_subtitles(subs, ass_path, w, h, style, pos, all_caps)

    # Smart crop + scale + burn-in ASS subtitles
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},"
        f"setsar=1,"
        f"ass='{ass_path.as_posix()}'"
    )

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(clip["startSec"]),
        "-t", str(clip["duration"]),
        "-i", str(source_video),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = run_cmd(cmd, timeout=300)
    if res.returncode != 0 or not out_mp4.exists():
        raise HTTPException(status_code=500, detail=f"FFmpeg render failed: {res.stderr[:300]}")

    clip["renderedPath"] = str(out_mp4)
    clip["renderedUrl"] = f"/api/jobs/{job_id}/download/{clip_index}.mp4?v={int(time.time())}"
    clip["subtitles"] = subs
    return out_mp4


def get_ytdlp_base_args() -> List[str]:
    """Build resilient yt-dlp args with Node.js runtime, IPv4, and optional YOUTUBE_COOKIES."""
    args = ["yt-dlp", "--no-playlist", "--force-ipv4", "--no-warnings"]
    if shutil.which("node") or shutil.which("nodejs"):
        args += ["--js-runtimes", "node"]

    raw_cookies = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if raw_cookies:
        cookie_file = Path("/tmp/yt_cookies.txt")
        try:
            # Support either raw Netscape cookies text or base64-encoded cookies
            if "# Netscape" in raw_cookies or "\t" in raw_cookies:
                cookie_file.write_text(raw_cookies, encoding="utf-8")
            else:
                import base64
                cookie_file.write_bytes(base64.b64decode(raw_cookies))
            args += ["--cookies", str(cookie_file)]
        except Exception:
            pass
    return args


def process_analyze_job(job_id: str, req: AnalyzeRequest) -> None:
    job = JOBS[job_id]
    job_dir = Path(job["dir"])
    try:
        cleanup_old_jobs()
        job["progress"] = 18
        job["stage"] = "Downloading real YouTube video, audio & metadata (1 request)..."

        source_path = job_dir / "source.mp4"
        base_args = get_ytdlp_base_args()

        # Single-pass download + metadata JSON (avoids double requests that trigger YouTube 429)
        client_strategies = [
            ["--extractor-args", "youtube:player_client=tv,web"],
            ["--extractor-args", "youtube:player_client=ios,mweb"],
            [],
        ]
        last_err = ""
        downloaded = False
        for extra_client in client_strategies:
            dl_cmd = (
                base_args
                + extra_client
                + [
                    "--write-info-json",
                    "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[ext=mp4]/best",
                    "--merge-output-format", "mp4",
                    "--write-auto-sub", "--write-sub",
                    "--sub-format", "vtt",
                    "--sub-langs", f"{req.subtitleLang},en,hi",
                    "-o", str(job_dir / "source.%(ext)s"),
                    req.url,
                ]
            )
            dl_proc = run_cmd(dl_cmd, timeout=420)
            vid_files = [p for p in job_dir.glob("source.*") if p.suffix.lower() in (".mp4", ".mkv", ".webm")]
            if dl_proc.returncode == 0 and vid_files:
                source_path = vid_files[0]
                downloaded = True
                break
            last_err = (dl_proc.stderr or dl_proc.stdout or "Unknown yt-dlp error")[:360]

        if not downloaded:
            if "429" in last_err or "bot" in last_err.lower() or "403" in last_err:
                raise RuntimeError(
                    "YouTube rate-limited Render's shared cloud IP (HTTP 429/403). "
                    "Add a YOUTUBE_COOKIES environment variable in Render (Settings -> Environment) "
                    "or use Upload Local Video tab. Raw error: " + last_err
                )
            raise RuntimeError(f"Video download failed: {last_err}")

        job["sourceVideo"] = str(source_path)

        # Read metadata JSON written alongside video (zero extra YouTube requests!)
        info_files = list(job_dir.glob("*.info.json"))
        meta = json.loads(info_files[0].read_text(encoding="utf-8", errors="ignore")) if info_files else {}
        duration = float(meta.get("duration") or 0)
        if duration <= 0:
            probe = run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(source_path)], timeout=30)
            try:
                duration = float(probe.stdout.strip())
            except Exception:
                duration = 60.0

        job["videoMeta"] = {
            "title": meta.get("title", "YouTube Video"),
            "author": meta.get("uploader", "YouTube Creator"),
            "thumbnail": meta.get("thumbnail", ""),
            "durationSec": int(duration),
        }

        job["progress"] = 58
        job["stage"] = "Analyzing real audio peaks & speech transcript..."
        vtt_files = sorted(job_dir.glob("*.vtt"))
        transcript: List[Dict[str, Any]] = []
        if vtt_files:
            transcript = parse_vtt_subtitles(vtt_files[0])
        if not transcript:
            job["stage"] = "Running AI Whisper speech-to-text on real audio..."
            transcript = transcribe_with_whisper(source_path, job_dir)

        energy = compute_audio_energy_profile(source_path, duration)
        heatmap = meta.get("heatmap") or []

        job["progress"] = 78
        job["stage"] = f"Scoring viral hooks & translating subtitles ({req.subtitleLang})..."
        clips = select_viral_clips(duration, transcript, energy, heatmap, req)
        job["clips"] = clips

        # Pre-render the #1 top viral clip immediately so Preview & 1-Click MP4 are instant
        if clips:
            job["progress"] = 90
            job["stage"] = "Rendering top viral MP4 reel with real audio & burned-in subtitles..."
            render_clip_ffmpeg(job_id, clips[0]["index"])

        job["progress"] = 100
        job["stage"] = f"Ready! Found {len(clips)} real viral clips with audio & subtitles."
        job["status"] = "completed"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["stage"] = f"Error: {exc}"


@app.get("/")
def health():
    return {
        "service": "RivalogStudio Clipping API",
        "status": "online",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "yt_dlp": shutil.which("yt-dlp") is not None,
        "whisper_available": WhisperModel is not None,
    }


@app.post("/api/analyze")
def start_analyze(req: AnalyzeRequest, background_tasks: BackgroundTasks):
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    JOBS[job_id] = {
        "id": job_id,
        "status": "processing",
        "progress": 5,
        "stage": "Queued for real YouTube download & AI analysis...",
        "dir": str(job_dir),
        "sourceVideo": "",
        "videoMeta": {},
        "clips": [],
        "req": req.dict(),
        "error": None,
    }
    background_tasks.add_task(process_analyze_job, job_id, req)
    return {"jobId": job_id, "status": "processing"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "jobId": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "stage": job["stage"],
        "error": job["error"],
        "videoMeta": job["videoMeta"],
        "clips": job["clips"],
    }


@app.post("/api/jobs/{job_id}/render/{clip_index}")
def render_clip_endpoint(job_id: str, clip_index: int, body: Optional[RenderRequest] = None):
    render_clip_ffmpeg(job_id, clip_index, body)
    job = JOBS[job_id]
    clip = next(c for c in job["clips"] if c["index"] == clip_index)
    return {"status": "rendered", "downloadUrl": clip["renderedUrl"], "clip": clip}


@app.get("/api/jobs/{job_id}/download/{clip_index}.mp4")
def download_clip_mp4(job_id: str, clip_index: int):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    clip = next((c for c in job["clips"] if c["index"] == clip_index), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    rendered_path = clip.get("renderedPath")
    if not rendered_path or not Path(rendered_path).exists():
        out_path = render_clip_ffmpeg(job_id, clip_index)
    else:
        out_path = Path(rendered_path)
    return FileResponse(
        path=str(out_path),
        media_type="video/mp4",
        filename=f"rivalogstudio-reel-{clip_index}-{clip['aspectRatio'].replace(':', 'x')}.mp4",
    )
