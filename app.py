import base64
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

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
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

try:
    from pytubefix import YouTube as PyTubeFix
except Exception:
    PyTubeFix = None

# =============================================================================
# RIVALOGSTUDIO CLIPPING — REAL VIDEO, AUDIO & WHISPER AI CLIPPING ENGINE v3.0
# =============================================================================
# • Real YouTube & Livestream Download (yt-dlp + Node.js + pytubefix fallback)
# • Real Local MP4/WebM/MOV Upload Processing (/api/analyze-upload)
# • 100% Real Spoken Audio Transcription via faster-whisper (word timestamps)
# • Zero Fake/Invented Stories — Subtitles = Exact Spoken Words (translated
#   only if user picks a different subtitle language, keeping original audio!)
# • Ssemble-Inspired Hook Title Banner + CTA Overlay + 6 Animated ASS Styles
# • Real FFmpeg H.264 + Original AAC Audio Cutting (9:16, 1:1, 4:5, 16:9)
# =============================================================================

JOBS_ROOT = Path("/tmp/rivalog_jobs")
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="RivalogStudio Clipping API v3",
    description="Real YouTube & Uploaded Video AI Clipper (yt-dlp + pytubefix + Whisper + FFmpeg)",
    version="3.0.0",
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
    "kya", "kyun", "sach", "galti", "bhai", "dekho", "suno",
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
    subtitleLang: str = Field(default="original")
    subtitlePos: str = Field(default="bottom")
    autoEmoji: bool = True
    allCaps: bool = True
    autoReframe: bool = True
    focusTopic: str = ""
    hookTitleBanner: bool = False
    ctaOverlay: str = ""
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
    allCaps: Optional[bool] = None
    hookTitleBanner: Optional[bool] = None
    ctaOverlay: Optional[str] = None
    subtitles: Optional[List[SubtitleLine]] = None


def cleanup_old_jobs(max_age_sec: int = 2400) -> None:
    now = time.time()
    for job_dir in JOBS_ROOT.iterdir():
        if job_dir.is_dir():
            try:
                if now - job_dir.stat().st_mtime > max_age_sec:
                    shutil.rmtree(job_dir, ignore_errors=True)
            except Exception:
                pass


def run_cmd(cmd: List[str], timeout: int = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"Timed out after {timeout}s")


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None and WhisperModel is not None:
        # tiny + int8 fits cleanly inside 512MB Render Free RAM and runs fast on CPU
        WHISPER_MODEL = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            download_root="/tmp/.whisper",
        )
    return WHISPER_MODEL


def probe_duration(video_path: Path) -> float:
    res = run_cmd(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
        timeout=25,
    )
    try:
        d = float(res.stdout.strip())
        if d > 0:
            return d
    except Exception:
        pass
    return 60.0


def compute_audio_energy_profile(video_path: Path) -> List[float]:
    """Extract 1-second RMS audio energy profile using FFmpeg PCM stream."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video_path), "-ac", "1", "-ar", "4000", "-f", "s16le", "pipe:1"],
            capture_output=True,
            timeout=90,
        )
        pcm = proc.stdout
        if not pcm:
            return []
        bytes_per_sec = 4000 * 2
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


def transcribe_real_audio(video_path: Path, job_dir: Path) -> Dict[str, Any]:
    """Transcribe ACTUAL spoken words from the video's audio track using faster-whisper."""
    model = get_whisper_model()
    if model is None:
        return {"language": "en", "segments": []}

    wav_path = job_dir / "audio_16k.wav"
    run_cmd(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_path)],
        timeout=120,
    )
    if not wav_path.exists():
        return {"language": "en", "segments": []}

    segments_gen, info = model.transcribe(
        str(wav_path),
        beam_size=1,
        vad_filter=True,
        word_timestamps=True,
    )
    detected_lang = getattr(info, "language", "en") or "en"

    # Chunk spoken words into crisp, viral 4-6 word subtitle lines with exact timestamps
    lines: List[Dict[str, Any]] = []
    for seg in segments_gen:
        words = getattr(seg, "words", None)
        if words:
            buf = []
            for w in words:
                txt = (w.word or "").strip()
                if not txt:
                    continue
                buf.append((float(w.start), float(w.end), txt))
                if len(buf) >= 5 or txt.endswith((".", "!", "?", "।")):
                    lines.append({
                        "start": round(buf[0][0], 2),
                        "end": round(max(buf[-1][1], buf[0][0] + 0.35), 2),
                        "text": " ".join(item[2] for item in buf),
                    })
                    buf = []
            if buf:
                lines.append({
                    "start": round(buf[0][0], 2),
                    "end": round(max(buf[-1][1], buf[0][0] + 0.35), 2),
                    "text": " ".join(item[2] for item in buf),
                })
        else:
            txt = (seg.text or "").strip()
            if txt:
                lines.append({
                    "start": round(float(seg.start), 2),
                    "end": round(max(float(seg.end), float(seg.start) + 0.4), 2),
                    "text": txt,
                })

    try:
        wav_path.unlink(missing_ok=True)
    except Exception:
        pass
    return {"language": detected_lang, "segments": lines}


def translate_spoken_lines(lines: List[Dict[str, Any]], detected_lang: str, target_lang: str) -> List[Dict[str, Any]]:
    """Translate ONLY the real spoken lines if the user picked a different subtitle language."""
    if not lines or target_lang in ("original", "auto", ""):
        return lines
    if target_lang == detected_lang:
        return lines
    if GoogleTranslator is None:
        return lines
    dl_lang = "hi" if target_lang == "hi-Latn" else target_lang
    if dl_lang == detected_lang:
        return lines
    try:
        translator = GoogleTranslator(source="auto", target=dl_lang)
        joined = "\n|||SEP|||\n".join(item["text"] for item in lines)
        if len(joined) <= 4400:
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
    detected_lang: str,
    energy: List[float],
    heatmap: List[Dict[str, Any]],
    req: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Pick the top non-overlapping viral clips using real audio energy + real spoken transcript + heatmap."""
    clip_dur = min(60, max(10, int(req["maxDuration"])))
    if duration <= clip_dur + 1:
        clip_dur = max(3, int(round(duration)))

    stride = max(3, clip_dur // 3)
    focus_words = [w.lower() for w in re.findall(r"\w+", req.get("focusTopic", "")) if len(w) > 2]
    candidates = []

    t = 0.0
    while t < max(1.0, duration - min(4.0, clip_dur * 0.4)):
        start = float(t)
        end = min(duration, start + clip_dur)
        if end - start < min(5.0, duration):
            break

        # 1. Real Audio Energy (speech + excitement peaks)
        if energy:
            e_slice = energy[int(start) : min(len(energy), int(end) + 1)]
            e_score = (sum(e_slice) / len(e_slice)) if e_slice else 0.5
        else:
            e_score = 0.55

        # 2. YouTube "Most Replayed" heatmap (if present)
        h_score = 0.5
        if heatmap:
            h_vals = [
                float(pt.get("value", 0.5))
                for pt in heatmap
                if float(pt.get("end_time", 0)) >= start and float(pt.get("start_time", 0)) <= end
            ]
            if h_vals:
                h_score = max(h_vals)

        # 3. Real Spoken Transcript Density & Hook Keywords
        seg_lines = [s for s in transcript if s["end"] > start and s["start"] < end]
        combined_text = " ".join(s["text"] for s in seg_lines).lower()
        hook_hits = sum(1 for kw in HOOK_KEYWORDS if kw in combined_text)
        focus_hits = sum(3 for fw in focus_words if fw in combined_text)
        word_count = len(combined_text.split())
        speech_density = min(1.0, word_count / max(10.0, (end - start) * 2.0))

        hook_pct = min(99, max(70, int(72 + min(22, (hook_hits + focus_hits) * 4) + h_score * 8)))
        flow_pct = min(99, max(68, int(68 + speech_density * 28)))
        trend_pct = min(99, max(70, int(70 + h_score * 25 + (6 if focus_hits else 0))))
        emotion_pct = min(99, max(70, int(70 + e_score * 28)))
        total_score = min(99, int(hook_pct * 0.35 + flow_pct * 0.25 + trend_pct * 0.2 + emotion_pct * 0.2))

        candidates.append({
            "startSec": round(start, 2),
            "endSec": round(end, 2),
            "duration": max(3, int(round(end - start))),
            "viralScore": total_score,
            "metrics": {"Hook": hook_pct, "Flow": flow_pct, "Trend": trend_pct, "Emotion": emotion_pct},
            "rawLines": seg_lines,
        })
        if end >= duration:
            break
        t += stride

    candidates.sort(key=lambda c: c["viralScore"], reverse=True)
    chosen: List[Dict[str, Any]] = []
    max_reels = int(req["reelCount"])
    for cand in candidates:
        if len(chosen) >= max_reels:
            break
        overlaps = any(
            not (cand["endSec"] <= c["startSec"] + 1.5 or cand["startSec"] >= c["endSec"] - 1.5)
            for c in chosen
        )
        if not overlaps:
            chosen.append(cand)

    if not chosen and candidates:
        chosen = [candidates[0]]

    clips = []
    for idx, c in enumerate(chosen, start=1):
        start_s = c["startSec"]
        dur_s = c["duration"]
        rel_subs = []
        for s in c["rawLines"]:
            rs = max(0.0, round(s["start"] - start_s, 2))
            re_ = min(float(dur_s), round(s["end"] - start_s, 2))
            if re_ > rs + 0.12 and s["text"].strip():
                rel_subs.append({"start": rs, "end": re_, "text": s["text"].strip()})

        # Translate ONLY real spoken words if user chose another subtitle language
        if rel_subs:
            rel_subs = translate_spoken_lines(rel_subs, detected_lang, req.get("subtitleLang", "original"))

        # Title derived from ACTUAL spoken words (never fake stories!)
        headline = rel_subs[0]["text"][:68].strip() if rel_subs else f"Viral Highlight #{idx} ({int(start_s)}s–{int(c['endSec'])}s)"
        if rel_subs and len(rel_subs[0]["text"]) > 68:
            headline += "..."

        clips.append({
            "id": f"clip-{idx}",
            "index": idx,
            "title": headline,
            "tag": "High-Energy Speech Peak" if rel_subs else "Action / Visual Peak",
            "emoji": "🔥" if c["viralScore"] >= 90 else "⚡",
            "reason": f"Real audio energy ({c['metrics']['Emotion']}/99) & speech pacing ({c['metrics']['Flow']}/99) from {int(start_s)}s to {int(c['endSec'])}s (detected speech: {detected_lang.upper()}).",
            "startSec": start_s,
            "endSec": c["endSec"],
            "duration": dur_s,
            "viralScore": c["viralScore"],
            "metrics": c["metrics"],
            "aspectRatio": req["aspectRatio"],
            "subtitleStyle": req["subtitleStyle"],
            "languageCode": req.get("subtitleLang", "original"),
            "subtitles": rel_subs,
            "renderedUrl": None,
            "socialCopy": f"{headline}\n\nCut with RivalogStudio Clipping ({req['aspectRatio']}).\n#shorts #reels #viral #rivalogstudio",
        })
    return clips


def ass_timestamp(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = min(99, int(round((sec - int(sec)) * 100)))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    subtitles: List[Dict[str, Any]],
    out_path: Path,
    width: int,
    height: int,
    style_name: str,
    pos: str,
    all_caps: bool,
    hook_title: str = "",
    cta_text: str = "",
    clip_dur: float = 15.0,
) -> None:
    """Build ASS animated word-by-word subtitle file from REAL spoken words only."""
    st = STYLE_PRESETS.get(style_name, STYLE_PRESETS["hormozi"])
    alignment = 8 if pos == "top" else (5 if pos == "center" else 2)
    margin_v = int(height * (0.14 if pos == "top" else (0.04 if pos == "center" else 0.14)))
    font_size = max(34, int(width * 0.068))
    hook_size = max(28, int(width * 0.052))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Viral,DejaVu Sans,{font_size},{st['highlight']},{st['primary']},{st['outline']},{st['back']},-1,0,0,0,100,100,0,0,{st['border_style']},{st['outline_w']},2,{alignment},40,40,{margin_v},1
Style: HookTop,DejaVu Sans,{hook_size},&H0038E0FD,&H00FFFFFF,&H00000000,&HB0000000,-1,0,0,0,100,100,0,0,3,3,1,8,36,36,{int(height*0.07)},1
Style: CtaEnd,DejaVu Sans,{hook_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&HB07C3AED,-1,0,0,0,100,100,0,0,3,3,1,2,36,36,{int(height*0.06)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    if hook_title.strip():
        clean_hook = hook_title.strip().replace("{", "").replace("}", "")[:55]
        events.append(f"Dialogue: 1,{ass_timestamp(0)},{ass_timestamp(min(3.5, clip_dur))},HookTop,,0,0,0,,{clean_hook}")

    if cta_text.strip() and clip_dur > 4:
        clean_cta = cta_text.strip().replace("{", "").replace("}", "")[:45]
        events.append(f"Dialogue: 1,{ass_timestamp(max(0, clip_dur - 3.0))},{ass_timestamp(clip_dur)},CtaEnd,,0,0,0,,{clean_cta}")

    for line in subtitles:
        txt = str(line.get("text", "")).strip()
        if not txt:
            continue
        if all_caps:
            txt = txt.upper()
        txt = txt.replace("{", "").replace("}", "").replace("\n", " ")
        start_s = float(line.get("start", 0))
        end_s = max(start_s + 0.25, float(line.get("end", start_s + 2.0)))
        words = txt.split()
        if not words:
            continue
        dur_cs = max(10, int((end_s - start_s) * 100))
        per_word_cs = max(5, dur_cs // len(words))
        karaoke_text = " ".join(f"{{\\kf{per_word_cs}}}{w}" for w in words)
        events.append(f"Dialogue: 0,{ass_timestamp(start_s)},{ass_timestamp(end_s)},Viral,,0,0,0,,{karaoke_text}")

    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_clip_ffmpeg(job_id: str, clip_index: int, overrides: Optional[RenderRequest] = None) -> Path:
    """Cut exact segment with REAL original video + REAL original audio + burned-in spoken subtitles."""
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

    ratio = overrides.aspectRatio if overrides and overrides.aspectRatio else clip["aspectRatio"]
    style = overrides.subtitleStyle if overrides and overrides.subtitleStyle else clip["subtitleStyle"]
    pos = overrides.subtitlePos if overrides and overrides.subtitlePos else job["req"]["subtitlePos"]
    all_caps = overrides.allCaps if overrides and overrides.allCaps is not None else job["req"]["allCaps"]
    subs = [s.dict() for s in overrides.subtitles] if overrides and overrides.subtitles is not None else clip["subtitles"]
    use_hook = overrides.hookTitleBanner if overrides and overrides.hookTitleBanner is not None else job["req"].get("hookTitleBanner", False)
    cta_text = overrides.ctaOverlay if overrides and overrides.ctaOverlay is not None else job["req"].get("ctaOverlay", "")

    w, h = RATIO_DIMENSIONS.get(ratio, (720, 1280))
    out_mp4 = job_dir / f"clip_{clip_index}_{ratio.replace(':', 'x')}.mp4"

    vf_parts = [
        f"scale={w}:{h}:force_original_aspect_ratio=increase",
        f"crop={w}:{h}",
        "setsar=1",
    ]
    if subs or use_hook or cta_text:
        ass_path = job_dir / f"clip_{clip_index}.ass"
        build_ass_subtitles(
            subs,
            ass_path,
            w,
            h,
            style,
            pos,
            all_caps,
            hook_title=(clip["title"] if use_hook else ""),
            cta_text=cta_text,
            clip_dur=float(clip["duration"]),
        )
        vf_parts.append(f"ass='{ass_path.as_posix()}'")

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(clip["startSec"]),
        "-t", str(clip["duration"]),
        "-i", str(source_video),
        "-vf", ",".join(vf_parts),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = run_cmd(cmd, timeout=240)
    if res.returncode != 0 or not out_mp4.exists():
        raise HTTPException(status_code=500, detail=f"FFmpeg render failed: {res.stderr[:300]}")

    clip["renderedPath"] = str(out_mp4)
    clip["renderedUrl"] = f"/api/jobs/{job_id}/download/{clip_index}.mp4?v={int(time.time())}"
    clip["subtitles"] = subs
    return out_mp4


def get_ytdlp_base_args() -> List[str]:
    args = ["yt-dlp", "--no-playlist", "--force-ipv4", "--no-warnings", "--socket-timeout", "20", "--retries", "2"]
    if shutil.which("node") or shutil.which("nodejs"):
        args += ["--js-runtimes", "node"]
    proxy = os.environ.get("YT_PROXY", "").strip()
    if proxy:
        args += ["--proxy", proxy]
    raw_cookies = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if raw_cookies:
        cookie_file = Path("/tmp/yt_cookies.txt")
        try:
            if "# Netscape" in raw_cookies or "\t" in raw_cookies:
                cookie_file.write_text(raw_cookies, encoding="utf-8")
            else:
                cookie_file.write_bytes(base64.b64decode(raw_cookies))
            args += ["--cookies", str(cookie_file)]
        except Exception:
            pass
    return args


def download_youtube_source(url: str, job_dir: Path, job: Dict[str, Any]) -> Dict[str, Any]:
    """Download real YouTube video + audio fast with yt-dlp + pytubefix fallback (never hangs at 18%)."""
    base_args = get_ytdlp_base_args()
    strategies = [
        ("yt-dlp (android/web)", ["--extractor-args", "youtube:player_client=android,web"]),
        ("yt-dlp (tv/ios)", ["--extractor-args", "youtube:player_client=tv,ios"]),
        ("yt-dlp (default)", []),
    ]
    last_err = ""
    for idx, (label, extra) in enumerate(strategies):
        job["progress"] = 16 + idx * 6
        job["stage"] = f"Downloading YouTube video & audio via {label}..."
        dl_cmd = (
            base_args
            + extra
            + [
                "--write-info-json",
                "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[ext=mp4]/best",
                "--merge-output-format", "mp4",
                "-o", str(job_dir / "source.%(ext)s"),
                url,
            ]
        )
        proc = run_cmd(dl_cmd, timeout=90)
        vid_files = [p for p in job_dir.glob("source.*") if p.suffix.lower() in (".mp4", ".mkv", ".webm")]
        if proc.returncode == 0 and vid_files:
            info_files = list(job_dir.glob("*.info.json"))
            meta = json.loads(info_files[0].read_text(encoding="utf-8", errors="ignore")) if info_files else {}
            return {"path": vid_files[0], "meta": meta}
        last_err = (proc.stderr or proc.stdout or "yt-dlp failed")[:280]

    # Fallback: pytubefix (often succeeds on cloud IPs when yt-dlp gets 403/429)
    if PyTubeFix is not None:
        for client in ("WEB", "ANDROID", "IOS"):
            try:
                job["progress"] = 36
                job["stage"] = f"Trying alternate YouTube stream extractor ({client})..."
                yt = PyTubeFix(url, client=client)
                stream = yt.streams.filter(progressive=True, file_extension="mp4").order_by("resolution").desc().first()
                if not stream:
                    stream = yt.streams.filter(file_extension="mp4").order_by("resolution").desc().first()
                if stream:
                    out_file = stream.download(output_path=str(job_dir), filename="source.mp4")
                    if out_file and Path(out_file).exists():
                        return {
                            "path": Path(out_file),
                            "meta": {
                                "title": yt.title or "YouTube Video",
                                "uploader": yt.author or "YouTube Creator",
                                "thumbnail": yt.thumbnail_url or "",
                                "duration": yt.length or 0,
                                "heatmap": [],
                            },
                        }
            except Exception as exc:
                last_err = str(exc)[:280]

    raise RuntimeError(
        "YouTube blocked Render's shared cloud IP (HTTP 429/403). "
        "Two instant fixes: (1) Add YOUTUBE_COOKIES in Render → Environment, OR "
        "(2) Upload the MP4 in the 'Upload Local Video' tab — it runs the exact same real Whisper AI speech-to-text & FFmpeg viral cutter with original audio! "
        f"Detail: {last_err}"
    )


def run_shared_video_pipeline(job_id: str, source_path: Path, meta: Dict[str, Any], req: Dict[str, Any]) -> None:
    """Shared real AI pipeline for BOTH YouTube downloads and uploaded MP4 files."""
    job = JOBS[job_id]
    job_dir = Path(job["dir"])
    job["sourceVideo"] = str(source_path)

    duration = float(meta.get("duration") or 0)
    if duration <= 0:
        duration = probe_duration(source_path)

    job["videoMeta"] = {
        "title": meta.get("title") or source_path.name,
        "author": meta.get("uploader") or "Uploaded Video",
        "thumbnail": meta.get("thumbnail") or "",
        "durationSec": int(duration),
    }

    job["progress"] = 52
    job["stage"] = "Listening to real audio & transcribing exact spoken words (Whisper AI)..."
    tr = transcribe_real_audio(source_path, job_dir)
    transcript = tr["segments"]
    detected_lang = tr["language"]

    job["progress"] = 72
    job["stage"] = "Analyzing vocal energy peaks & selecting top viral moments..."
    energy = compute_audio_energy_profile(source_path)
    heatmap = meta.get("heatmap") or []

    clips = select_viral_clips(duration, transcript, detected_lang, energy, heatmap, req)
    job["clips"] = clips

    if clips:
        job["progress"] = 88
        job["stage"] = "Cutting #1 viral clip with real audio & exact spoken subtitles (FFmpeg)..."
        render_clip_ffmpeg(job_id, clips[0]["index"])

    job["progress"] = 100
    job["stage"] = f"Done! Cut {len(clips)} viral clips with real audio & exact spoken subtitles."
    job["status"] = "completed"


def process_youtube_job(job_id: str, req: AnalyzeRequest) -> None:
    job = JOBS[job_id]
    job_dir = Path(job["dir"])
    try:
        cleanup_old_jobs()
        dl = download_youtube_source(req.url, job_dir, job)
        run_shared_video_pipeline(job_id, dl["path"], dl["meta"], req.dict())
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["stage"] = f"Error: {exc}"


def process_upload_job(job_id: str, source_path: Path, filename: str, req_dict: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    try:
        cleanup_old_jobs()
        run_shared_video_pipeline(job_id, source_path, {"title": filename, "uploader": "Local Upload"}, req_dict)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["stage"] = f"Error: {exc}"


@app.get("/")
def health():
    return {
        "service": "RivalogStudio Clipping API v3",
        "status": "online",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "yt_dlp": shutil.which("yt-dlp") is not None,
        "nodejs": (shutil.which("node") or shutil.which("nodejs")) is not None,
        "pytubefix": PyTubeFix is not None,
        "whisper_available": WhisperModel is not None,
        "cookies_configured": bool(os.environ.get("YOUTUBE_COOKIES", "").strip()),
    }


@app.post("/api/analyze")
def start_youtube_analyze(req: AnalyzeRequest, background_tasks: BackgroundTasks):
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    JOBS[job_id] = {
        "id": job_id,
        "status": "processing",
        "progress": 8,
        "stage": "Starting YouTube video & audio download...",
        "dir": str(job_dir),
        "sourceVideo": "",
        "videoMeta": {},
        "clips": [],
        "req": req.dict(),
        "error": None,
    }
    background_tasks.add_task(process_youtube_job, job_id, req)
    return {"jobId": job_id, "status": "processing"}


@app.post("/api/analyze-upload")
async def start_upload_analyze(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    reelCount: int = Form(10),
    maxDuration: int = Form(30),
    aspectRatio: str = Form("9:16"),
    subtitleStyle: str = Form("hormozi"),
    subtitleLang: str = Form("original"),
    subtitlePos: str = Form("bottom"),
    allCaps: bool = Form(True),
    autoReframe: bool = Form(True),
    focusTopic: str = Form(""),
    hookTitleBanner: bool = Form(False),
    ctaOverlay: str = Form(""),
):
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "upload.mp4").suffix or ".mp4"
    source_path = job_dir / f"source{ext}"

    with source_path.open("wb") as out_f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)

    req_dict = {
        "reelCount": min(25, max(1, reelCount)),
        "maxDuration": min(60, max(10, maxDuration)),
        "aspectRatio": aspectRatio,
        "subtitleStyle": subtitleStyle,
        "subtitleLang": subtitleLang,
        "subtitlePos": subtitlePos,
        "allCaps": allCaps,
        "autoReframe": autoReframe,
        "focusTopic": focusTopic,
        "hookTitleBanner": hookTitleBanner,
        "ctaOverlay": ctaOverlay,
    }
    JOBS[job_id] = {
        "id": job_id,
        "status": "processing",
        "progress": 30,
        "stage": "Uploaded! Starting Whisper AI speech-to-text on your real audio...",
        "dir": str(job_dir),
        "sourceVideo": str(source_path),
        "videoMeta": {"title": file.filename or "Uploaded Video", "author": "Local Upload"},
        "clips": [],
        "req": req_dict,
        "error": None,
    }
    background_tasks.add_task(process_upload_job, job_id, source_path, file.filename or "Uploaded Video", req_dict)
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
