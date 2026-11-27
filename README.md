---
title: RivalogStudio Clipping Backend
emoji: ✂️
colorFrom: purple
colorTo: cyan
sdk: docker
app_port: 7860
---

# RivalogStudio Clipping — Real Video Processing Engine

This Dockerized FastAPI backend powers real YouTube video & livestream downloading (`yt-dlp`), real audio peak & YouTube Most-Replayed heatmap scoring, real speech-to-text transcription (`faster-whisper` + timed YouTube captions), 35+ language subtitle translation (`deep-translator`), and real `FFmpeg` MP4 cutting (9:16, 1:1, 4:5, 16:9) with original audio and burned-in animated ASS subtitles.

## Free Deployment on Hugging Face Spaces (2 vCPU, 16 GB RAM Free)
1. Go to https://huggingface.co/new-space
2. Name your Space (e.g. `rivalogstudio-api`), select **Docker** as the Space SDK, choose **Blank** template, keep **CPU Basic (Free)**, and click **Create Space**.
3. Open the **Files** tab in your new Space and upload all 4 files from this ZIP (`Dockerfile`, `requirements.txt`, `app.py`, `README.md`).
4. Wait ~2 minutes for the Space status to turn **Running**.
5. Copy your Space's direct URL: `https://<your-hf-username>-rivalogstudio-api.hf.space`
6. Paste that URL into **RivalogStudio Clipping (`rivalogstudio-clipping.pages.dev`) → Settings (gear icon) → Backend Engine URL** (or hardcode it in `BACKEND_API_URL` at the top of `index.html`).
