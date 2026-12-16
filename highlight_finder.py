from __future__ import annotations

import logging
import random
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.signal import butter, sosfilt
import yt_dlp

from config import EXCITEMENT_KEYWORDS, PipelineConfig
from youtube_search import VideoCandidate

logger = logging.getLogger(__name__)


@dataclass
class HighlightSegment:
    video: VideoCandidate
    local_video_path: Path
    start_sec: float
    end_sec: float
    viral_score: float
    reason: str
    hook_banner: str = ""
    layout_mode: str = "auto"  # "three_tier_cam" | "dynamic_zoom" | "song_frame"
    zoom_center_x: float = 0.5
    zoom_center_y: float = 0.45
    cam_rect: tuple[float, float, float, float] | None = None  # (x_frac, y_frac, w_frac, h_frac)


def generate_per_reel_hook(reason: str, title: str, index: int, is_song: bool = False) -> str:
    if is_song:
        pool = [
            "THIS TREND GOES CRAZY 🔥🎶😱",
            "SONG HITTING DIFFERENT RIGHT NOW 🎧🔥",
            "BEST PART OF THIS SOUND 💯🎶🤯",
        ]
    else:
        low = f"{reason} {title}".lower()
        if any(k in low for k in ("physics", "crash", "explosion", "ragdoll")):
            pool = [
                "PHYSICS JUST BROKE 🤯💥😂",
                "NO WAY THAT CRASH HAPPENED 🚗🔥😱",
                "WILDEST IMPACT EVER SEEN 💥🤯",
            ]
        elif any(k in low for k in ("police", "wanted")):
            pool = [
                "COPS WENT FULL BEAST MODE 🚨😱",
                "5-STAR CHAOS IN SECONDS 🚓🔥",
                "HOW DID THAT ESCAPE WORK?! 🚨🤯",
            ]
        elif any(k in low for k in ("glitch", "bug", "ai", "npc")):
            pool = [
                "NPCs ARE BUILT DIFFERENT 😂🤖",
                "THIS GLITCH IS UNREAL 🐛🤯🔥",
                "AI LOST THE PLOT RIGHT HERE 🤖😂",
            ]
        else:
            pool = [
                "WAIT FOR THE LAST SECOND 😱🔥",
                "INSANE MOMENT CAUGHT LIVE 🤯⚡",
                "EVERYONE REACTION WAS 😂🔥😱",
            ]
    rng = random.Random(f"{title}_{reason}_{index}")
    return rng.choice(pool)


def build_candidate_from_url(url: str, mode: str = "video", title_override: str | None = None) -> VideoCandidate | None:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=False)
            if not isinstance(info, dict) or not info.get("id"):
                return None
            dur = info.get("duration")
            return VideoCandidate(
                video_id=str(info["id"]),
                title=title_override or str(info.get("title") or ("Trending Song Clip" if mode == "song" else "YouTube Clip")),
                url=str(info.get("webpage_url") or url.strip()),
                channel=str(info.get("uploader") or info.get("channel") or "YouTube"),
                published_at=str(info.get("upload_date") or ""),
                duration_sec=int(dur) if isinstance(dur, (int, float)) else None,
                view_count=int(info.get("view_count") or 0),
                description=str(info.get("description") or "")[:400],
                detected_language="en",
                pre_score=8.0,
            )
    except Exception as exc:
        logger.warning("Failed to inspect URL %s: %s", url, exc)
        return None


def download_candidate_video(
    candidate: VideoCandidate,
    cfg: PipelineConfig,
    high_quality: bool = True,
) -> Path | None:
    suffix = "_hq" if high_quality else "_fast"
    out_tmpl = str(cfg.cache_dir / f"{candidate.video_id}{suffix}.%(ext)s")
    fmt = (
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best[ext=mp4]/best"
        if high_quality
        else "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480]/best"
    )
    ydl_opts = {
        "format": fmt,
        "outtmpl": out_tmpl,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "noprogress": True,
        "socket_timeout": 25,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(candidate.url, download=True)
            if not info:
                return None
            prepared = Path(ydl.prepare_filename(info))
            if prepared.exists():
                return prepared
            mp4 = cfg.cache_dir / f"{candidate.video_id}{suffix}.mp4"
            if mp4.exists():
                return mp4
            matches = list(cfg.cache_dir.glob(f"{candidate.video_id}{suffix}.*"))
            return matches[0] if matches else None
    except Exception as exc:
        logger.warning("Download failed for %s: %s", candidate.video_id, exc)
        return None


def _extract_mono_audio_wav(video_path: Path, wav_path: Path, sample_rate: int = 16000) -> bool:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(wav_path),
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44
    except Exception:
        return False


def _compute_audio_energy_curve(wav_path: Path, hop_sec: float = 1.0) -> tuple[np.ndarray, float]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return np.zeros(1, dtype=np.float32), hop_sec

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr > 8200 and len(samples) > sr:
        sos = butter(4, [300.0, 4000.0], btype="bandpass", fs=sr, output="sos")
        samples = sosfilt(sos, samples).astype(np.float32)

    hop_samples = max(1, int(sr * hop_sec))
    win_samples = max(hop_samples, int(sr * 1.0))
    n_hops = max(1, (len(samples) - win_samples) // hop_samples + 1)

    rms = np.empty(n_hops, dtype=np.float32)
    for i in range(n_hops):
        start = i * hop_samples
        chunk = samples[start : start + win_samples]
        rms[i] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))

    mean = float(np.mean(rms))
    std = float(np.std(rms)) + 1e-6
    z = np.clip((rms - mean) / std, -2.0, 4.0)
    return (z + 2.0) / 6.0, hop_sec


def _detect_facecam_and_motion(
    video_path: Path,
    hop_sec: float = 1.0,
) -> tuple[np.ndarray, float, float, float, float, tuple[float, float, float, float] | None]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.zeros(1, dtype=np.float32), hop_sec, 0.0, 0.5, 0.45, None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0

    step_frames = max(1, int(round(fps * hop_sec)))
    prev_gray: np.ndarray | None = None
    motion_vals: list[float] = []
    focus_x_list: list[float] = []
    focus_y_list: list[float] = []

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path) if Path(cascade_path).exists() else None
    cam_boxes: list[tuple[float, float, float, float]] = []

    frame_idx = 0
    sampled = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step_frames == 0:
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

            if prev_gray is not None:
                diff = np.abs(gray - prev_gray)
                mean_motion = float(np.mean(diff)) / 25.0
                burst_ratio = float(np.mean(diff > 35.0)) * 3.0
                motion_vals.append(min(1.5, mean_motion + burst_ratio))

                # Weighted centroid of motion for smart zoom focus
                w_sum = float(np.sum(diff)) + 1e-6
                xs = np.linspace(0.15, 0.85, 160, dtype=np.float32)[None, :]
                ys = np.linspace(0.15, 0.85, 90, dtype=np.float32)[:, None]
                focus_x_list.append(float(np.sum(diff * xs) / w_sum))
                focus_y_list.append(float(np.sum(diff * ys) / w_sum))

            # Sample facecam box every ~3s on first ~30 samples
            if face_cascade is not None and sampled % 3 == 0 and len(cam_boxes) < 12:
                faces = face_cascade.detectMultiScale(small.astype(np.uint8), scaleFactor=1.15, minNeighbors=3, minSize=(14, 14))
                for (fx, fy, fw, fh) in faces:
                    # Expand around face to capture streamer cam box
                    cx = max(0.0, (fx - fw * 0.6) / 160.0)
                    cy = max(0.0, (fy - fh * 0.5) / 90.0)
                    cw = min(1.0 - cx, (fw * 2.2) / 160.0)
                    ch = min(1.0 - cy, (fh * 2.2) / 90.0)
                    if 0.12 <= cw <= 0.45 and 0.14 <= ch <= 0.55:
                        cam_boxes.append((round(cx, 3), round(cy, 3), round(cw, 3), round(ch, 3)))

            prev_gray = gray
            sampled += 1
        frame_idx += 1

    cap.release()

    if duration_sec <= 0.0 and frame_idx > 0 and fps > 0:
        duration_sec = frame_idx / fps

    zx = float(np.median(focus_x_list)) if focus_x_list else 0.5
    zy = float(np.median(focus_y_list)) if focus_y_list else 0.45

    detected_cam: tuple[float, float, float, float] | None = None
    if len(cam_boxes) >= 2:
        arr_cam = np.array(cam_boxes, dtype=np.float32)
        med = np.median(arr_cam, axis=0)
        detected_cam = (float(med[0]), float(med[1]), float(med[2]), float(med[3]))

    if not motion_vals:
        return np.zeros(1, dtype=np.float32), hop_sec, duration_sec, zx, zy, detected_cam

    arr = np.array(motion_vals, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr)) + 1e-6
    z = np.clip((arr - mean) / std, -2.0, 4.0)
    return (z + 2.0) / 6.0, hop_sec, duration_sec, zx, zy, detected_cam


def find_highlights_fast(
    candidate: VideoCandidate,
    local_video_path: Path,
    cfg: PipelineConfig,
    top_k_per_video: int = 3,
    is_song: bool = False,
) -> list[HighlightSegment]:
    wav_path = cfg.cache_dir / f"{candidate.video_id}_16k.wav"
    has_audio = _extract_mono_audio_wav(local_video_path, wav_path)

    if has_audio:
        audio_curve, audio_hop = _compute_audio_energy_curve(wav_path, hop_sec=1.0)
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
    else:
        audio_curve, audio_hop = np.full(1, 0.35, dtype=np.float32), 1.0

    motion_curve, motion_hop, vid_duration, zx, zy, detected_cam = _detect_facecam_and_motion(
        local_video_path,
        hop_sec=1.0,
    )
    effective_duration = max(
        vid_duration,
        len(motion_curve) * motion_hop,
        len(audio_curve) * audio_hop,
        float(candidate.duration_sec or 0),
    )

    if effective_duration < 6.0:
        return []

    reel_len = min(float(cfg.reel_duration_sec), effective_duration)
    step = max(2.0, float(cfg.window_step_sec))

    grid_hop = 1.0
    n_bins = max(1, int(np.ceil(effective_duration / grid_hop)))
    t_grid = np.arange(n_bins, dtype=np.float32) * grid_hop

    audio_t = np.arange(len(audio_curve), dtype=np.float32) * audio_hop
    motion_t = np.arange(len(motion_curve), dtype=np.float32) * motion_hop

    a_interp = np.interp(t_grid, audio_t, audio_curve) if len(audio_t) > 1 else np.full(n_bins, audio_curve[0])
    m_interp = np.interp(t_grid, motion_t, motion_curve) if len(motion_t) > 1 else np.full(n_bins, motion_curve[0])

    # For songs, weight hook/chorus audio energy higher; for gameplay, balance motion + audio
    excitement = (0.75 * a_interp + 0.25 * m_interp) if is_song else (0.5 * m_interp + 0.5 * a_interp)

    text = f"{candidate.title} {candidate.description}".lower()
    matched_kws = [kw for kw in EXCITEMENT_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", text)][:3]
    kw_boost = min(len(matched_kws) * 0.4, 1.6)

    scored_windows: list[tuple[float, float, float, str]] = []
    max_start = max(0.0, effective_duration - reel_len)

    start = 0.0
    while start <= max_start + 1e-6:
        end = min(effective_duration, start + reel_len)
        mask = (t_grid >= start) & (t_grid <= end)
        if np.any(mask):
            seg_exc = excitement[mask]
            seg_mot = m_interp[mask]
            seg_aud = a_interp[mask]
            score = (float(np.mean(seg_exc)) * 5.5) + (float(np.percentile(seg_exc, 90)) * 4.5) + kw_boost

            reasons: list[str] = []
            if is_song:
                reasons.append("peak song chorus/hook energy")
            else:
                if float(np.max(seg_mot)) >= 0.72:
                    reasons.append("motion/action burst")
                if has_audio and float(np.max(seg_aud)) >= 0.72:
                    reasons.append("audio/reaction spike")
            if matched_kws:
                reasons.append(f"cues: {', '.join(matched_kws)}")
            if not reasons:
                reasons.append("high-energy highlight window")

            scored_windows.append((round(score, 3), round(start, 2), round(end, 2), "; ".join(reasons)))

        if max_start <= 0.0:
            break
        start += step

    scored_windows.sort(key=lambda item: item[0], reverse=True)

    selected: list[HighlightSegment] = []
    min_gap = max(6.0, reel_len * 0.65)
    for idx_sel, (score, s_sec, e_sec, reason) in enumerate(scored_windows):
        if any(abs(s_sec - prev.start_sec) < min_gap for prev in selected):
            continue

        if is_song:
            mode = "song_frame"
        elif detected_cam is not None:
            mode = "three_tier_cam"
        else:
            mode = "dynamic_zoom"

        selected.append(
            HighlightSegment(
                video=candidate,
                local_video_path=local_video_path,
                start_sec=s_sec,
                end_sec=e_sec,
                viral_score=score,
                reason=reason,
                hook_banner=generate_per_reel_hook(reason, candidate.title, idx_sel + 1, is_song=is_song),
                layout_mode=mode,
                zoom_center_x=zx,
                zoom_center_y=zy,
                cam_rect=detected_cam,
            )
        )
        if len(selected) >= top_k_per_video:
            break

    return selected
# Backwards-compatible alias so app.py works whether it imports find_highlights_fast or find_highlights_in_video
find_highlights_in_video = find_highlights_fast
