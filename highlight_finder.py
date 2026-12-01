from __future__ import annotations

import logging
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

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


def download_candidate_video(
    candidate: VideoCandidate,
    cfg: PipelineConfig,
    high_quality: bool = True,
) -> Path | None:
    quality_suffix = "_hq" if high_quality else "_720p"
    out_tmpl = str(cfg.cache_dir / f"{candidate.video_id}{quality_suffix}.%(ext)s")

    # Prefer highest resolution available (4K/1440p/1080p) when high_quality=True
    fmt = (
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best[ext=mp4]/best"
        if high_quality
        else "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]/best"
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
            mp4_path = cfg.cache_dir / f"{candidate.video_id}{quality_suffix}.mp4"
            if mp4_path.exists():
                return mp4_path
            matches = list(cfg.cache_dir.glob(f"{candidate.video_id}{quality_suffix}.*"))
            return matches[0] if matches else None
    except Exception as exc:
        logger.warning("Failed to download %s (%s): %s", candidate.video_id, candidate.title, exc)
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
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
        return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44
    except Exception as exc:
        logger.debug("Audio extraction failed for %s: %s", video_path.name, exc)
        return False


def _compute_audio_energy_curve(wav_path: Path, hop_sec: float = 0.5) -> tuple[np.ndarray, float]:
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


def _compute_visual_motion_curve(video_path: Path, hop_sec: float = 0.5) -> tuple[np.ndarray, float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.zeros(1, dtype=np.float32), hop_sec, 0.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0

    step_frames = max(1, int(round(fps * hop_sec)))
    prev_gray: np.ndarray | None = None
    motion_vals: list[float] = []

    frame_idx = 0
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
            prev_gray = gray
        frame_idx += 1

    cap.release()

    if duration_sec <= 0.0 and frame_idx > 0 and fps > 0:
        duration_sec = frame_idx / fps

    if not motion_vals:
        return np.zeros(1, dtype=np.float32), hop_sec, duration_sec

    arr = np.array(motion_vals, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr)) + 1e-6
    z = np.clip((arr - mean) / std, -2.0, 4.0)
    return (z + 2.0) / 6.0, hop_sec, duration_sec


def _keyword_boost(candidate: VideoCandidate) -> tuple[float, list[str]]:
    text = f"{candidate.title} {candidate.description}".lower()
    matched = [kw for kw in EXCITEMENT_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", text)]
    boost = min(len(matched) * 0.45, 2.25)
    return boost, matched[:4]


def find_highlights_in_video(
    candidate: VideoCandidate,
    local_video_path: Path,
    cfg: PipelineConfig,
    top_k_per_video: int = 2,
) -> list[HighlightSegment]:
    wav_path = cfg.cache_dir / f"{candidate.video_id}_16k.wav"
    has_audio = _extract_mono_audio_wav(local_video_path, wav_path)

    if has_audio:
        audio_curve, audio_hop = _compute_audio_energy_curve(wav_path)
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
    else:
        audio_curve, audio_hop = np.full(1, 0.35, dtype=np.float32), 0.5

    motion_curve, motion_hop, vid_duration = _compute_visual_motion_curve(local_video_path)
    effective_duration = max(
        vid_duration,
        len(motion_curve) * motion_hop,
        len(audio_curve) * audio_hop,
        float(candidate.duration_sec or 0),
    )

    if effective_duration < 6.0:
        return []

    reel_len = min(float(cfg.reel_duration_sec), effective_duration)
    step = max(1.0, float(cfg.window_step_sec))
    kw_boost, matched_kws = _keyword_boost(candidate)

    grid_hop = 0.5
    n_bins = max(1, int(np.ceil(effective_duration / grid_hop)))
    t_grid = np.arange(n_bins, dtype=np.float32) * grid_hop

    audio_t = np.arange(len(audio_curve), dtype=np.float32) * audio_hop
    motion_t = np.arange(len(motion_curve), dtype=np.float32) * motion_hop

    a_interp = np.interp(t_grid, audio_t, audio_curve) if len(audio_t) > 1 else np.full(n_bins, audio_curve[0])
    m_interp = np.interp(t_grid, motion_t, motion_curve) if len(motion_t) > 1 else np.full(n_bins, motion_curve[0])

    excitement = 0.5 * m_interp + 0.5 * a_interp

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

            mean_val = float(np.mean(seg_exc))
            peak_val = float(np.percentile(seg_exc, 90))
            base_score = (mean_val * 5.5) + (peak_val * 4.5) + kw_boost

            reasons: list[str] = []
            if float(np.max(seg_mot)) >= 0.72:
                reasons.append("high visual motion/action burst")
            if has_audio and float(np.max(seg_aud)) >= 0.72:
                reasons.append("audio/reaction spike")
            if matched_kws:
                reasons.append(f"cues: {', '.join(matched_kws)}")
            if not reasons:
                reasons.append("strong sustained gameplay activity")

            scored_windows.append((round(base_score, 3), round(start, 2), round(end, 2), "; ".join(reasons)))

        if max_start <= 0.0:
            break
        start += step

    scored_windows.sort(key=lambda item: item[0], reverse=True)

    selected: list[HighlightSegment] = []
    min_gap = max(6.0, reel_len * 0.65)

    for score, s_sec, e_sec, reason in scored_windows:
        overlaps = any(abs(s_sec - existing.start_sec) < min_gap for existing in selected)
        if overlaps:
            continue
        selected.append(
            HighlightSegment(
                video=candidate,
                local_video_path=local_video_path,
                start_sec=s_sec,
                end_sec=e_sec,
                viral_score=score,
                reason=reason,
            )
        )
        if len(selected) >= top_k_per_video:
            break

    return selected