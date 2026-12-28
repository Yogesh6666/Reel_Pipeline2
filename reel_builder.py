from __future__ import annotations

import shutil
import logging
import re
import subprocess
from pathlib import Path

from config import PipelineConfig
from highlight_finder import HighlightSegment

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


def _get_ffmpeg_exe() -> str:
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return shutil.which("ffmpeg") or "ffmpeg"

logger = logging.getLogger(__name__)


def _clean_banner(text: str) -> str:
    cleaned = text.replace("\\", "").replace(":", " -").replace("'", "")
    cleaned = re.sub(r"[^\x20-\x7E]", "", cleaned)
    return cleaned.strip() or "VIRAL MOMENT ALERT"


def _find_font() -> str | None:
    for p in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]:
        if Path(p).exists():
            return p
    return None


def _build_filter_complex(seg: HighlightSegment, cfg: PipelineConfig, include_text: bool = True) -> str:
    w = cfg.output_width   # 1080
    h = cfg.output_height  # 1920
    banner = _clean_banner(seg.hook_banner)
    font = _find_font() if include_text else None

    bg = f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=26:8,eq=brightness=-0.22[bg]"

    if seg.layout_mode == "song_frame":
        card = "[0:v]scale=940:540:force_original_aspect_ratio=decrease,setsar=1[card]"
        if include_text and font:
            f_esc = font.replace("\\", "/").replace(":", "\\:")
            top_chain = (
                f"[bg]drawbox=x=50:y=150:w={w-100}:h=120:color=black@0.82:t=fill,"
                f"drawtext=fontfile='{f_esc}':text='{banner}':fontcolor=white:fontsize=38:x=(w-text_w)/2:y=190[t0]"
            )
        else:
            top_chain = f"[bg]drawbox=x=50:y=150:w={w-100}:h=120:color=black@0.82:t=fill[t0]"
        return f"{bg};{card};{top_chain};[t0][card]overlay=(W-w)/2:(H-h)/2[vout]"

    mid_y = 275
    mid_h = 970
    bot_y = 1265
    bot_h = 540

    mid = f"[0:v]scale={w}:{mid_h}:force_original_aspect_ratio=decrease,setsar=1[mid]"
    zx = min(max(seg.zoom_center_x, 0.2), 0.8)
    zy = min(max(seg.zoom_center_y, 0.2), 0.8)

    if seg.layout_mode == "three_tier_cam" and seg.cam_rect is not None:
        cx, cy, cw, ch = seg.cam_rect
        bot = (
            f"[0:v]crop=iw*{cw:.3f}:ih*{ch:.3f}:iw*{cx:.3f}:ih*{cy:.3f},"
            f"scale={w}:{bot_h}:force_original_aspect_ratio=decrease,setsar=1[bot]"
        )
    else:
        bot = (
            f"[0:v]crop=iw*0.52:ih*0.52:(iw-iw*0.52)*{zx:.2f}:(ih-ih*0.52)*{zy:.2f},"
            f"scale={w}:{bot_h}:force_original_aspect_ratio=increase,crop={w}:{bot_h},setsar=1[bot]"
        )

    if include_text and font:
        f_esc = font.replace("\\", "/").replace(":", "\\:")
        top_chain = (
            f"[bg]drawbox=x=40:y=70:w={w-80}:h=180:color=black@0.82:t=fill,"
            f"drawtext=fontfile='{f_esc}':text='{banner}':fontcolor=white:fontsize=38:x=(w-text_w)/2:y=135[t0]"
        )
    else:
        top_chain = f"[bg]drawbox=x=40:y=70:w={w-80}:h=180:color=black@0.82:t=fill[t0]"

    return (
        f"{bg};{mid};{bot};{top_chain};"
        f"[t0][mid]overlay=(W-w)/2:{mid_y}[t1];"
        f"[t1][bot]overlay=(W-w)/2:{bot_y}[vout]"
    )


def render_vertical_reel(segment: HighlightSegment, reel_index: int, cfg: PipelineConfig) -> Path | None:
    duration = max(3.0, round(segment.end_sec - segment.start_sec, 2))
    out_path = cfg.reels_dir / f"reel_{reel_index:02d}_{segment.video.video_id}_{int(segment.start_sec)}s.mp4"
    ffmpeg_exe = _get_ffmpeg_exe()

    for include_text, audio_af in [
        (True, f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"),
        (True, "anull"),
        (False, "anull"),
    ]:
        fc = _build_filter_complex(segment, cfg, include_text=include_text)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            str(segment.start_sec),
            "-t",
            str(duration),
            "-i",
            str(segment.local_video_path),
            "-filter_complex",
            fc,
            "-map",
            "[vout]",
            "-map",
            "0:a?",
            "-af",
            audio_af,
            "-c:v",
            "libx264",
            "-preset",
            cfg.ffmpeg_preset,
            "-crf",
            str(cfg.crf),
            "-b:v",
            cfg.video_bitrate,
            "-maxrate",
            cfg.maxrate,
            "-bufsize",
            cfg.bufsize,
            "-pix_fmt",
            "yuv420p",
            "-r",
            "60",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        try:
            if out_path.exists() and out_path.stat().st_size == 0:
                out_path.unlink()
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024:
                return out_path
        except Exception as exc:
            logger.debug("ffmpeg attempt failed: %s", exc)

    if out_path.exists() and out_path.stat().st_size == 0:
        out_path.unlink(missing_ok=True)
    return None
