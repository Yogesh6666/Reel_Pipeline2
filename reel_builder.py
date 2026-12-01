from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

from config import PipelineConfig
from highlight_finder import HighlightSegment

logger = logging.getLogger(__name__)


def _escape_drawtext(text: str) -> str:
    cleaned = text.replace("\\", "").replace(":", " -").replace("'", "")
    cleaned = re.sub(r"[^\x20-\x7E]", "", cleaned)
    return cleaned.strip()


def _find_system_font() -> str | None:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _build_filter_complex(cfg: PipelineConfig, include_text: bool = True) -> str:
    w = cfg.output_width   # 1080
    h = cfg.output_height  # 1920
    fg_h = int(round(w * 9 / 16))  # 608 for 16:9

    bg_filter = (
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},boxblur=24:8,eq=brightness=-0.20:saturation=1.18[bg]"
    )
    fg_filter = f"[0:v]scale={w}:{fg_h}:force_original_aspect_ratio=decrease,setsar=1[fg]"
    overlay_filter = f"[bg][fg]overlay=(W-w)/2:(H-h)/2-80[base]"

    banner_text = _escape_drawtext(cfg.hook_banner_text)
    font_path = _find_system_font() if include_text else None

    if include_text and banner_text and font_path:
        font_esc = font_path.replace("\\", "/").replace(":", "\\:")
        banner_chain = (
            f";[base]drawbox=x=60:y=145:w={w - 120}:h=112:color=black@0.75:t=fill[boxout];"
            f"[boxout]drawtext=fontfile='{font_esc}':text='{banner_text}':"
            f"fontcolor=white:fontsize=40:x=(w-text_w)/2:y=182[vout]"
        )
    elif banner_text:
        # Clean top banner bar even if drawtext/libfreetype isn't compiled into ffmpeg
        banner_chain = (
            f";[base]drawbox=x=60:y=145:w={w - 120}:h=112:color=black@0.75:t=fill[vout]"
        )
    else:
        banner_chain = ";[base]null[vout]"

    return f"{bg_filter};{fg_filter};{overlay_filter}{banner_chain}"


def _cleanup_empty_file(path: Path) -> None:
    try:
        if path.exists() and path.stat().st_size == 0:
            path.unlink()
    except OSError:
        pass


def _run_ffmpeg(cmd: list[str], out_path: Path) -> tuple[bool, str]:
    _cleanup_empty_file(out_path)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    err_tail = proc.stderr.decode("utf-8", errors="ignore")[-800:]
    if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024:
        return True, ""
    _cleanup_empty_file(out_path)
    return False, err_tail


def render_vertical_reel(
    segment: HighlightSegment,
    reel_index: int,
    cfg: PipelineConfig,
) -> Path | None:
    duration = max(3.0, round(segment.end_sec - segment.start_sec, 2))
    out_filename = f"reel_{reel_index:02d}_{segment.video.video_id}_{int(segment.start_sec)}s.mp4"
    out_path = cfg.reels_dir / out_filename
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    loudnorm_filter = f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"

    attempts = [
        (_build_filter_complex(cfg, include_text=True), loudnorm_filter),
        (_build_filter_complex(cfg, include_text=True), "anull"),
        (_build_filter_complex(cfg, include_text=False), "anull"),
    ]

    last_err = ""
    for filter_complex, audio_filter in attempts:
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
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "0:a?",
            "-af",
            audio_filter,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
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
            ok, err = _run_ffmpeg(cmd, out_path)
            if ok:
                return out_path
            last_err = err
        except Exception as exc:
            _cleanup_empty_file(out_path)
            last_err = str(exc)

    logger.warning("ffmpeg failed for %s: %s", out_filename, last_err)
    return None