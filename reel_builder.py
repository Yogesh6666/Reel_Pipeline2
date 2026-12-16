from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

from config import PipelineConfig
from highlight_finder import HighlightSegment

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


def _generate_ass_captions(audio_source_path: Path, start_sec: float, duration: float, ass_path: Path) -> bool:
    """
    Optional word-by-word karaoke subtitles via faster-whisper if installed.
    Returns True if an .ass file with captions was created.
    """
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return False

    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_wav = ass_path.with_suffix(".tmp.wav")
        subprocess.run(
            [ffmpeg_exe, "-y", "-ss", str(start_sec), "-t", str(duration), "-i", str(audio_source_path), "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        if not tmp_wav.exists():
            return False

        model = WhisperModel("tiny", compute_type="int8")
        segments, _ = model.transcribe(str(tmp_wav), word_timestamps=True)
        words: list[tuple[float, float, str]] = []
        for seg in segments:
            for w in (seg.words or []):
                token = (w.word or "").strip()
                if token:
                    words.append((max(0.0, float(w.start)), max(0.1, float(w.end)), token))
        tmp_wav.unlink(missing_ok=True)

        if not words:
            return False

        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1080\n"
            "PlayResY: 1920\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Default,Arial,54,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,340,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )

        def fmt_ass(t: float) -> str:
            cs = int(round(t * 100))
            h, rem = divmod(cs, 360000)
            m, rem = divmod(rem, 6000)
            s, hund = divmod(rem, 100)
            return f"{h}:{m:02d}:{s:02d}.{hund:02d}"

        lines = [header]
        # Group into chunks of 3 words and highlight the active word in yellow (&H0000FFFF&)
        for i in range(0, len(words), 3):
            chunk = words[i : i + 3]
            for j, (ws, we, _) in enumerate(chunk):
                s_str = fmt_ass(ws)
                e_str = fmt_ass(max(we, ws + 0.12))
                styled_parts = []
                for k, (_, _, tok) in enumerate(chunk):
                    safe_tok = tok.replace("{", "").replace("}", "")
                    if k == j:
                        styled_parts.append(f"{{\\c&H0000FFFF&\\b1}}{safe_tok}{{\\c&H00FFFFFF&}}")
                    else:
                        styled_parts.append(safe_tok)
                lines.append(f"Dialogue: 0,{s_str},{e_str},Default,,0,0,0,,{' '.join(styled_parts)}\n")

        ass_path.write_text("".join(lines), encoding="utf-8")
        return True
    except Exception as exc:
        logger.debug("Caption generation skipped: %s", exc)
        return False


def _build_three_tier_filter(seg: HighlightSegment, cfg: PipelineConfig, include_text: bool = True) -> str:
    w = cfg.output_width   # 1080
    h = cfg.output_height  # 1920
    # 3 tiers: Top Hook Banner (0..260), Middle Main Gameplay/Video (270..1250), Bottom Cam or Zoom (1265..1820)
    top_h = 260
    mid_y = 275
    mid_h = 970
    bot_y = 1265
    bot_h = 540

    bg = f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=26:8,eq=brightness=-0.22[bg]"
    mid = f"[0:v]scale={w}:{mid_h}:force_original_aspect_ratio=decrease,setsar=1[mid]"

    # Dynamic zoom crop around focal point for bottom tier (or streamer cam crop if detected)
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

    banner = _clean_banner(seg.hook_banner)
    font = _find_font() if include_text else None
    top_box = f"drawbox=x=40:y=70:w={w-80}:h={top_h-80}:color=black@0.82:t=fill"
    if include_text and font:
        f_esc = font.replace("\\", "/").replace(":", "\\:")
        top_chain = (
            f"[bg]{top_box},"
            f"drawtext=fontfile='{f_esc}':text='{banner}':fontcolor=white:fontsize=38:x=(w-text_w)/2:y=125[t0]"
        )
    else:
        top_chain = f"[bg]{top_box}[t0]"

    chain = (
        f"{bg};{mid};{bot};{top_chain};"
        f"[t0][mid]overlay=(W-w)/2:{mid_y}+(H*{mid_h/h}-h)/2[t1];"
        f"[t1][bot]overlay=(W-w)/2:{bot_y}[vout]"
    )
    return chain


def render_vertical_reel(segment: HighlightSegment, reel_index: int, cfg: PipelineConfig) -> Path | None:
    duration = max(3.0, round(segment.end_sec - segment.start_sec, 2))
    out_path = cfg.reels_dir / f"reel_{reel_index:02d}_{segment.video.video_id}_{int(segment.start_sec)}s.mp4"
    ass_path = cfg.cache_dir / f"{segment.video.video_id}_{reel_index}.ass"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    has_ass = _generate_ass_captions(segment.local_video_path, segment.start_sec, duration, ass_path)

    for include_text, use_ass, audio_af in [
        (True, has_ass, f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"),
        (True, False, f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"),
        (False, False, "anull"),
    ]:
        fc = _build_three_tier_filter(segment, cfg, include_text=include_text)
        if use_ass and ass_path.exists():
            ass_esc = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
            fc = f"{fc};[vout]ass='{ass_esc}'[vfinal]"
            v_map = "[vfinal]"
        else:
            v_map = "[vout]"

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
            v_map,
            "-map",
            "0:a?",
            "-af",
            audio_af,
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
            if out_path.exists() and out_path.stat().st_size == 0:
                out_path.unlink()
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024:
                ass_path.unlink(missing_ok=True)
                return out_path
        except Exception:
            pass

    ass_path.unlink(missing_ok=True)
    if out_path.exists() and out_path.stat().st_size == 0:
        out_path.unlink(missing_ok=True)
    return None
