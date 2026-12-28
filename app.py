from __future__ import annotations

import json
import time as pytime
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from config import PipelineConfig
from highlight_finder import (
    HighlightSegment,
    build_candidate_from_url,
    download_candidate_video,
    find_highlights_fast,
    find_highlights_in_video,
)
from reel_builder import render_vertical_reel
from youtube_search import LANGUAGE_MARKERS, VideoCandidate, discover_gta6_videos
from youtube_uploader import generate_hook_metadata, get_authenticated_youtube_service, upload_short_to_youtube

st.set_page_config(page_title="REEL PIPELINE", page_icon="▶", layout="wide")


def _load_manifest_reels(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("reels"), list):
            return data["reels"]
    except Exception:
        pass
    return []


def _save_manifest_reels(manifest_path: Path, reels: list[dict[str, Any]]) -> None:
    manifest_path.write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "reels_count": len(reels),
                "reels": reels,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


st.title("REEL PIPELINE")
st.caption("Fast 9:16 vertical reel studio • Search, drop a YouTube or trending song link, auto-pick layouts, and publish Shorts.")

with st.sidebar:
    st.header("Search & Filters")
    search_query = st.text_input("Query", value="GTA 6 gameplay funny crazy physics")
    after_date = st.date_input("Published After (UTC)", value=date(2026, 11, 18))
    min_views = st.number_input("Min Views", min_value=0, value=0, step=1000)
    lang_keys = ["any"] + list(LANGUAGE_MARKERS.keys())
    selected_lang = st.selectbox("Language (Title/Desc)", options=lang_keys, index=0)
    max_results = st.slider("Max Results", 3, 25, 10)
    reel_duration = st.slider("Reel Duration (s)", 10.0, 60.0, 24.0, step=2.0)
    ffmpeg_preset = st.selectbox("Render Speed", options=["ultrafast", "veryfast", "medium"], index=1)
    run_search = st.button("Search", type="primary", use_container_width=True)

after_dt = datetime.combine(after_date, time.min, tzinfo=timezone.utc)
cfg = PipelineConfig(
    published_after_iso=after_dt.isoformat(),
    min_views=int(min_views),
    language=selected_lang,
    queries=[search_query.strip() or "GTA 6 gameplay"],
    search_limit_per_query=max(6, max_results),
    max_candidate_videos=max_results,
    reel_duration_sec=float(reel_duration),
    ffmpeg_preset=ffmpeg_preset,
)
cfg.ensure_dirs()

if "candidates" not in st.session_state:
    st.session_state["candidates"] = []

if run_search:
    with st.spinner("Searching..."):
        st.session_state["candidates"] = discover_gta6_videos(cfg)

tab_search, tab_link, tab_song = st.tabs(["Search & Select", "Drop YouTube Video Link", "Trending Song 9:16 Frame"])

chosen_video: VideoCandidate | None = None
is_song_mode = False

with tab_search:
    candidates = st.session_state["candidates"]
    if candidates:
        labels = [f"[{c.detected_language.upper()}] {c.title} ({c.view_count:,} views)" for c in candidates]
        idx = st.selectbox("Select video", range(len(candidates)), format_func=lambda i: labels[i])
        chosen_video = candidates[idx]
    else:
        st.info("Click Search in the sidebar to load videos.")

with tab_link:
    yt_url = st.text_input("Paste YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")
    if yt_url.strip():
        cand = build_candidate_from_url(yt_url.strip(), mode="video")
        if cand:
            chosen_video = cand
            st.success(f"Loaded: {cand.title}")

with tab_song:
    song_url = st.text_input("Paste trending song URL", placeholder="https://www.youtube.com/watch?v=...")
    if song_url.strip():
        cand = build_candidate_from_url(song_url.strip(), mode="song")
        if cand:
            chosen_video = cand
            is_song_mode = True
            st.success(f"Loaded song: {cand.title}")

if chosen_video is not None:
    num_reels = st.number_input("How many reels to generate?", min_value=1, max_value=10, value=3, step=1)
    if st.button("Generate High-Quality 9:16 Reels", type="primary"):
        with st.spinner("Downloading & scanning highlights..."):
            local_vid = download_candidate_video(chosen_video, cfg, high_quality=True)
            if not local_vid or not local_vid.exists():
                st.error("Failed to download video.")
            else:
                segs = find_highlights_in_video(chosen_video, local_vid, cfg, top_k_per_video=int(num_reels), is_song=is_song_mode)
                existing = _load_manifest_reels(cfg.manifest_path)
                for i, seg in enumerate(segs, start=1):
                    out_file = render_vertical_reel(seg, i, cfg)
                    if out_file and out_file.exists() and out_file.stat().st_size > 1024:
                        rec: dict[str, Any] = {
                            "output_path": str(out_file.resolve()),
                            "source_video_id": chosen_video.video_id,
                            "source_title": chosen_video.title,
                            "source_url": chosen_video.url,
                            "source_channel": chosen_video.channel,
                            "published_at": chosen_video.published_at,
                            "start_sec": seg.start_sec,
                            "end_sec": seg.end_sec,
                            "duration_sec": round(seg.end_sec - seg.start_sec, 2),
                            "viral_score": seg.viral_score,
                            "reason": seg.reason,
                            "hook_banner": seg.hook_banner,
                            "layout_mode": seg.layout_mode,
                        }
                        rec["generated_copy"] = generate_hook_metadata(rec, index=i)
                        existing.append(rec)
                _save_manifest_reels(cfg.manifest_path, existing)
                st.success("Reels rendered and saved.")

st.divider()
st.subheader("Publish to YouTube Shorts")
reels = [r for r in _load_manifest_reels(cfg.manifest_path) if Path(r.get("output_path", "")).exists()]
if reels:
    gap_sec = st.number_input("Gap between uploads (seconds)", min_value=0, max_value=86400, value=60, step=15)
    if st.button("Publish Unposted Reels (Public)"):
        yt = get_authenticated_youtube_service()
        for i, rec in enumerate(reels):
            if rec.get("uploaded_youtube_url"):
                continue
            copy_data = rec.get("generated_copy") or generate_hook_metadata(rec, index=i + 1)
            res = upload_short_to_youtube(yt, Path(rec["output_path"]), copy_data["title"], copy_data["description"], copy_data["tags"], privacy_status="public")
            rec["uploaded_youtube_url"] = res["youtube_url"]
            _save_manifest_reels(cfg.manifest_path, reels)
            st.success(f"Uploaded: {res['youtube_url']}")
            if gap_sec > 0:
                pytime.sleep(int(gap_sec))
