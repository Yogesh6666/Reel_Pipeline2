from __future__ import annotations

import json
import time as pytime
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from config import PipelineConfig
from highlight_finder import (
    build_candidate_from_url,
    download_candidate_video,
    find_highlights_in_video,
)
from reel_builder import render_vertical_reel
from youtube_search import LANGUAGE_MARKERS, VideoCandidate, discover_videos
from youtube_uploader import generate_hook_metadata, get_authenticated_youtube_service, upload_short_to_youtube

st.set_page_config(page_title="AI REEL AGENT", page_icon="▶", layout="wide")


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
        json.dumps({"updated_at_utc": datetime.now(timezone.utc).isoformat(), "reels_count": len(reels), "reels": reels}, indent=2),
        encoding="utf-8",
    )


def _publish_records(records: list[dict[str, Any]], manifest_path: Path, gap_sec: int = 30) -> None:
    yt = get_authenticated_youtube_service()
    for i, rec in enumerate(records):
        if rec.get("uploaded_youtube_url"):
            continue
        copy_data = generate_hook_metadata(rec, index=i + 1)
        res = upload_short_to_youtube(
            yt,
            Path(rec["output_path"]),
            copy_data["title"],
            copy_data["description"],
            copy_data["tags"],
            privacy_status="public",
            category_id=copy_data.get("category_id", "22"),
        )
        rec["uploaded_youtube_url"] = res["youtube_url"]
        _save_manifest_reels(manifest_path, records)
        st.success(f"Published: {res['youtube_url']}")
        if gap_sec > 0:
            pytime.sleep(gap_sec)


st.title("AI REEL AGENT")
st.caption("Upload PC/phone videos or paste links • AI climax & hook agent (<= 60s Shorts/Reels) • Optional auto-publish.")

with st.sidebar:
    st.header("Publishing Control")
    publish_enabled = st.toggle("Enable YouTube Publishing", value=False)
    publish_timing = st.radio(
        "Publish Timing",
        options=["after", "before"],
        index=0,
        disabled=not publish_enabled,
        help="before = upload existing unposted reels first; after = publish newly rendered reels right after clipping.",
    )

    st.header("Search & AI Agent")
    search_query = st.text_input("Search Query", value="viral moments funny reactions")
    after_date = st.date_input("Published After (UTC)", value=date(2026, 11, 18))
    min_views = st.number_input("Min Views", min_value=0, value=0, step=1000)
    lang_keys = ["any"] + list(LANGUAGE_MARKERS.keys())
    selected_lang = st.selectbox("Language", options=lang_keys, index=0)
    cookies_path = st.text_input("Optional yt-dlp cookies.txt path", value="")
    run_search = st.button("Search", type="primary", use_container_width=True)

cfg = PipelineConfig(
    published_after_iso=datetime.combine(after_date, time.min, tzinfo=timezone.utc).isoformat(),
    min_views=int(min_views),
    language=selected_lang,
    queries=[search_query.strip() or "viral moments"],
    cookies_file=(cookies_path.strip() or None),
    publish_enabled=publish_enabled,
    publish_timing=publish_timing,
)
cfg.ensure_dirs()

if publish_enabled and publish_timing == "before":
    existing_before = _load_manifest_reels(cfg.manifest_path)
    if st.button("Publish Queued Reels Now (Before Clipping)"):
        _publish_records(existing_before, cfg.manifest_path, gap_sec=30)

if "candidates" not in st.session_state:
    st.session_state["candidates"] = []
if run_search:
    with st.spinner("Searching..."):
        st.session_state["candidates"] = discover_videos(cfg)

tab_upload, tab_search, tab_link = st.tabs(["Upload Videos (PC / Phone)", "Search Videos", "Paste Video Link"])

uploaded_candidates: list[VideoCandidate] = []
selected_url_candidate: VideoCandidate | None = None
is_song_mode = False

with tab_upload:
    files = st.file_uploader(
        "Upload 1 or more videos from PC or smartphone",
        type=["mp4", "mov", "mkv", "webm", "m4v"],
        accept_multiple_files=True,
    )
    if files:
        for f in files:
            safe_name = Path(f.name).name
            dest = cfg.uploads_dir / safe_name
            dest.write_bytes(f.getbuffer())
            uploaded_candidates.append(
                VideoCandidate(
                    video_id=dest.stem[:24],
                    title=dest.stem,
                    url=str(dest.resolve()),
                    channel="Uploaded",
                    published_at=datetime.now(timezone.utc).isoformat(),
                    duration_sec=None,
                    view_count=0,
                    description=f"Uploaded video file: {safe_name}",
                    detected_language="any",
                    pre_score=8.0,
                )
            )
        st.success(f"Ready to clip {len(uploaded_candidates)} uploaded video(s).")

with tab_search:
    cands = st.session_state["candidates"]
    if cands:
        labels = [f"{c.title} ({c.view_count:,} views)" for c in cands]
        idx = st.selectbox("Pick a search result", range(len(cands)), format_func=lambda i: labels[i])
        selected_url_candidate = cands[idx]

with tab_link:
    url_in = st.text_input("Paste video or trending song URL", placeholder="https://www.youtube.com/watch?v=...")
    is_song_mode = st.checkbox("Treat as trending song/audio frame", value=False)
    if url_in.strip():
        selected_url_candidate = build_candidate_from_url(url_in.strip(), mode="song" if is_song_mode else "video", cookies_file=cfg.cookies_file)
        if selected_url_candidate:
            st.success(f"Loaded: {selected_url_candidate.title}")

num_reels = st.number_input("Reels per video (AI picks <= 60s climax windows)", min_value=1, max_value=8, value=2, step=1)

if st.button("Run AI Agent & Create Reels", type="primary"):
    targets: list[tuple[VideoCandidate, Path | None, bool]] = []
    for uc in uploaded_candidates:
        targets.append((uc, Path(uc.url), False))
    if selected_url_candidate is not None:
        targets.append((selected_url_candidate, None, is_song_mode))

    if not targets:
        st.warning("Upload at least one video or select/paste a URL.")
    else:
        existing = _load_manifest_reels(cfg.manifest_path)
        newly_created: list[dict[str, Any]] = []
        with st.spinner("AI agent analyzing video, audio, title & description..."):
            for cand, local_path, song_flag in targets:
                vid_path = local_path if (local_path and local_path.exists()) else download_candidate_video(cand, cfg, high_quality=True)
                if not vid_path or not vid_path.exists():
                    st.warning(f"Could not download '{cand.title}'. Tip: upload the file directly in the Upload tab.")
                    continue
                segs = find_highlights_in_video(cand, vid_path, cfg, top_k_per_video=int(num_reels), is_song=song_flag)
                for i, seg in enumerate(segs, start=1):
                    out_file = render_vertical_reel(seg, len(existing) + len(newly_created) + i, cfg)
                    if out_file and out_file.exists() and out_file.stat().st_size > 1024:
                        rec: dict[str, Any] = {
                            "output_path": str(out_file.resolve()),
                            "source_video_id": cand.video_id,
                            "source_title": cand.title,
                            "source_description": cand.description,
                            "source_url": cand.url,
                            "source_channel": cand.channel,
                            "start_sec": seg.start_sec,
                            "end_sec": seg.end_sec,
                            "duration_sec": round(min(seg.end_sec - seg.start_sec, 59.0), 2),
                            "viral_score": seg.viral_score,
                            "reason": seg.reason,
                            "hook_banner": seg.hook_banner,
                            "layout_mode": seg.layout_mode,
                            "generated_copy": seg.ai_metadata or {},
                        }
                        existing.append(rec)
                        newly_created.append(rec)
        _save_manifest_reels(cfg.manifest_path, existing)
        st.success(f"Created {len(newly_created)} AI Short/Reel clip(s) (all <= 60s).")

        if publish_enabled and publish_timing == "after" and newly_created:
            _publish_records(existing, cfg.manifest_path, gap_sec=30)

st.divider()
st.subheader("Generated Reels")
reels = [r for r in _load_manifest_reels(cfg.manifest_path) if Path(r.get("output_path", "")).exists()]
for r in reels[-10:]:
    st.write(f"**{r.get('hook_banner')}** — {r.get('duration_sec')}s | Score {r.get('viral_score')} | {Path(r['output_path']).name}")
    if r.get("uploaded_youtube_url"):
        st.caption(f"Published: {r['uploaded_youtube_url']}")
