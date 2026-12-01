from __future__ import annotations

import json
import time as pytime
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from config import PipelineConfig
from highlight_finder import HighlightSegment, download_candidate_video, find_highlights_in_video
from reel_builder import render_vertical_reel
from youtube_search import LANGUAGE_MARKERS, VideoCandidate, discover_gta6_videos
from youtube_uploader import (
    generate_hook_metadata,
    get_authenticated_youtube_service,
    upload_short_to_youtube,
)

st.set_page_config(page_title="GTA 6 Viral Reel Studio", page_icon="🎬", layout="wide")


def _load_manifest_reels(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("reels"), list):
            return loaded["reels"]
    except Exception:
        pass
    return []


def _save_manifest_reels(manifest_path: Path, reels: list[dict[str, Any]]) -> None:
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reels_count": len(reels),
        "reels": reels,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _update_manifest(manifest_path: Path, new_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing = _load_manifest_reels(manifest_path)
    combined = existing + new_records
    _save_manifest_reels(manifest_path, combined)
    return combined


def _format_duration(sec: int | None) -> str:
    if not sec or sec <= 0:
        return "Unknown"
    mins, rem = divmod(int(sec), 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}:{mins:02d}:{rem:02d}" if hrs else f"{mins}:{rem:02d}"


st.title("🎬 GTA 6 Viral Reel Studio")
st.caption("Search GTA 6 gameplay, generate high-bitrate 9:16 reels, and auto-publish Shorts with emoji hooks.")

# --- Sidebar Filters & Quality Settings ---
with st.sidebar:
    st.header("1. Search & Filters")
    search_query = st.text_input("Search Query", value="GTA 6 gameplay funny crazy physics")
    extra_queries_raw = st.text_area(
        "Additional Queries (one per line, optional)",
        value="GTA 6 funny moments\nGTA 6 crazy physics",
        height=80,
    )

    published_after_date = st.date_input("Published After (UTC)", value=date(2026, 11, 18))
    use_before_date = st.checkbox("Set Published Before date", value=False)
    published_before_date = (
        st.date_input("Published Before (UTC)", value=date(2026, 11, 21))
        if use_before_date
        else None
    )

    min_views = st.number_input("Minimum Views", min_value=0, max_value=100_000_000, value=0, step=1000)

    lang_options = {"any": "Any Language (Title/Desc)"} | {
        code: f"{info['label']} ({code})" for code, info in LANGUAGE_MARKERS.items()
    }
    selected_lang = st.selectbox(
        "Language Used (Title & Description)",
        options=list(lang_options.keys()),
        format_func=lambda k: lang_options[k],
        index=0,
    )

    max_results = st.slider("Max Videos to Show", min_value=3, max_value=25, value=10)

    st.divider()
    st.header("2. High-Quality Reel Settings")
    hook_text = st.text_input("Top Hook Banner", value="GTA 6 ALREADY DOING THIS?!")
    reel_duration = st.slider("Reel Length (seconds)", min_value=10.0, max_value=60.0, value=24.0, step=2.0)
    video_bitrate = st.selectbox("Target Video Bitrate", options=["6M", "8M", "12M", "16M"], index=1)

    run_search = st.button("🔍 Search Videos", type="primary", use_container_width=True)

after_dt = datetime.combine(published_after_date, time.min, tzinfo=timezone.utc)
before_dt = (
    datetime.combine(published_before_date, time.max, tzinfo=timezone.utc)
    if published_before_date is not None
    else None
)

all_queries = [q.strip() for q in [search_query, *extra_queries_raw.splitlines()] if q.strip()]

cfg = PipelineConfig(
    published_after_iso=after_dt.isoformat(),
    published_before_iso=before_dt.isoformat() if before_dt else None,
    min_views=int(min_views),
    language=selected_lang,
    queries=all_queries or ["GTA 6 gameplay"],
    search_limit_per_query=max(6, max_results),
    max_candidate_videos=max_results,
    reel_duration_sec=float(reel_duration),
    hook_banner_text=hook_text,
    video_bitrate=video_bitrate,
    maxrate=f"{int(video_bitrate[:-1]) + 4}M",
    bufsize=f"{(int(video_bitrate[:-1]) + 4) * 2}M",
)
cfg.ensure_dirs()

if "candidates" not in st.session_state:
    st.session_state["candidates"] = []

if run_search:
    with st.spinner("Searching YouTube and applying filters..."):
        st.session_state["candidates"] = discover_gta6_videos(cfg)

candidates: list[VideoCandidate] = st.session_state.get("candidates", [])

# --- Step 1: Select a Video ---
st.subheader("Step 1: Select a Video")
if not candidates:
    st.info("Click **Search Videos** in the sidebar to load matching GTA 6 videos.")
else:
    labels = [
        f"[{c.detected_language.upper()}] {c.title} — {c.channel} ({c.view_count:,} views | {_format_duration(c.duration_sec)} | {c.published_at[:10]})"
        for c in candidates
    ]
    selected_idx = st.selectbox(
        "Choose a video from the results:",
        options=range(len(candidates)),
        format_func=lambda idx: labels[idx],
    )
    chosen_video = candidates[selected_idx]

    col_meta1, col_meta2, col_meta3 = st.columns(3)
    col_meta1.metric("Views", f"{chosen_video.view_count:,}")
    col_meta2.metric("Duration", _format_duration(chosen_video.duration_sec))
    col_meta3.metric("Detected Lang (Title/Desc)", chosen_video.detected_language.upper())

    st.write(f"**Channel:** {chosen_video.channel} | **Published:** {chosen_video.published_at} | [Watch on YouTube]({chosen_video.url})")

    st.divider()

    # --- Step 2: Choose Number of Reels & Generate ---
    st.subheader("Step 2: Choose How Many Reels to Generate")
    num_reels_to_make = st.number_input(
        "Number of reels to generate from this video",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
    )

    if st.button("🚀 Download Best Quality & Generate Reels", type="primary"):
        progress = st.progress(0, text="Downloading highest available source resolution...")
        local_video = download_candidate_video(chosen_video, cfg, high_quality=True)

        if not local_video or not local_video.exists():
            st.error("Could not download the selected video. Try another video or check your connection.")
        else:
            progress.progress(35, text="Analyzing audio spikes, motion bursts, and excitement cues...")
            segments: list[HighlightSegment] = find_highlights_in_video(
                chosen_video,
                local_video,
                cfg,
                top_k_per_video=int(num_reels_to_make),
            )

            if not segments:
                st.warning("No highlight segments could be extracted from this video.")
            else:
                new_records: list[dict[str, Any]] = []
                total_to_render = len(segments)
                for i, seg in enumerate(segments, start=1):
                    pct = 35 + int((i / total_to_render) * 60)
                    progress.progress(pct, text=f"Rendering high-bitrate 9:16 reel {i}/{total_to_render}...")
                    out_file = render_vertical_reel(seg, i, cfg)
                    if out_file and out_file.exists() and out_file.stat().st_size > 1024:
                        rec: dict[str, Any] = {
                            "output_path": str(out_file.resolve()),
                            "source_video_id": chosen_video.video_id,
                            "source_title": chosen_video.title,
                            "source_url": chosen_video.url,
                            "source_channel": chosen_video.channel,
                            "published_at": chosen_video.published_at,
                            "detected_language": chosen_video.detected_language,
                            "start_sec": seg.start_sec,
                            "end_sec": seg.end_sec,
                            "duration_sec": round(seg.end_sec - seg.start_sec, 2),
                            "viral_score": seg.viral_score,
                            "reason": seg.reason,
                        }
                        rec["generated_copy"] = generate_hook_metadata(rec, index=i)
                        new_records.append(rec)

                _update_manifest(cfg.manifest_path, new_records)
                progress.progress(100, text="Done!")
                st.success(f"Generated {len(new_records)} reel(s) in `{cfg.reels_dir}`.")

st.divider()

# --- Step 3: Auto-Publish Reels to YouTube ---
st.subheader("Step 3: Auto-Publish Reels to YouTube")

all_reels = [
    r for r in _load_manifest_reels(cfg.manifest_path)
    if Path(r.get("output_path", "")).exists() and Path(r.get("output_path", "")).stat().st_size > 1024
]

if not all_reels:
    st.info("No valid rendered reels found yet. Generate reels above first.")
else:
    unposted_indices = [idx for idx, r in enumerate(all_reels) if not r.get("uploaded_youtube_url")]
    st.write(f"**Ready Reels:** {len(all_reels)} total ({len(unposted_indices)} not yet uploaded)")

    col_u1, col_u2, col_u3 = st.columns(3)
    gap_seconds = col_u1.number_input(
        "Gap between uploads (seconds)",
        min_value=0,
        max_value=86400,
        value=60,
        step=30,
        help="Default is 60s (1 minute). Tip: 7200s+ (2 hrs) or posting 1-by-1 avoids Shorts feed cannibalization.",
    )
    privacy_mode = col_u2.selectbox("Visibility", options=["public", "unlisted", "private"], index=0)
    upload_mode = col_u3.selectbox(
        "Batch Mode",
        options=["All unposted reels", "Only 1 reel (1-by-1)"],
        index=0,
    )

    # Preview auto-generated emoji title & description for each unposted reel
    target_indices = unposted_indices[:1] if upload_mode == "Only 1 reel (1-by-1)" else unposted_indices

    for idx in target_indices:
        rec = all_reels[idx]
        if "generated_copy" not in rec:
            rec["generated_copy"] = generate_hook_metadata(rec, index=idx + 1)
        copy_data = rec["generated_copy"]

        with st.expander(f"🎬 {Path(rec['output_path']).name} — {copy_data['title']}", expanded=(len(target_indices) <= 3)):
            st.video(rec["output_path"])
            copy_data["title"] = st.text_input(
                "YouTube Shorts Title / Caption",
                value=copy_data["title"],
                key=f"yt_title_{idx}",
            )
            copy_data["description"] = st.text_area(
                "Description & Hashtags",
                value=copy_data["description"],
                height=160,
                key=f"yt_desc_{idx}",
            )

    if not target_indices:
        st.success("All generated reels in `output/manifest.json` have already been uploaded!")
    else:
        if st.button(f"📤 Upload {len(target_indices)} Reel(s) to YouTube ({privacy_mode.upper()})", type="primary"):
            try:
                yt_service = get_authenticated_youtube_service()
            except Exception as auth_exc:
                st.error(f"YouTube OAuth setup needed: {auth_exc}")
            else:
                upload_progress = st.progress(0, text="Starting YouTube upload...")
                status_box = st.empty()

                for step_num, idx in enumerate(target_indices, start=1):
                    rec = all_reels[idx]
                    copy_data = rec.get("generated_copy") or generate_hook_metadata(rec, index=idx + 1)
                    vid_path = Path(rec["output_path"])

                    status_box.info(f"Uploading {step_num}/{len(target_indices)}: **{copy_data['title']}**")
                    try:
                        res = upload_short_to_youtube(
                            youtube_service=yt_service,
                            video_path=vid_path,
                            title=copy_data["title"],
                            description=copy_data["description"],
                            tags=copy_data.get("tags", ["GTA 6", "Shorts"]),
                            privacy_status=privacy_mode,
                        )
                        rec["uploaded_youtube_url"] = res["youtube_url"]
                        rec["uploaded_at_utc"] = datetime.now(timezone.utc).isoformat()
                        _save_manifest_reels(cfg.manifest_path, all_reels)
                        st.success(f"✅ Published ({privacy_mode}): [{res['title']}]({res['youtube_url']})")
                    except Exception as up_exc:
                        st.error(f"❌ Failed uploading `{vid_path.name}`: {up_exc}")
                        continue

                    upload_progress.progress(int((step_num / len(target_indices)) * 100))

                    # Wait the configured gap before posting the next reel
                    if step_num < len(target_indices) and gap_seconds > 0:
                        for remaining in range(int(gap_seconds), 0, -1):
                            status_box.warning(
                                f"⏳ Waiting {remaining}s before publishing reel {step_num + 1}/{len(target_indices)}..."
                            )
                            pytime.sleep(1)

                status_box.success("🎉 Finished uploading batch to YouTube!")