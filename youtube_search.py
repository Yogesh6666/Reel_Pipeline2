from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests
import yt_dlp

from config import EXCITEMENT_KEYWORDS, PipelineConfig

logger = logging.getLogger(__name__)

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"

LANGUAGE_MARKERS: dict[str, dict[str, Any]] = {
    "en": {
        "label": "English",
        "regex": r"\b(the|and|with|this|that|gameplay|funny|moments|crazy|insane|police|crash|physics|review|part|episode)\b",
    },
    "hi": {
        "label": "Hindi",
        "regex": r"[\u0900-\u097F]|\b(hindi|khel|masti|gadi|police|bhai|dekho|naya|game)\b",
    },
    "es": {
        "label": "Spanish",
        "regex": r"\b(el|la|los|las|con|gameplay|divertido|locura|policia|choque|espanol|español|trucos|mision)\b",
    },
    "pt": {
        "label": "Portuguese",
        "regex": r"\b(o|a|os|as|com|gameplay|engracado|engraçado|policia|fisica|física|portugues|português|missao|missão)\b",
    },
    "fr": {
        "label": "French",
        "regex": r"\b(le|la|les|avec|sur|gameplay|drole|drôle|police|voiture|francais|français|mission)\b",
    },
    "de": {
        "label": "German",
        "regex": r"\b(der|die|das|mit|und|gameplay|lustig|polizei|unfall|deutsch|mission)\b",
    },
    "ru": {
        "label": "Russian",
        "regex": r"[\u0400-\u04FF]|\b(gameplay|gta|igra|prikoly|politsiya)\b",
    },
    "ja": {
        "label": "Japanese",
        "regex": r"[\u3040-\u30FF\u4E00-\u9FFF]",
    },
    "ko": {
        "label": "Korean",
        "regex": r"[\uAC00-\uD7AF]",
    },
    "ar": {
        "label": "Arabic",
        "regex": r"[\u0600-\u06FF]",
    },
}


@dataclass
class VideoCandidate:
    video_id: str
    title: str
    url: str
    channel: str
    published_at: str
    duration_sec: int | None
    view_count: int = 0
    description: str = ""
    detected_language: str = "unknown"
    pre_score: float = 0.0


def parse_iso_timestamp(ts: str | None) -> datetime | None:
    if not ts:
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        return datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if re.fullmatch(r"\d{8}", cleaned):
        return datetime.strptime(cleaned, "%Y%m%d").replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_iso8601_duration(iso_dur: str | None) -> int | None:
    if not iso_dur:
        return None
    match = re.fullmatch(
        r"P(?:(\d+)D)?T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?",
        iso_dur.strip(),
    )
    if not match:
        return None
    days, hours, minutes, seconds = (int(x or 0) for x in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def detect_text_language(title: str, description: str) -> str:
    combined = f"{title} {description}".lower()
    best_code = "unknown"
    best_hits = 0

    for code, spec in LANGUAGE_MARKERS.items():
        hits = len(re.findall(spec["regex"], combined, flags=re.IGNORECASE))
        if hits > best_hits:
            best_hits = hits
            best_code = code

    return best_code if best_hits > 0 else "unknown"


def matches_language_filter(title: str, description: str, selected_lang: str) -> bool:
    lang = (selected_lang or "any").strip().lower()
    if lang in ("", "any", "all"):
        return True
    detected = detect_text_language(title, description)
    return detected == lang


def score_metadata_virality(title: str, description: str, duration_sec: int | None, view_count: int) -> float:
    text = f"{title} {description}".lower()
    keyword_hits = sum(1 for kw in EXCITEMENT_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", text))
    kw_score = min(keyword_hits * 1.5, 9.0)

    duration_bonus = 1.0
    if duration_sec is not None:
        if duration_sec < 15:
            duration_bonus = -3.0
        elif 30 <= duration_sec <= 1800:
            duration_bonus = 1.5
        elif duration_sec > 3600:
            duration_bonus = -1.5

    view_score = min((max(view_count, 0) ** 0.25) * 0.15, 3.0)
    return round(kw_score + duration_bonus + view_score, 3)


def _passes_filters(
    pub_dt: datetime | None,
    cutoff_after: datetime,
    cutoff_before: datetime | None,
    dur_sec: int | None,
    views: int,
    title: str,
    desc: str,
    cfg: PipelineConfig,
) -> bool:
    if pub_dt is None or pub_dt <= cutoff_after:
        return False
    if cutoff_before is not None and pub_dt >= cutoff_before:
        return False
    if views < max(0, cfg.min_views):
        return False
    if dur_sec is not None and (dur_sec < cfg.min_video_seconds or dur_sec > cfg.max_video_seconds):
        return False
    if not matches_language_filter(title, desc, cfg.language):
        return False
    return True


def search_via_youtube_api(
    cfg: PipelineConfig,
    cutoff_after: datetime,
    cutoff_before: datetime | None,
) -> list[VideoCandidate]:
    assert cfg.youtube_api_key is not None
    candidates_by_id: dict[str, VideoCandidate] = {}

    for query in cfg.queries:
        params: dict[str, Any] = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "order": "date",
            "publishedAfter": cutoff_after.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxResults": min(cfg.search_limit_per_query, 25),
            "key": cfg.youtube_api_key,
        }
        if cutoff_before is not None:
            params["publishedBefore"] = cutoff_before.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            resp = requests.get(YOUTUBE_SEARCH_URL, params=params, timeout=15)
            resp.raise_for_status()
            items = resp.json().get("items", [])
        except Exception as exc:
            logger.warning("YouTube Data API search failed for query '%s': %s", query, exc)
            continue

        video_ids = [
            item["id"]["videoId"]
            for item in items
            if item.get("id", {}).get("videoId")
        ]
        details_map: dict[str, dict[str, Any]] = {}
        if video_ids:
            try:
                v_resp = requests.get(
                    YOUTUBE_VIDEOS_URL,
                    params={
                        "part": "contentDetails,statistics,snippet",
                        "id": ",".join(video_ids),
                        "key": cfg.youtube_api_key,
                    },
                    timeout=15,
                )
                v_resp.raise_for_status()
                for v_item in v_resp.json().get("items", []):
                    details_map[v_item["id"]] = v_item
            except Exception as exc:
                logger.warning("YouTube Data API details lookup failed: %s", exc)

        for item in items:
            vid = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {})
            if not vid or vid in candidates_by_id:
                continue

            pub_dt = parse_iso_timestamp(snippet.get("publishedAt", ""))
            detail = details_map.get(vid, {})
            dur_sec = _parse_iso8601_duration(detail.get("contentDetails", {}).get("duration"))
            views = int(detail.get("statistics", {}).get("viewCount", 0) or 0)
            title = snippet.get("title", "Untitled")
            desc = snippet.get("description", "")

            if not _passes_filters(pub_dt, cutoff_after, cutoff_before, dur_sec, views, title, desc, cfg):
                continue

            assert pub_dt is not None
            detected_lang = detect_text_language(title, desc)
            score = score_metadata_virality(title, desc, dur_sec, views)
            candidates_by_id[vid] = VideoCandidate(
                video_id=vid,
                title=title,
                url=f"https://www.youtube.com/watch?v={vid}",
                channel=snippet.get("channelTitle", "Unknown"),
                published_at=pub_dt.isoformat(),
                duration_sec=dur_sec,
                view_count=views,
                description=desc[:400],
                detected_language=detected_lang,
                pre_score=score,
            )

    return list(candidates_by_id.values())


def search_via_yt_dlp(
    cfg: PipelineConfig,
    cutoff_after: datetime,
    cutoff_before: datetime | None,
) -> list[VideoCandidate]:
    candidates_by_id: dict[str, VideoCandidate] = {}
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,
        "skip_download": True,
        "ignoreerrors": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query in cfg.queries:
            search_expr = f"ytsearch{cfg.search_limit_per_query}:{query}"
            try:
                info = ydl.extract_info(search_expr, download=False)
            except Exception as exc:
                logger.warning("yt-dlp search failed for '%s': %s", query, exc)
                continue

            entries = info.get("entries") or [] if isinstance(info, dict) else []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                vid = entry.get("id")
                if not vid or vid in candidates_by_id:
                    continue

                raw_date = entry.get("timestamp") or entry.get("release_timestamp") or entry.get("upload_date")
                if isinstance(raw_date, (int, float)):
                    pub_dt = datetime.fromtimestamp(raw_date, tz=timezone.utc)
                else:
                    pub_dt = parse_iso_timestamp(str(raw_date) if raw_date else None)

                dur_raw = entry.get("duration")
                dur_sec = int(dur_raw) if isinstance(dur_raw, (int, float)) else None
                title = entry.get("title") or "Untitled"
                desc = entry.get("description") or ""
                views = int(entry.get("view_count") or 0)

                if not _passes_filters(pub_dt, cutoff_after, cutoff_before, dur_sec, views, title, desc, cfg):
                    continue

                assert pub_dt is not None
                url = entry.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
                detected_lang = detect_text_language(title, desc)
                score = score_metadata_virality(title, desc, dur_sec, views)
                candidates_by_id[vid] = VideoCandidate(
                    video_id=vid,
                    title=title,
                    url=url,
                    channel=entry.get("uploader") or entry.get("channel") or "Unknown",
                    published_at=pub_dt.isoformat(),
                    duration_sec=dur_sec,
                    view_count=views,
                    description=desc[:400],
                    detected_language=detected_lang,
                    pre_score=score,
                )

    return list(candidates_by_id.values())


def discover_gta6_videos(cfg: PipelineConfig) -> list[VideoCandidate]:
    cutoff_after = parse_iso_timestamp(cfg.published_after_iso)
    if cutoff_after is None:
        raise ValueError(f"Invalid published_after timestamp: {cfg.published_after_iso}")

    cutoff_before = parse_iso_timestamp(cfg.published_before_iso) if cfg.published_before_iso else None

    if cfg.youtube_api_key:
        logger.info("Searching YouTube Data API v3 after %s...", cutoff_after.isoformat())
        found = search_via_youtube_api(cfg, cutoff_after, cutoff_before)
        if not found:
            found = search_via_yt_dlp(cfg, cutoff_after, cutoff_before)
    else:
        logger.info("Searching via yt-dlp after %s...", cutoff_after.isoformat())
        found = search_via_yt_dlp(cfg, cutoff_after, cutoff_before)

    ranked = sorted(found, key=lambda c: (c.view_count, c.pre_score), reverse=True)
    return ranked[: cfg.max_candidate_videos]