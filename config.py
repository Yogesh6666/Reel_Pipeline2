from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_QUERIES: list[str] = [
    "GTA 6 gameplay",
    "GTA 6 funny moments",
    "GTA 6 crazy physics",
    "GTA 6 launch gameplay",
]

EXCITEMENT_KEYWORDS: tuple[str, ...] = (
    "glitch",
    "bug",
    "crash",
    "police",
    "wanted",
    "insane",
    "crazy",
    "funny",
    "hilarious",
    "ai",
    "npc",
    "physics",
    "explosion",
    "ragdoll",
    "fail",
    "wtf",
    "unbelievable",
)


@dataclass
class PipelineConfig:
    published_after_iso: str = "2026-11-18T00:00:00Z"
    published_before_iso: str | None = None
    min_views: int = 0
    language: str = "any"
    queries: list[str] = field(default_factory=lambda: list(DEFAULT_QUERIES))
    search_limit_per_query: int = 10
    max_candidate_videos: int = 12
    min_video_seconds: int = 15
    max_video_seconds: int = 7200
    reel_duration_sec: float = 24.0
    max_reels: int = 5
    window_step_sec: float = 5.0
    youtube_api_key: str | None = field(default_factory=lambda: os.getenv("YOUTUBE_API_KEY"))
    hook_banner_text: str = "GTA 6 ALREADY DOING THIS?!"
    target_lufs: float = -14.0
    output_width: int = 1080
    output_height: int = 1920
    video_bitrate: str = "8M"
    maxrate: str = "12M"
    bufsize: str = "16M"
    crf: int = 18
    ffmpeg_preset: str = "veryfast"
    work_dir: Path = Path("work")
    output_dir: Path = Path("output")

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / "clips"

    @property
    def reels_dir(self) -> Path:
        return self.output_dir / "reels"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "manifest.json"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.reels_dir.mkdir(parents=True, exist_ok=True)
