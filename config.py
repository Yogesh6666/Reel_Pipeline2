from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_QUERIES: list[str] = [
    "viral moments",
    "funny clips",
    "insane reactions",
    "best highlights",
]

EXCITEMENT_KEYWORDS: tuple[str, ...] = (
    "glitch",
    "bug",
    "crash",
    "insane",
    "crazy",
    "funny",
    "hilarious",
    "ai",
    "physics",
    "explosion",
    "fail",
    "wtf",
    "unbelievable",
    "clutch",
    "plot twist",
    "shocking",
    "viral",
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
    min_video_seconds: int = 10
    max_video_seconds: int = 7200
    min_reel_duration_sec: float = 12.0
    max_reel_duration_sec: float = 55.0
    default_reel_duration_sec: float = 24.0
    max_reels: int = 5
    window_step_sec: float = 4.0
    youtube_api_key: str | None = field(default_factory=lambda: os.getenv("YOUTUBE_API_KEY"))
    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    cookies_file: str | None = field(default_factory=lambda: os.getenv("YTDLP_COOKIES_FILE"))
    publish_enabled: bool = False
    publish_timing: str = "after"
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
    def uploads_dir(self) -> Path:
        return self.work_dir / "uploads"

    @property
    def reels_dir(self) -> Path:
        return self.output_dir / "reels"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "manifest.json"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.reels_dir.mkdir(parents=True, exist_ok=True)
