from __future__ import annotations

import logging
import random
import re
import json
import streamlit as st
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

logger = logging.getLogger(__name__)

YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]


def generate_hook_metadata(reel_record: dict[str, Any], index: int = 1) -> dict[str, Any]:
    """
    Generates an emoji-rich, high-CTR YouTube Shorts title/caption, description,
    and tags from the reel's metadata and detected highlight reason.
    """
    reason = str(reel_record.get("reason", "")).lower()
    src_title = str(reel_record.get("source_title", "GTA 6 Gameplay")).strip()
    channel = str(reel_record.get("source_channel", "")).strip()
    score = reel_record.get("viral_score", 8.5)

    # Pick hook templates matched to what happened in the clip
    if any(k in reason for k in ("physics", "crash", "ragdoll", "explosion")):
        hook_templates = [
            "GTA 6 Physics Are UNREAL 🤯💥 Wait For The End! 😱 #Shorts",
            "NO WAY GTA 6 Just Did This 😂🚗💥 #GTA6 #Shorts",
            "GTA 6 Ragdoll & Crash Physics Hit Different 🔥💀 #Shorts",
        ]
    elif any(k in reason for k in ("police", "wanted")):
        hook_templates = [
            "GTA 6 Police AI Is Brutal 🚨😱 Watch What Happens! 🔥 #Shorts",
            "5-Star Chaos In GTA 6 Already?! 🚓💥😂 #GTA6 #Shorts",
            "You CANNOT Escape GTA 6 Cops Like This 🚨🤯 #Shorts",
        ]
    elif any(k in reason for k in ("glitch", "bug", "ai", "npc")):
        hook_templates = [
            "GTA 6 NPCs Are Built Different 😂🤖 Watch This! 🔥 #Shorts",
            "GTA 6 Already Breaking Reality?! 🤯🐛😂 #GTA6 #Shorts",
            "Smartest (Or Craziest) NPC Moment In GTA 6 💀🔥 #Shorts",
        ]
    else:
        hook_templates = [
            "GTA 6 Already Doing THIS?! 🤯🔥 Watch Till The End! 😱 #Shorts",
            "Peak GTA 6 Chaos In 20 Seconds 😂💥🎮 #GTA6 #Shorts",
            "This GTA 6 Moment Caught Everyone Off Guard 😱🔥 #Shorts",
        ]

    rng = random.Random(f"{reel_record.get('output_path', '')}_{index}")
    title = rng.choice(hook_templates)
    # YouTube titles max out at 100 characters
    if len(title) > 98:
        title = title[:95].rstrip() + "..."

    clean_src = re.sub(r"\s+", " ", src_title)[:90]
    credit_line = f"🎮 Gameplay source: {clean_src}" + (f" ({channel})" if channel else "")

    description = (
        f"🔥 GTA 6 is pure chaos and we’re here for every second of it! 🤯💥\n\n"
        f"⚡ Highlight Moment: {reel_record.get('reason', 'Insane GTA 6 action & reaction')} (Hype Score: {score}/10)\n"
        f"{credit_line}\n\n"
        f"👇 Drop a 😂 or 🤯 in the comments if you saw that coming!\n"
        f"🔔 Subscribe for daily GTA 6 funny moments, crazy physics, glitches & epic stunts! 🚀🎮\n\n"
        f"#GTA6 #GrandTheftAuto6 #GTA6Gameplay #GTA6FunnyMoments #GTA6Physics "
        f"#GamingShorts #ViralGaming #RockstarGames #Shorts"
    )

    tags = [
        "GTA 6",
        "Grand Theft Auto 6",
        "GTA 6 gameplay",
        "GTA 6 funny moments",
        "GTA 6 physics",
        "GTA 6 clips",
        "GTA VI",
        "gaming shorts",
        "viral gaming moments",
        "Shorts",
    ]

    return {
        "title": title,
        "description": description,
        "tags": tags,
        "category_id": "20",  # Gaming
    }


def get_authenticated_youtube_service(
    client_secrets_path: Path = Path("client_secrets.json"),
    token_path: Path = Path("token.json"),
):
    creds: Credentials | None = None

    # 1. Cloud deployment mode: load pre-authorized token from Streamlit Secrets
    if "youtube_token_json" in st.secrets:
        token_info = json.loads(st.secrets["youtube_token_json"])
        creds = Credentials.from_authorized_user_info(token_info, YOUTUBE_UPLOAD_SCOPE)
    elif token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPE)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            if token_path.exists():
                token_path.write_text(creds.to_json(), encoding="utf-8")
        elif client_secrets_path.exists():
            flow = InstalledAppFlow.from_client_secrets_file(
                str(client_secrets_path),
                YOUTUBE_UPLOAD_SCOPE,
            )
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise FileNotFoundError(
                "Add 'youtube_token_json' in Streamlit Secrets (copy contents of your local token.json)."
            )

    return build("youtube", "v3", credentials=creds)


def upload_short_to_youtube(
    youtube_service,
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    privacy_status: str = "public",
    category_id: str = "20",
) -> dict[str, str]:
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise FileNotFoundError(f"Video file is missing or empty: {video_path}")

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=4 * 1024 * 1024,
        resumable=True,
    )

    request = youtube_service.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response.get("id", "")
    return {
        "youtube_video_id": video_id,
        "youtube_url": f"https://www.youtube.com/shorts/{video_id}",
        "privacy_status": privacy_status,
        "title": title,
    }