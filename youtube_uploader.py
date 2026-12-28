from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow, InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]


def generate_hook_metadata(reel_record: dict[str, Any], index: int = 1) -> dict[str, Any]:
    reason = str(reel_record.get("reason", "")).lower()
    src_title = str(reel_record.get("source_title", "GTA 6 Gameplay")).strip()
    channel = str(reel_record.get("source_channel", "")).strip()
    score = reel_record.get("viral_score", 8.5)

    if "song" in reason:
        hooks = [
            "THIS TREND GOES CRAZY 🔥🎶😱 #Shorts",
            "BEST PART OF THIS SOUND 💯🎶 #Shorts",
        ]
    elif any(k in reason for k in ("physics", "crash", "ragdoll", "explosion")):
        hooks = [
            "GTA 6 Physics Are UNREAL 🤯💥 #Shorts",
            "NO WAY GTA 6 Just Did This 😂🚗 #Shorts",
        ]
    elif any(k in reason for k in ("police", "wanted")):
        hooks = [
            "GTA 6 Police AI Is Brutal 🚨😱 #Shorts",
            "5-Star Chaos In GTA 6 Already?! 🚓💥 #Shorts",
        ]
    else:
        hooks = [
            "GTA 6 Already Doing THIS?! 🤯🔥 #Shorts",
            "Peak Chaos In 20 Seconds 😂💥 #Shorts",
        ]

    rng = random.Random(f"{reel_record.get('output_path', '')}_{index}")
    title = rng.choice(hooks)[:98]
    clean_src = re.sub(r"\s+", " ", src_title)[:90]
    credit_line = f"🎮 Source: {clean_src}" + (f" ({channel})" if channel else "")
    description = (
        f"🔥 Pure chaos and nonstop moments! 🤯💥\n\n"
        f"⚡ Highlight: {reel_record.get('reason', 'High-energy moment')} (Score: {score}/10)\n"
        f"{credit_line}\n\n"
        f"#GTA6 #Shorts #GamingShorts #ViralClips"
    )
    return {
        "title": title,
        "description": description,
        "tags": ["GTA 6", "Shorts", "gaming shorts", "viral clips"],
        "category_id": "20",
    }


def build_web_oauth_flow(client_secrets_path: Path, redirect_uri: str) -> Flow:
    return Flow.from_client_secrets_file(
        str(client_secrets_path),
        scopes=YOUTUBE_UPLOAD_SCOPE,
        redirect_uri=redirect_uri,
    )


def get_authenticated_youtube_service(
    client_secrets_path: Path = Path("client_secrets.json"),
    token_path: Path = Path("token.json"),
    token_json_override: str | None = None,
):
    creds: Credentials | None = None
    if token_json_override:
        creds = Credentials.from_authorized_user_info(json.loads(token_json_override), YOUTUBE_UPLOAD_SCOPE)
    elif token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPE)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            if token_path.exists() and not token_json_override:
                token_path.write_text(creds.to_json(), encoding="utf-8")
        elif client_secrets_path.exists():
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets_path), YOUTUBE_UPLOAD_SCOPE)
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise FileNotFoundError("Missing YouTube OAuth token or client_secrets.json.")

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
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube_service.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    vid = response.get("id", "")
    return {
        "youtube_video_id": vid,
        "youtube_url": f"https://www.youtube.com/shorts/{vid}",
        "privacy_status": privacy_status,
        "title": title,
    }
