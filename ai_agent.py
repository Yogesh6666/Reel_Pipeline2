from __future__ import annotations

import json
import re
from typing import Any

import requests


def _clean_topic_tags(title: str, description: str) -> list[str]:
    text = f"{title} {description}".lower()
    words = re.findall(r"[a-z0-9]{3,18}", text)
    stop = {
        "the", "and", "for", "with", "this", "that", "from", "video", "clip",
        "shorts", "reels", "part", "official", "full", "watch", "live", "new",
        "best", "more", "just", "have", "your", "into", "about", "when", "what",
    }
    tags: list[str] = []
    for w in words:
        if w not in stop and w not in tags:
            tags.append(w)
        if len(tags) >= 5:
            break
    return tags or ["shorts", "reels", "viral"]


def _call_gemini_hook(prompt: str, api_key: str) -> dict[str, Any] | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
    }
    try:
        r = requests.post(url, json=payload, timeout=12)
        r.raise_for_status()
        txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(txt)
        if isinstance(data, dict) and data.get("banner") and data.get("title"):
            return data
    except Exception:
        return None
    return None


def _call_groq_hook(prompt: str, api_key: str) -> dict[str, Any] | None:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile",
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You are a short-form video hook agent. Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=12)
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"]
        data = json.loads(txt)
        if isinstance(data, dict) and data.get("banner") and data.get("title"):
            return data
    except Exception:
        return None
    return None


def generate_ai_hook_and_metadata(
    title: str,
    description: str,
    reason: str,
    duration_sec: float,
    viral_score: float,
    channel: str = "",
    is_song: bool = False,
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
) -> dict[str, Any]:
    tags = _clean_topic_tags(title, description)
    prompt = (
        "Create a punchy vertical Short/Reel package as JSON with keys: "
        "banner (<=42 chars, no hashtags), title (<=92 chars, include #Shorts), "
        "description (<=260 chars), hashtags (list of 4-6 short tags).\n"
        f"Source title: {title}\n"
        f"Source description: {description[:280]}\n"
        f"Detected climax/reason: {reason}\n"
        f"Clip length: {duration_sec:.1f}s | Viral score: {viral_score}/10 | Song mode: {is_song}"
    )

    llm_data: dict[str, Any] | None = None
    if gemini_api_key:
        llm_data = _call_gemini_hook(prompt, gemini_api_key)
    if llm_data is None and groq_api_key:
        llm_data = _call_groq_hook(prompt, groq_api_key)

    if llm_data:
        hashtags = [str(t).lstrip("#") for t in (llm_data.get("hashtags") or []) if str(t).strip()][:6]
        if not hashtags:
            hashtags = tags + ["Shorts", "Reels"]
        return {
            "banner": str(llm_data["banner"])[:48],
            "title": str(llm_data["title"])[:98],
            "description": str(llm_data["description"])[:4500],
            "tags": hashtags[:12],
            "category_id": "24" if is_song else "22",
            "agent_mode": "llm",
        }

    clean_title = re.sub(r"\s+", " ", (title or "Viral Clip")).strip()
    short_topic = " ".join(clean_title.split()[:5]).upper()
    low = f"{reason} {clean_title} {description}".lower()

    if is_song:
        banner = f"WAIT FOR THIS BEAT: {short_topic[:22]}"
        yt_title = f"{clean_title[:68]} - Best Part #Shorts"
    elif any(k in low for k in ("crash", "explosion", "physics", "fail", "insane", "crazy")):
        banner = f"NO WAY THAT JUST HAPPENED: {short_topic[:14]}"
        yt_title = f"Wait For The Climax - {clean_title[:62]} #Shorts"
    elif any(k in low for k in ("funny", "hilarious", "wtf", "reaction")):
        banner = "NOBODY SAW THIS COMING"
        yt_title = "You Won't Believe This Reaction #Shorts"
    else:
        banner = "WATCH TILL THE END"
        yt_title = f"{clean_title[:72]} #Shorts"

    credit = f"Source: {clean_title[:90]}" + (f" ({channel})" if channel else "")
    desc = (
        f"{banner}\n\n"
        f"Climax detected: {reason} ({duration_sec:.1f}s | Score {viral_score}/10)\n"
        f"{credit}\n\n"
        + " ".join(f"#{t}" for t in (tags + ["Shorts", "Reels", "Viral"]))
    )
    return {
        "banner": banner[:48],
        "title": yt_title[:98],
        "description": desc[:4500],
        "tags": (tags + ["Shorts", "Reels", "Viral"])[:12],
        "category_id": "24" if is_song else "22",
        "agent_mode": "local_agent",
    }
