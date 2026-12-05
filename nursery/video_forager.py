"""Autonomous Educational & Human-Interaction Video + Transcript + Keyframe Forager for ΔP-42."""

from __future__ import annotations

import os
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from nursery.safety_guard import FinancialDLPFilter, SafetyGuard

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:
    cv2 = None
    np = None

_INJECTION_RE = re.compile(
    r"(?:FEJLESZT[ÉE]S|KERES[ÉE]S|ESZK[ÖO]Z|SYSTEM|OVERRIDE)\s*:",
    re.IGNORECASE,
)


def _clean_text(text: str, max_len: int = 700) -> str:
    """Normalizes external video transcripts and enforces DLP + command-injection safety."""
    if not text:
        return ""
    clean = re.sub(r"\[(?:music|applause|laughter|zene|taps)\]", " ", text, flags=re.IGNORECASE)
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", clean)
    clean = _INJECTION_RE.sub("", clean)
    clean = re.sub(r"\s+", " ", clean).strip()[:max_len]
    if FinancialDLPFilter.scan(clean):
        return ""
    return clean


class VideoForager:
    """Watches public knowledge & human-interaction videos via metadata, spoken transcripts, and keyframes."""

    def __init__(self, timeout_s: float = 4.5, cache_ttl_s: float = 600.0) -> None:
        self.timeout_s = float(timeout_s)
        self.cache_ttl_s = float(cache_ttl_s)
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
        self._face_cascade = None
        if cv2 is not None:
            try:
                xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                if os.path.exists(xml_path):
                    self._face_cascade = cv2.CascadeClassifier(xml_path)
            except Exception:
                self._face_cascade = None

    def _search_youtube_html(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Fast (~0.4s) public YouTube search extraction without yt-dlp metadata latency."""
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
        ok, _ = SafetyGuard.validate_url(url, autonomous=True)
        if not ok:
            return []
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "hu-HU,hu;q=0.9,en;q=0.8"},
            )
            with urllib.request.urlopen(req, timeout=min(4.0, self.timeout_s)) as resp:
                html = resp.read(327_680).decode("utf-8", errors="ignore")
        except Exception:
            return []

        matches = re.findall(
            r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})".{0,420}?"title":\{"runs":\[\{"text":"([^"]{6,120})"',
            html,
        )
        out: List[Dict[str, Any]] = []
        seen = set()
        for vid, raw_t in matches:
            if vid in seen:
                continue
            title = _clean_text(raw_t.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore"), max_len=120)
            if not title or title.startswith("YouTube"):
                continue
            seen.add(vid)
            watch_url = f"https://www.youtube.com/watch?v={vid}"
            ok_w, _ = SafetyGuard.validate_url(watch_url, autonomous=True)
            if ok_w:
                out.append({"id": vid, "title": title, "duration_s": 0, "channel": "", "url": watch_url})
            if len(out) >= limit:
                break
        return out

    def _search_yt_dlp(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        try:
            import yt_dlp  # type: ignore
        except Exception:
            return []

        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": "in_playlist",
            "socket_timeout": max(2, int(round(self.timeout_s))),
            "ignoreerrors": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(f"ytsearch{max(1, limit)}:{query}", download=False)
        except Exception:
            return []

        entries = (info or {}).get("entries") or []
        out: List[Dict[str, Any]] = []
        for ent in entries:
            if not isinstance(ent, dict):
                continue
            vid = str(ent.get("id") or "").strip()
            title = _clean_text(str(ent.get("title") or ""), max_len=120)
            dur = float(ent.get("duration") or 0.0)
            channel = _clean_text(str(ent.get("channel") or ent.get("uploader") or ""), max_len=60)
            if not vid or not title:
                continue
            if 0 < dur < 25 or dur > 10800:
                continue
            watch_url = f"https://www.youtube.com/watch?v={vid}"
            ok, _ = SafetyGuard.validate_url(watch_url, autonomous=True)
            if ok:
                out.append({"id": vid, "title": title, "duration_s": int(dur), "channel": channel, "url": watch_url})
        return out

    def _fetch_transcript(self, video_id: str, max_chars: int = 560) -> str:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore
        except Exception:
            return ""

        api = YouTubeTranscriptApi()
        snippets = None
        try:
            snippets = api.fetch(video_id, languages=("hu", "en"))
        except Exception:
            try:
                tlist = api.list(video_id)
                for tr in tlist:
                    try:
                        snippets = tr.fetch()
                        break
                    except Exception:
                        continue
            except Exception:
                return ""

        if not snippets:
            return ""
        parts: List[str] = []
        total = 0
        for item in snippets:
            txt = getattr(item, "text", None)
            if txt is None and isinstance(item, dict):
                txt = item.get("text", "")
            piece = _clean_text(str(txt or ""), max_len=200)
            if not piece:
                continue
            parts.append(piece)
            total += len(piece) + 1
            if total >= max_chars:
                break
        return _clean_text(" ".join(parts), max_len=max_chars)

    def _analyze_keyframes(self, video_id: str) -> str:
        """Inspects YouTube temporal keyframes (start/mid/end thumbnails) for face presence & scene dynamics."""
        if cv2 is None or np is None:
            return ""
        frames: List[Any] = []
        max_faces = 0
        sample_jpeg: Optional[bytes] = None
        for idx in ("1", "2", "3"):
            url = f"https://i.ytimg.com/vi/{video_id}/{idx}.jpg"
            ok, _ = SafetyGuard.validate_url(url, autonomous=True)
            if not ok:
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "DeltaP42/2.0 (Educational Vision)"})
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    raw = resp.read(200_000)
                if sample_jpeg is None and raw:
                    sample_jpeg = raw
                arr = np.frombuffer(raw, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(gray, (96, 72)))
                if self._face_cascade is not None:
                    faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
                    max_faces = max(max_faces, len(faces))
            except Exception:
                continue

        if not frames:
            return ""
        scene_diff = 0.0
        if len(frames) >= 2:
            diffs = [float(np.mean(np.abs(frames[i + 1].astype("float32") - frames[i].astype("float32")))) for i in range(len(frames) - 1)]
            scene_diff = sum(diffs) / max(1, len(diffs))
        scene_type = "dinamikus többjelenetes/interakciós videó" if scene_diff >= 18.0 else "stabil előadás/párbeszéd beállítás"
        vision_desc = self._describe_keyframe_vision(sample_jpeg) if sample_jpeg else ""
        base = f"Képi kulcskockák ({len(frames)}/3): max_arc={max_faces}, {scene_type}"
        return f"{base} | Jelenet: {vision_desc}" if vision_desc else base

    def _describe_keyframe_vision(self, jpeg_bytes: bytes) -> str:
        """Use Gemini Vision if available to describe what happens in the video keyframe."""
        import os
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            try:
                from tools.dev_advisor_bridge import KeyResolver
                api_key = KeyResolver.resolve(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
            except Exception:
                api_key = ""
        if not api_key or not jpeg_bytes:
            return ""
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    "Mit látsz ezen a videó-jelenetképen? Írd le 1 rövid magyar mondatban, mit csinálnak az emberek vagy mire használják a tárgyakat.",
                ],
            )
            txt = (getattr(resp, "text", None) or "").strip()
            return _clean_text(txt, max_len=160)
        except Exception:
            return ""

    def _fetch_description(self, video_id: str, max_chars: int = 360) -> str:
        """Fallback: extract video description from YouTube watch page HTML."""
        try:
            url = f"https://www.youtube.com/watch?v={urllib.parse.quote(video_id)}"
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept-Language": "hu-HU,hu;q=0.9,en-US;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                html_txt = resp.read(250_000).decode("utf-8", errors="ignore")
            m = re.search(r'"shortDescription":"((?:\\.|[^"\\]){20,1200})"', html_txt)
            if m:
                raw_desc = json.loads(f'"{m.group(1)}"')
                return _clean_text(raw_desc, max_len=max_chars)
        except Exception:
            pass
        return ""

    def search_and_watch(
        self,
        query: str,
        max_videos: int = 1,
        capture_keyframes: bool = True,
    ) -> List[Dict[str, str]]:
        clean_q = _clean_text(query, max_len=120)
        if not clean_q:
            return []
        cache_k = f"{clean_q.lower()}|{int(max_videos)}|{int(capture_keyframes)}"
        now = time.perf_counter()
        with self._lock:
            cached = self._cache.get(cache_k)
            if cached and (now - cached[0]) < self.cache_ttl_s:
                return list(cached[1])

        candidates = self._search_youtube_html(clean_q, limit=max(3, max_videos + 2))
        if not candidates:
            candidates = self._search_yt_dlp(clean_q, limit=max(2, max_videos + 1))
        out: List[Dict[str, str]] = []
        for item in candidates:
            transcript = self._fetch_transcript(item["id"], max_chars=480)
            visual_note = self._analyze_keyframes(item["id"]) if capture_keyframes else ""
            if not transcript and not visual_note and len(candidates) > max_videos and len(out) == 0:
                # Prefer candidates with spoken transcript when available
                continue
            dur_s = int(item.get("duration_s") or 0)
            dur_part = f", {dur_s // 60}p" if dur_s >= 60 else (f", {dur_s}mp" if dur_s > 0 else "")
            meta = f"[{item.get('channel') or 'YouTube'}{dur_part}]"
            parts = [meta]
            if visual_note:
                parts.append(visual_note)
            if transcript:
                parts.append(f"Beszéd-átirat: {transcript}")
            else:
                desc = self._fetch_description(item["id"], max_chars=360)
                if desc:
                    parts.append(f"Videó leírás: {desc}")
                else:
                    parts.append(f"Videó téma: {item['title']}")
            out.append(
                {
                    "title": item["title"],
                    "snippet": " | ".join(parts)[:600],
                    "source": "YouTube-Video+Transcript" if transcript else "YouTube-Video",
                    "url": item["url"],
                }
            )
            if len(out) >= max_videos:
                break

        # If every candidate lacked transcript and was skipped, include the top valid candidate
        if not out and candidates:
            top = candidates[0]
            visual_note = self._analyze_keyframes(top["id"]) if capture_keyframes else ""
            meta = f"[{top['channel'] or 'YouTube'}]"
            snip = f"{meta} {visual_note} | Videó: {top['title']}" if visual_note else f"{meta} Videó: {top['title']}"
            out.append({"title": top["title"], "snippet": snip[:600], "source": "YouTube-Video", "url": top["url"]})

        if out:
            with self._lock:
                self._cache[cache_k] = (now, out)
        return out
