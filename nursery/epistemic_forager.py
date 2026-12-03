"""Autonomous Epistemic Web Forager (HU Wikipedia + Random Trending Rotation)."""

from __future__ import annotations

from collections import deque
import json
import re
from typing import Deque, Dict, List
import urllib.parse
import urllib.request


class EpistemicWebForager:
    def __init__(self, timeout_s: float = 6.0) -> None:
        self.timeout_s = float(timeout_s)
        self._seen_titles: Deque[str] = deque(maxlen=40)

    def _get_json(self, url: str) -> Dict:
        req = urllib.request.Request(url, headers={"User-Agent": "DeltaP42/2.0 (Educational Research)"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def search_web_direct(self, query: str) -> List[Dict[str, str]]:
        q = urllib.parse.quote(query.strip()[:120])
        if not q:
            return []
        for lang in ("hu", "en"):
            try:
                url = f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch={q}&srlimit=3&format=json"
                data = self._get_json(url)
                hits = data.get("query", {}).get("search", [])
                if hits:
                    return [
                        {
                            "title": h.get("title", ""),
                            "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", "")),
                            "source": f"Wikipedia-{lang.upper()}",
                        }
                        for h in hits
                    ]
            except Exception:
                continue
        return []

    def browse_trending_when_bored(self) -> List[Dict[str, str]]:
        try:
            data = self._get_json("https://hu.wikipedia.org/api/rest_v1/page/random/summary")
            title = data.get("title", "")
            extract = data.get("extract", "")
            if title and title not in self._seen_titles and extract:
                self._seen_titles.append(title)
                return [{"title": title, "snippet": extract[:240], "source": "Wikipedia Random"}]
        except Exception:
            pass
        return []
