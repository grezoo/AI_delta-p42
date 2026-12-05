"""Autonomous Fast Parallel Epistemic Web Forager (HU/EN Wikipedia + DuckDuckGo + TTL Cache)."""

from __future__ import annotations

from collections import deque
import concurrent.futures
import json
import re
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


class EpistemicWebForager:
    def __init__(self, timeout_s: float = 4.5, cache_ttl_s: float = 300.0) -> None:
        self.timeout_s = float(timeout_s)
        self.cache_ttl_s = float(cache_ttl_s)
        self._seen_titles: Deque[str] = deque(maxlen=40)
        self._seen_sensory: Deque[str] = deque(maxlen=40)
        self._cache: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
        self._lock = threading.RLock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="ΔP42-Forage")
        self._bored_cycle: int = 0
        self.mentor_twitter: str = "scandallusia"
        self._agi_topics: Tuple[str, ...] = (
            "Mesterséges általános intelligencia",
            "Szuperintelligencia",
            "Önfejlesztő mesterséges intelligencia",
            "Kognitív architektúra",
            "Metakogníció",
            "Megerősítéses tanulás",
            "Artificial general intelligence",
            "Recursive self-improvement",
        )

    def _get_json(self, url: str) -> Dict:
        req = urllib.request.Request(url, headers={"User-Agent": "DeltaP42/2.0 (Educational Research)"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _fetch_hu_summary(self, title: str) -> str:
        try:
            url = f"https://hu.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
            data = self._get_json(url)
            return (data.get("extract") or "").strip()[:360]
        except Exception:
            return ""

    def _query_wiki(self, lang: str, q_enc: str) -> List[Dict[str, str]]:
        try:
            url = f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch={q_enc}&srlimit=3&format=json"
            data = self._get_json(url)
            hits = data.get("query", {}).get("search", [])
            out: List[Dict[str, str]] = []
            for idx, h in enumerate(hits):
                title = h.get("title", "")
                snip = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
                if lang == "hu" and idx == 0 and title:
                    full_hu = self._fetch_hu_summary(title)
                    if full_hu:
                        snip = full_hu
                if snip:
                    out.append({"title": title, "snippet": snip, "source": f"Wikipedia-{lang.upper()}"})
            return out
        except Exception:
            return []

    def _query_ddg(self, q_enc: str) -> List[Dict[str, str]]:
        try:
            url = f"https://api.duckduckgo.com/?q={q_enc}&format=json&no_html=1&skip_disambig=1"
            data = self._get_json(url)
            abstract = (data.get("AbstractText") or "").strip()
            heading = (data.get("Heading") or "").strip()
            if abstract:
                return [{"title": heading or "DuckDuckGo", "snippet": abstract[:260], "source": "DuckDuckGo"}]
        except Exception:
            pass
        return []

    def _query_arxiv(self, q_enc: str) -> List[Dict[str, str]]:
        try:
            url = f"http://export.arxiv.org/api/query?search_query=all:{q_enc}&max_results=2"
            req = urllib.request.Request(url, headers={"User-Agent": "DeltaP42/2.0 (Scientific Research)"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                xml_txt = resp.read().decode("utf-8", errors="ignore")
            root = ET.fromstring(xml_txt)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            out: List[Dict[str, str]] = []
            for entry in root.findall("atom:entry", ns)[:2]:
                title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
                summary = (entry.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")
                if title and summary:
                    out.append({"title": title[:100], "snippet": summary[:260], "source": "arXiv-Science"})
            return out
        except Exception:
            return []

    def _query_youtube(self, q_enc: str) -> List[Dict[str, str]]:
        """Reads public YouTube search results (titles + channels) without API keys."""
        try:
            url = f"https://www.youtube.com/results?search_query={q_enc}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "hu-HU,hu;q=0.9,en;q=0.8"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            titles = re.findall(r'"title":\{"runs":\[\{"text":"([^"]{6,110})"\}', html)
            out: List[Dict[str, str]] = []
            seen = set()
            for t in titles:
                if t not in seen and not t.startswith("YouTube"):
                    seen.add(t)
                    out.append({"title": t, "snippet": f"YouTube videó: {t}", "source": "YouTube"})
                if len(out) >= 2:
                    break
            return out
        except Exception:
            return []

    def read_url(self, url: str) -> List[Dict[str, str]]:
        """Reads any pasted URL (YouTube, X/Twitter, news, blog, arXiv) via oEmbed / r.jina.ai / HTML."""
        clean_u = url.strip().rstrip(".,);]")
        if not clean_u.startswith(("http://", "https://")):
            return []
        low = clean_u.lower()
        m_wiki = re.search(r"https?://([a-z]{2})\.wikipedia\.org/wiki/([^?#\s]+)", clean_u)
        if m_wiki:
            try:
                w_lang, w_title = m_wiki.group(1), m_wiki.group(2)
                w_data = self._get_json(f"https://{w_lang}.wikipedia.org/api/rest_v1/page/summary/{w_title}")
                ext = (w_data.get("extract") or "").strip()
                if ext:
                    return [{"title": w_data.get("title", w_title), "snippet": ext[:650], "source": f"Wikipedia-{w_lang.upper()}-URL"}]
            except Exception:
                pass
        if "youtube.com/" in low or "youtu.be/" in low:
            try:
                oe = self._get_json(f"https://www.youtube.com/oembed?url={urllib.parse.quote(clean_u)}&format=json")
                title = oe.get("title", "")
                author = oe.get("author_name", "")
                if title:
                    return [{"title": title, "snippet": f"YouTube videó ({author}): {title}", "source": "YouTube-URL"}]
            except Exception:
                pass
        try:
            jina_url = f"https://r.jina.ai/{clean_u}"
            req = urllib.request.Request(jina_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=self.timeout_s + 3.0) as resp:
                txt = resp.read().decode("utf-8", errors="ignore")
            clean = re.sub(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", "", txt)
            clean = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", clean)
            clean = re.sub(r"\s+", " ", clean).strip()
            if clean:
                return [{"title": clean_u[:80], "snippet": clean[:650], "source": "Web-URL"}]
        except Exception:
            pass
        try:
            req = urllib.request.Request(clean_u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            m_t = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
            title = re.sub(r"\s+", " ", m_t.group(1)).strip() if m_t else clean_u[:80]
            paras = [re.sub(r"<[^>]+>", "", p).strip() for p in re.findall(r"<p[^>]*>(.*?)</p>", html, re.DOTALL)]
            body = " ".join(p for p in paras if len(p) > 30)[:600]
            if title or body:
                return [{"title": title[:100], "snippet": body or title, "source": "HTML-URL"}]
        except Exception:
            pass
        return []

    def read_twitter_profile(self, handle: str = "scandallusia") -> List[Dict[str, str]]:
        """Reads public X/Twitter profile & actual posts via r.jina.ai without paid X API."""
        h = handle.lstrip("@").strip() or self.mentor_twitter
        try:
            url = f"https://r.jina.ai/https://x.com/{urllib.parse.quote(h)}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=self.timeout_s + 3.0) as resp:
                txt = resp.read().decode("utf-8", errors="ignore")
            # Strip nested [![img](url)](url) markdown links
            clean = re.sub(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", "", txt)
            clean = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", clean)
            idx_posts = clean.find("’s posts")
            if idx_posts == -1:
                idx_posts = clean.find("'s posts")
            if idx_posts != -1:
                clean = clean[idx_posts + 8 :]
            clean = re.sub(r"\s+", " ", clean).strip()
            if clean:
                return [{"title": f"X/Twitter @{h}", "snippet": clean[:650], "source": "Twitter/X"}]
        except Exception:
            pass
        return []

    def _query_twitter(self, clean_q: str) -> List[Dict[str, str]]:
        """Reads public Twitter/X posts or mentor @scandallusia profile."""
        low = clean_q.lower()
        m_handle = re.search(r"@([a-zA-Z0-9_]{2,30})", clean_q)
        if m_handle:
            return self.read_twitter_profile(m_handle.group(1))
        if any(k in low for k in ("scandallusia", "twitter", "tweet", "x.com")):
            return self.read_twitter_profile(self.mentor_twitter)
        return []

    def search_web_direct(self, query: str) -> List[Dict[str, str]]:
        clean_q = query.strip()[:120]
        if not clean_q:
            return []
        now = time.perf_counter()
        with self._lock:
            cached = self._cache.get(clean_q.lower())
            if cached and (now - cached[0]) < self.cache_ttl_s:
                return list(cached[1])

        q_enc = urllib.parse.quote(clean_q)
        results: List[Dict[str, str]] = []
        futs = [
            self._pool.submit(self._query_wiki, "hu", q_enc),
            self._pool.submit(self._query_ddg, q_enc),
            self._pool.submit(self._query_youtube, q_enc),
            self._pool.submit(self._query_twitter, clean_q),
            self._pool.submit(self._query_arxiv, q_enc),
            self._pool.submit(self._query_wiki, "en", q_enc),
        ]
        done, _ = concurrent.futures.wait(futs, timeout=self.timeout_s + 0.5)
        for fut in futs:
            if fut in done:
                try:
                    results.extend(fut.result(timeout=0.05))
                except Exception:
                    continue

        if results:
            with self._lock:
                self._cache[clean_q.lower()] = (now, results[:6])
        return results[:6]

    def browse_trending_when_bored(self, sensory_hints: Optional[List[str]] = None) -> List[Dict[str, str]]:
        """Priority 1: novel sensory stimuli; Priority 2: AGI & Superintelligence."""
        if sensory_hints:
            for hint in sensory_hints:
                clean_h = (hint or "").strip()
                with self._lock:
                    already_seen = clean_h.lower() in self._seen_sensory
                if len(clean_h) >= 3 and not already_seen:
                    hits = self.search_web_direct(clean_h)
                    for item in hits:
                        with self._lock:
                            if item.get("title") not in self._seen_titles:
                                self._seen_sensory.append(clean_h.lower())
                                self._seen_titles.append(item["title"])
                                return [item]

        with self._lock:
            self._bored_cycle += 1
            cycle = self._bored_cycle
        if cycle % 3 == 0:
            ax = self._query_arxiv("cat:cs.AI")
            for item in ax:
                with self._lock:
                    if item["title"] not in self._seen_titles:
                        self._seen_titles.append(item["title"])
                        return [item]

        topic = self._agi_topics[(cycle - 1) % len(self._agi_topics)]
        for item in self.search_web_direct(topic):
            with self._lock:
                if item.get("title") not in self._seen_titles:
                    self._seen_titles.append(item["title"])
                    return [item]
        return []

    @staticmethod
    def assess_source_credibility(source: str, url: str = "") -> str:
        """P42 self-evolution module: report exact source and reliability level."""
        src_low = (source or "").lower()
        if "arxiv" in src_low:
            level = "magas (tudományos preprint)"
        elif "wiki" in src_low:
            level = "közepes-magas (enciklopédia)"
        elif "youtube" in src_low or "x/@" in src_low or "twitter" in src_low:
            level = "alacsony-közepes (közösségi média)"
        else:
            dom = urllib.parse.urlparse(url).netloc if url else ""
            level = f"közepes ({dom or 'web'}, ellenőrizendő)"
        return f"Forrás: {source or 'Web'} | Megbízhatóság: {level}"

    def query_historical_events(self, month: int | None = None, day: int | None = None, topic: str = "") -> List[Dict[str, str]]:
        """P42 self-evolution module: accurate Historical Events lookup (Zero SQL)."""
        if topic.strip():
            hits = self.search_web_direct(f"{topic.strip()} történelem évszám esemény")
            if hits:
                return hits[:4]
        now_lt = time.localtime()
        m = month or now_lt.tm_mon
        d = day or now_lt.tm_mday
        try:
            url = f"https://api.wikimedia.org/feed/v1/wikipedia/hu/onthisday/events/{m:02d}/{d:02d}"
            data = self._get_json(url)
            events = sorted(
                [ev for ev in data.get("events", []) if ev.get("text")],
                key=lambda ev: int(ev.get("year") or 0),
                reverse=True,
            )[:4]
            return [
                {
                    "title": f"{m:02d}.{d:02d}. ({ev.get('year', '?')}): {(ev.get('text', '') or '')[:60]}",
                    "snippet": f"[{ev.get('year', '?')}] {(ev.get('text', '') or '')[:240]}",
                    "source": "Wiki-OnThisDay-HU",
                }
                for ev in events
            ]
        except Exception:
            return self.search_web_direct("világtörténelem fontos események")

    def collect_practical_examples(self, topic: str = "", source_text: str = "") -> List[str]:
        """P42 self-evolution module: extract actionable practical examples from read text."""
        cues = (
            "például", "gyakorlat", "módszer", "folyamat", "iteratív", "scrum",
            "kanban", "teszt", "alkalmaz", "lépés", "tervez", "example", "practice",
        )
        examples: List[str] = []
        if source_text:
            for sent in re.split(r"(?<=[.!?])\s+", source_text.strip()):
                s_clean = sent.strip()
                if len(s_clean) >= 24 and any(c in s_clean.lower() for c in cues):
                    examples.append(s_clean[:180])
                    if len(examples) >= 2:
                        break
        if not examples and topic and not topic.startswith(("http://", "https://")):
            for item in self.search_web_direct(f"{topic} gyakorlati példa")[:2]:
                snip = (item.get("snippet") or "").strip()
                if snip:
                    examples.append(f"{item.get('title', topic)}: {snip[:150]}")
        return examples
