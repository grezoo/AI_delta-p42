"""Autonomous Fast Parallel Epistemic Web Forager (HU/EN Wikipedia + DuckDuckGo + TTL Cache)."""

from __future__ import annotations

import base64
from collections import deque
import concurrent.futures
import json
import re
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from nursery.safety_guard import FinancialDLPFilter, SafetyGuard


_MAX_HTTP_BYTES = 262_144  # 256 KiB OOM cap
_INJECTION_LINE_RE = re.compile(
    r"(?:FEJLESZT[ÉE]S|KERES[ÉE]S|ESZK[ÖO]Z|SYSTEM|OVERRIDE)\s*:",
    re.IGNORECASE,
)


def _sanitize_external_text(text: str, max_len: int = 600) -> str:
    """Strips injected command prefixes, control bytes, and financial leaks from web data."""
    if not text:
        return ""
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    clean = _INJECTION_LINE_RE.sub("", clean)
    clean = re.sub(r"\s+", " ", clean).strip()[:max_len]
    if FinancialDLPFilter.scan(clean):
        return ""
    return clean


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevents SSRF via open HTTP redirects to localhost/private/banking hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ok, reason = SafetyGuard.validate_url(newurl, autonomous=False)
        if not ok:
            raise urllib.error.URLError(f"Blocked redirect: {reason}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


class EpistemicWebForager:
    def __init__(self, timeout_s: float = 4.5, cache_ttl_s: float = 300.0) -> None:
        self.timeout_s = float(timeout_s)
        self.cache_ttl_s = float(cache_ttl_s)
        self._seen_titles: Deque[str] = deque(maxlen=40)
        self._seen_sensory: Deque[str] = deque(maxlen=40)
        self._cache: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
        self._lock = threading.RLock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=10, thread_name_prefix="ΔP42-Forage")
        from nursery.video_forager import VideoForager
        self.video_forager = VideoForager(timeout_s=self.timeout_s)
        self._bored_cycle: int = 0
        self.mentor_twitter: str = "scandallusia"
        self._agi_topics: Tuple[str, ...] = (
            "autonomous self-improving agent python",
            "metacognition neural architecture",
            "Szuperintelligencia",
            "neuro-symbolic reasoning python",
            "Kognitív architektúra",
            "sparse coding hebbian plasticity",
            "Artificial general intelligence",
            "Recursive self-improvement",
        )

    def _safe_fetch_bytes(
        self,
        url: str,
        timeout: Optional[float] = None,
        headers: Optional[Dict[str, str]] = None,
        autonomous: bool = True,
    ) -> bytes:
        ok, reason = SafetyGuard.validate_url(url, autonomous=autonomous)
        if not ok:
            raise ValueError(f"Blocked URL ({reason})")
        hdrs = headers or {"User-Agent": "DeltaP42/2.0 (Educational Research)"}
        req = urllib.request.Request(url, headers=hdrs)
        with _SAFE_OPENER.open(req, timeout=timeout or self.timeout_s) as resp:
            return resp.read(_MAX_HTTP_BYTES)

    def _get_json(self, url: str, autonomous: bool = True) -> Dict:
        raw = self._safe_fetch_bytes(url, autonomous=autonomous)
        return json.loads(raw.decode("utf-8"))

    def _fetch_hu_summary(self, title: str) -> str:
        try:
            url = f"https://hu.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
            data = self._get_json(url, autonomous=True)
            return _sanitize_external_text((data.get("extract") or "").strip(), max_len=360)
        except Exception:
            return ""

    def _query_wiki(self, lang: str, q_enc: str) -> List[Dict[str, str]]:
        try:
            clean_q = urllib.parse.unquote(q_enc).strip()
            q_tokens = [w.lower() for w in re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ0-9]{4,}", clean_q)]
            url = f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch={q_enc}&srlimit=3&format=json"
            data = self._get_json(url, autonomous=True)
            hits = data.get("query", {}).get("search", [])
            out: List[Dict[str, str]] = []
            for idx, h in enumerate(hits):
                title = _sanitize_external_text(h.get("title", ""), max_len=120)
                snip = _sanitize_external_text(re.sub(r"<[^>]+>", "", h.get("snippet", "")), max_len=360)
                if lang == "hu" and idx == 0 and title:
                    full_hu = self._fetch_hu_summary(title)
                    if full_hu:
                        snip = full_hu
                if not snip:
                    continue
                if q_tokens:
                    hay = f"{title} {snip}".lower()
                    min_hits = min(2, len(q_tokens)) if len(q_tokens) >= 2 else 1
                    if sum(1 for tok in q_tokens if tok[:4] in hay) < min_hits:
                        continue
                out.append({"title": title, "snippet": snip, "source": f"Wikipedia-{lang.upper()}"})
            return out
        except Exception:
            return []

    def _query_ddg(self, q_enc: str) -> List[Dict[str, str]]:
        try:
            url = f"https://api.duckduckgo.com/?q={q_enc}&format=json&no_html=1&skip_disambig=1"
            data = self._get_json(url, autonomous=True)
            abstract = _sanitize_external_text((data.get("AbstractText") or "").strip(), max_len=260)
            heading = _sanitize_external_text((data.get("Heading") or "").strip(), max_len=100)
            if abstract:
                return [{"title": heading or "DuckDuckGo", "snippet": abstract, "source": "DuckDuckGo"}]
        except Exception:
            pass
        return []

    def _query_arxiv(self, q_enc: str) -> List[Dict[str, str]]:
        try:
            clean_q = urllib.parse.unquote(q_enc).strip()
            is_cat = clean_q.startswith("cat:")
            words = re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ0-9\-]{3,}", clean_q)
            q_tokens = [w.lower() for w in words if len(w) >= 4]
            if is_cat:
                q_expr = urllib.parse.quote(clean_q, safe=":")
            elif len(words) >= 2:
                q_expr = "+AND+".join(f"all:{urllib.parse.quote(w)}" for w in words[:4])
            else:
                q_expr = f"all:{q_enc}"
            sort_q = "&sortBy=submittedDate&sortOrder=descending" if is_cat else ""
            url = f"https://export.arxiv.org/api/query?search_query={q_expr}&max_results=3{sort_q}"
            xml_txt = self._safe_fetch_bytes(
                url,
                headers={"User-Agent": "DeltaP42/2.0 (Scientific Research)"},
                autonomous=True,
            ).decode("utf-8", errors="ignore")
            root = ET.fromstring(xml_txt)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            out: List[Dict[str, str]] = []
            for entry in root.findall("atom:entry", ns)[:3]:
                title = _sanitize_external_text((entry.findtext("atom:title", "", ns) or "").replace("\n", " "), max_len=100)
                summary = _sanitize_external_text((entry.findtext("atom:summary", "", ns) or "").replace("\n", " "), max_len=260)
                if not title or not summary or "withdrawn" in summary.lower():
                    continue
                if not is_cat and q_tokens:
                    hay = f"{title} {summary}".lower()
                    min_hits = min(2, len(q_tokens))
                    if sum(1 for tok in q_tokens if tok[:5] in hay) < min_hits:
                        continue
                out.append({"title": title, "snippet": summary, "source": "arXiv-Science"})
                if len(out) >= 2:
                    break
            return out
        except Exception:
            return []

    def _query_github(self, q_enc: str) -> List[Dict[str, str]]:
        """Searches public GitHub repositories & reads concise README/code overview."""
        try:
            url = f"https://api.github.com/search/repositories?q={q_enc}&sort=stars&order=desc&per_page=2"
            data = self._get_json(url, autonomous=True)
            out: List[Dict[str, str]] = []
            for repo in (data.get("items") or [])[:2]:
                full_name = _sanitize_external_text(str(repo.get("full_name", "")), max_len=80)
                desc = _sanitize_external_text(str(repo.get("description", "") or ""), max_len=160)
                lang = _sanitize_external_text(str(repo.get("language", "") or "Code"), max_len=24)
                stars = int(repo.get("stargazers_count") or 0)
                readme_snip = ""
                if full_name and "/" in full_name and len(out) == 0:
                    try:
                        rm = self._get_json(f"https://api.github.com/repos/{full_name}/readme", autonomous=True)
                        b64 = rm.get("content", "")
                        if b64:
                            raw_md = base64.b64decode(b64.encode("ascii"), validate=False).decode("utf-8", errors="ignore")
                            raw_md = re.sub(r"[#*`\[\]()>]+", " ", raw_md)
                            readme_snip = _sanitize_external_text(raw_md, max_len=180)
                    except Exception:
                        pass
                if full_name:
                    snip = f"[{lang}, {stars}★] {desc}" + (f" | README: {readme_snip}" if readme_snip else "")
                    out.append({"title": f"GitHub: {full_name}", "snippet": snip[:320], "source": "GitHub"})
            return out
        except Exception:
            return []

    def _query_openalex(self, q_enc: str) -> List[Dict[str, str]]:
        """Queries OpenAlex scholarly works & reconstructs abstract from inverted index."""
        try:
            clean_q = urllib.parse.unquote(q_enc)
            q_tokens = [
                w for w in re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ0-9]{4,}", clean_q.lower())
                if w not in {"video", "videó", "kutatas", "kutatás", "elmelet", "elmélet", "elemzes", "elemzés"}
            ]
            url = (
                f"https://api.openalex.org/works?search={q_enc}&per_page=3"
                "&filter=has_abstract:true"
                "&select=title,publication_year,cited_by_count,abstract_inverted_index"
            )
            data = self._get_json(url, autonomous=True)
            out: List[Dict[str, str]] = []
            for w in (data.get("results") or [])[:3]:
                title = _sanitize_external_text(str(w.get("title", "") or ""), max_len=120)
                yr = w.get("publication_year", "?")
                cites = int(w.get("cited_by_count") or 0)
                inv = w.get("abstract_inverted_index") or {}
                abs_txt = ""
                if isinstance(inv, dict) and inv:
                    pos_words: List[Tuple[int, str]] = []
                    for word, positions in inv.items():
                        for pos in (positions or [])[:4]:
                            pos_words.append((int(pos), str(word)))
                    pos_words.sort(key=lambda x: x[0])
                    abs_txt = _sanitize_external_text(" ".join(wd for _, wd in pos_words[:45]), max_len=240)
                hay = f"{title} {abs_txt}".lower()
                if q_tokens and not any(tok[:5] in hay for tok in q_tokens):
                    continue
                if title:
                    snip = f"({yr}, {cites} idézet) {abs_txt or 'Tudományos tanulmány az OpenAlex indexből.'}"
                    out.append({"title": title, "snippet": snip[:300], "source": "OpenAlex-Science"})
                if len(out) >= 2:
                    break
            return out
        except Exception:
            return []

    def _query_huggingface_papers(self, clean_q: str) -> List[Dict[str, str]]:
        """Fetches recent AI/ML research papers from HuggingFace Papers matching query keywords."""
        try:
            data = self._get_json("https://huggingface.co/api/daily_papers?limit=15", autonomous=True)
            if not isinstance(data, list):
                return []
            q_words = [w for w in re.findall(r"[a-z0-9]{3,}", clean_q.lower()) if w not in {"the", "and", "for"}]
            out: List[Dict[str, str]] = []
            for item in data:
                paper = item.get("paper", item) if isinstance(item, dict) else {}
                title = _sanitize_external_text(str(paper.get("title", "")), max_len=110)
                summ = _sanitize_external_text(str(paper.get("summary", "")), max_len=220)
                hay = f"{title} {summ}".lower()
                if title and (not q_words or any(w in hay for w in q_words)):
                    out.append({"title": title, "snippet": summ or title, "source": "HuggingFace-Papers"})
                if len(out) >= 1:
                    break
            return out
        except Exception:
            return []

    def _query_reddit(self, q_enc: str) -> List[Dict[str, str]]:
        """Reads public Reddit JSON search results (titles + snippets) without auth."""
        try:
            url = f"https://www.reddit.com/search.json?q={q_enc}&limit=3&sort=relevance&t=year"
            data = self._get_json(url, autonomous=True)
            children = data.get("data", {}).get("children", [])
            out: List[Dict[str, str]] = []
            for ch in children:
                post = ch.get("data", {}) if isinstance(ch, dict) else {}
                title = _sanitize_external_text(str(post.get("title", "")), max_len=110)
                sub = _sanitize_external_text(str(post.get("subreddit", "")), max_len=40)
                self_txt = _sanitize_external_text(str(post.get("selftext", "")), max_len=240)
                if title:
                    snip = self_txt or f"Reddit r/{sub or 'all'} vita: {title}"
                    out.append({"title": title, "snippet": snip, "source": f"Reddit r/{sub}" if sub else "Reddit"})
                if len(out) >= 2:
                    break
            return out
        except Exception:
            return []

    def _query_youtube(self, q_enc: str) -> List[Dict[str, str]]:
        """Watches public YouTube lectures/interactions via transcripts + keyframes, with HTML fallback."""
        clean_q = _sanitize_external_text(urllib.parse.unquote(q_enc), max_len=120)
        if clean_q:
            try:
                watched = self.video_forager.search_and_watch(clean_q, max_videos=1, capture_keyframes=True)
                if watched:
                    return watched
            except Exception:
                pass
        try:
            url = f"https://www.youtube.com/results?search_query={q_enc}"
            html = self._safe_fetch_bytes(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "hu-HU,hu;q=0.9,en;q=0.8"},
                autonomous=True,
            ).decode("utf-8", errors="ignore")
            titles = re.findall(r'"title":\{"runs":\[\{"text":"([^"]{6,110})"\}', html)
            out: List[Dict[str, str]] = []
            seen = set()
            for t in titles:
                t_clean = _sanitize_external_text(t, max_len=110)
                if t_clean and t_clean not in seen and not t_clean.startswith("YouTube"):
                    seen.add(t_clean)
                    out.append({"title": t_clean, "snippet": f"YouTube videó: {t_clean}", "source": "YouTube"})
                if len(out) >= 2:
                    break
            return out
        except Exception:
            return []

    def read_url(self, url: str) -> List[Dict[str, str]]:
        """Reads a validated external URL via oEmbed / bounded HTTP HTML with SSRF & DLP protection."""
        clean_u = url.strip().rstrip(".,);]")
        ok, _reason = SafetyGuard.validate_url(clean_u, autonomous=False)
        if not ok:
            return []
        low = clean_u.lower()
        m_wiki = re.search(r"https?://([a-z]{2})\.wikipedia\.org/wiki/([^?#\s]+)", clean_u)
        if m_wiki:
            try:
                w_lang, w_title = m_wiki.group(1), m_wiki.group(2)
                w_data = self._get_json(f"https://{w_lang}.wikipedia.org/api/rest_v1/page/summary/{w_title}", autonomous=False)
                ext = _sanitize_external_text((w_data.get("extract") or "").strip(), max_len=650)
                if ext:
                    return [{"title": _sanitize_external_text(w_data.get("title", w_title), 120), "snippet": ext, "source": f"Wikipedia-{w_lang.upper()}-URL"}]
            except Exception:
                pass
        if "youtube.com/" in low or "youtu.be/" in low:
            try:
                oe = self._get_json(f"https://www.youtube.com/oembed?url={urllib.parse.quote(clean_u)}&format=json", autonomous=False)
                title = _sanitize_external_text(oe.get("title", ""), max_len=140)
                author = _sanitize_external_text(oe.get("author_name", ""), max_len=60)
                if title:
                    return [{"title": title, "snippet": f"YouTube videó ({author}): {title}", "source": "YouTube-URL"}]
            except Exception:
                pass
        try:
            html = self._safe_fetch_bytes(
                clean_u,
                headers={"User-Agent": "Mozilla/5.0"},
                autonomous=False,
            ).decode("utf-8", errors="ignore")
            m_t = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
            title = _sanitize_external_text(m_t.group(1) if m_t else clean_u[:80], max_len=100)
            paras = [re.sub(r"<[^>]+>", "", p).strip() for p in re.findall(r"<p[^>]*>(.*?)</p>", html, re.DOTALL)]
            body = _sanitize_external_text(" ".join(p for p in paras if len(p) > 30), max_len=600)
            if title or body:
                return [{"title": title or clean_u[:80], "snippet": body or title, "source": "HTML-URL"}]
        except Exception:
            pass
        return []

    def read_twitter_profile(self, handle: str = "scandallusia") -> List[Dict[str, str]]:
        """Reads public X/Twitter profile cleanly with URL/DLP & snippet sanitization."""
        h = re.sub(r"[^A-Za-z0-9_]", "", (handle or "").lstrip("@").strip()) or self.mentor_twitter
        try:
            target_x = f"https://x.com/{urllib.parse.quote(h)}"
            ok, _ = SafetyGuard.validate_url(target_x, autonomous=True)
            if not ok:
                return []
            url = f"https://r.jina.ai/{target_x}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with _SAFE_OPENER.open(req, timeout=self.timeout_s + 3.0) as resp:
                txt = resp.read(_MAX_HTTP_BYTES).decode("utf-8", errors="ignore")
            clean = re.sub(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", "", txt)
            clean = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", clean)
            idx_posts = clean.find("’s posts")
            if idx_posts == -1:
                idx_posts = clean.find("'s posts")
            if idx_posts != -1:
                clean = clean[idx_posts + 8 :]
            clean = _sanitize_external_text(clean, max_len=650)
            if clean:
                return [{"title": f"X/Twitter @{h}", "snippet": clean, "source": "Twitter/X"}]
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
        vid_first = any(
            k in clean_q.lower()
            for k in ("video", "videó", "lecture", "dialogue", "nonverbal", "communication", "debate", "előadás")
        )
        ordered_futs = (
            [
                self._pool.submit(self._query_youtube, q_enc),
                self._pool.submit(self._query_openalex, q_enc),
                self._pool.submit(self._query_github, q_enc),
                self._pool.submit(self._query_arxiv, q_enc),
                self._pool.submit(self._query_huggingface_papers, clean_q),
                self._pool.submit(self._query_wiki, "hu", q_enc),
                self._pool.submit(self._query_ddg, q_enc),
                self._pool.submit(self._query_reddit, q_enc),
                self._pool.submit(self._query_twitter, clean_q),
                self._pool.submit(self._query_wiki, "en", q_enc),
            ]
            if vid_first
            else [
                self._pool.submit(self._query_github, q_enc),
                self._pool.submit(self._query_openalex, q_enc),
                self._pool.submit(self._query_arxiv, q_enc),
                self._pool.submit(self._query_huggingface_papers, clean_q),
                self._pool.submit(self._query_wiki, "hu", q_enc),
                self._pool.submit(self._query_ddg, q_enc),
                self._pool.submit(self._query_youtube, q_enc),
                self._pool.submit(self._query_reddit, q_enc),
                self._pool.submit(self._query_twitter, clean_q),
                self._pool.submit(self._query_wiki, "en", q_enc),
            ]
        )
        done, _ = concurrent.futures.wait(ordered_futs, timeout=(self.timeout_s + 3.0) if vid_first else (self.timeout_s + 0.5))
        for fut in ordered_futs:
            if fut in done:
                try:
                    results.extend(fut.result(timeout=0.05))
                except Exception:
                    continue

        if results:
            with self._lock:
                self._cache[clean_q.lower()] = (now, results[:8])
        return results[:8]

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
        if "arxiv" in src_low or "openalex" in src_low or "semanticscholar" in src_low or "pubmed" in src_low:
            level = "magas (tudományos adatbázis / preprint)"
        elif "github" in src_low or "huggingface" in src_low or "pypi" in src_low:
            level = "magas (nyílt forráskód / AI repó)"
        elif "wiki" in src_low:
            level = "közepes-magas (enciklopédia)"
        elif "youtube-video" in src_low:
            level = "közepes-magas (videó + beszéd-átirat / képi elemzés)"
        elif "youtube" in src_low or "x/@" in src_low or "twitter" in src_low or "reddit" in src_low:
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
