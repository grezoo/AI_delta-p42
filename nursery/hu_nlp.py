"""Hungarian Text & Intent Analyzer for ΔP-42 (intent, stemming, entity extraction)."""

from __future__ import annotations

import re
from typing import Dict, List

_SUFFIX_RE = re.compile(
    r"(okat|eket|öket|akat|ságok|ségek|ról|ről|ból|ből|nak|nek|val|vel|ban|ben|hoz|hez|höz|től|tól|kor|ért|ság|ség|ok|ek|ök|ak)$"
)
_STOP = frozenset({
    "hogy", "egy", "nem", "van", "volt", "vagy", "mert", "mint", "csak", "már", "még", "ezt",
    "azt", "ami", "aki", "szia", "kérlek", "minden", "ezen", "igen", "most", "kérdés", "feladvány",
    "egyik", "mindegyik", "valamelyik", "mesélj", "ismeretlen",
})


def analyze_hungarian_text(text: str) -> Dict[str, object]:
    if not text:
        return {"intent": "üres", "stems": [], "entities": []}

    low = text.lower()
    if "?" in text or any(w in low for w in ("mi ", "miért", "hogyan", "mikor", "hol ", "ki ", "szerinted")):
        intent = "kérdés"
    elif any(w in low for w in ("olvass", "keress", "nézz", "építsd", "add ", "csináld", "fejleszd", "mondd")):
        intent = "kérés/utasítás"
    elif any(w in low for w in ("jó", "szuper", "rossz", "hiba", "köszön")):
        intent = "visszajelzés"
    else:
        intent = "közlés"

    tokens = re.findall(r"[a-záéíóöőúüű]{4,}", low)
    stems: List[str] = []
    for tok in tokens:
        if tok in _STOP:
            continue
        stem = _SUFFIX_RE.sub("", tok)
        if len(stem) < 3:
            stem = tok
        if stem not in stems:
            stems.append(stem)

    raw_entities = re.findall(r"(?:@[a-zA-Z0-9_]+|\b[A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]{2,})", text)
    entities = [e for e in raw_entities if e.lstrip("@").lower() not in _STOP]
    return {"intent": intent, "stems": stems[:6], "entities": entities[:4]}
