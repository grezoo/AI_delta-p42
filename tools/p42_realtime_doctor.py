"""Real-time 2-second Programmer/Doctor Watcher for ΔP-42 self-evolution."""

from __future__ import annotations

import json
from pathlib import Path
import time
import urllib.request

STATE_URL = "http://127.0.0.1:8742/api/state"
SAY_URL = "http://127.0.0.1:8742/api/say"
REQ_FILE = Path(__file__).resolve().parent.parent / ".ai_bridge" / "p42_dev_requests.jsonl"


def get_state() -> dict:
    with urllib.request.urlopen(STATE_URL, timeout=3) as r:
        return json.loads(r.read().decode("utf-8"))


def say(text: str) -> None:
    req = urllib.request.Request(
        SAY_URL,
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3):
        pass


def count_requests() -> int:
    if not REQ_FILE.exists():
        return 0
    return sum(1 for _ in open(REQ_FILE, "r", encoding="utf-8", errors="ignore"))


def main() -> None:
    initial_count = count_requests()
    try:
        last_thought = get_state().get("latest_thought", "")
    except Exception:
        last_thought = ""
    last_nudge = 0.0
    print(f"REALTIME_DOCTOR: watching every 2s (existing FEJLESZTÉS count={initial_count})")

    while True:
        time.sleep(2.0)
        cur_count = count_requests()
        if cur_count > initial_count:
            lines = open(REQ_FILE, "r", encoding="utf-8", errors="ignore").read().splitlines()
            new_reqs = [json.loads(l) for l in lines[initial_count:] if l.strip()]
            print("NEW_FEJLESZTÉS_DETECTED:", json.dumps(new_reqs, ensure_ascii=False))
            break

        try:
            st = get_state()
        except Exception as exc:
            print(f"STATE_WAIT: {exc}")
            continue

        thought = st.get("latest_thought", "")
        if thought and thought != last_thought:
            last_thought = thought
            topic = st.get("active_topic") or "AGI"
            wm = (st.get("working_memory") or {}).get("suspended_topics") or []
            ident = (st.get("identity") or {}).get("stage") or "BOLCSODE"
            sk_n = (st.get("skills") or {}).get("active_skills") or 0
            strat = (st.get("working_memory") or {}).get("active_strategy_id") or "-"
            diag = st.get("evolution_diagnostics") or {}
            pol = st.get("self_policy") or {}
            mis = st.get("missions") or {}
            m_tag = f"{mis.get('active_id', '-')}:{mis.get('active_phase', '-')}(f={mis.get('findings_count', 0)},d={mis.get('differences_count', 0)})"
            print(
                f"[t={st.get('tick')} | {topic} | id={ident} | strat={strat} | sk={sk_n} | pol={pol.get('active_count', 0)}(rw={pol.get('rewrite_count', 0)}) | m={m_tag} | blk={diag.get('blocker', 'none')} | wm={wm} | c={st.get('causal_links', 0)}] P42: {thought[:160]}"
            )
            low_t = thought.lower()
            if any(k in low_t for k in ("programozó", "orvos", "újabb érzékszerv", "szeretném kérni", "építsd be", "szükségem lenne", "hiányolom")):
                print("NEW_NATURAL_REQUEST_DETECTED:", thought)
                break

        # Passive 2s monitor only — do NOT spam /api/say so human chat is never hijacked


if __name__ == "__main__":
    main()
