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
        init_st = get_state()
        last_thought = init_st.get("latest_thought", "")
        last_query = init_st.get("epistemic_query", "")
        last_skill_msg = (init_st.get("evolution_diagnostics") or {}).get("last_skill_attempt", "")
        last_rw = int((init_st.get("self_policy") or {}).get("rewrite_count") or 0)
    except Exception:
        last_thought = ""
        last_query = ""
        last_skill_msg = ""
        last_rw = 0
    print(f"REALTIME_DOCTOR: watching every 2s (existing FEJLESZTÉS count={initial_count})")

    while True:
        time.sleep(2.0)
        cur_count = count_requests()
        if cur_count > initial_count:
            lines = open(REQ_FILE, "r", encoding="utf-8", errors="ignore").read().splitlines()
            new_reqs = [json.loads(l) for l in lines[initial_count:] if l.strip()]
            initial_count = cur_count
            ag_qs = [r for r in new_reqs if r.get("target") == "antigravity"]
            if ag_qs:
                print("NEW_ANTIGRAVITY_QUESTION:", json.dumps(ag_qs, ensure_ascii=False))
            other_reqs = [r for r in new_reqs if r.get("target") != "antigravity"]
            if other_reqs:
                print("NEW_FEJLESZTÉS_DETECTED:", json.dumps(other_reqs, ensure_ascii=False))

        try:
            st = get_state()
        except Exception as exc:
            print(f"STATE_WAIT: {exc}")
            continue

        diag = st.get("evolution_diagnostics") or {}
        eq = st.get("epistemic_query", "")
        if eq and eq != last_query:
            last_query = eq
            print(f"[SEARCH t={st.get('tick')}] {eq[:75]} -> {(st.get('epistemic_summary') or '')[:140]}")

        sk_msg = diag.get("last_skill_attempt", "")
        if sk_msg and sk_msg != last_skill_msg:
            last_skill_msg = sk_msg
            print(f"[SKILL t={st.get('tick')} total={(st.get('skills') or {}).get('active_skills', 0)}] {sk_msg}")

        pol = st.get("self_policy") or {}
        rw_cur = int(pol.get("rewrite_count") or 0)
        if rw_cur != last_rw:
            last_rw = rw_cur
            print(f"[POLICY t={st.get('tick')} rw={rw_cur}] {pol.get('last_rewrite_reason', '')} | active={pol.get('rules', [])}")

        thought = st.get("latest_thought", "")
        if thought and thought != last_thought:
            last_thought = thought
            topic = st.get("active_topic") or "AGI"
            wm = (st.get("working_memory") or {}).get("suspended_topics") or []
            ident = (st.get("identity") or {}).get("stage") or "BOLCSODE"
            sk_n = (st.get("skills") or {}).get("active_skills") or 0
            strat = (st.get("working_memory") or {}).get("active_strategy_id") or "-"
            mis = st.get("missions") or {}
            tr = diag.get("inference_trace") or {}
            src_tag = f"{tr.get('source', '?')}:{tr.get('reason', '?')}"
            m_tag = f"{mis.get('active_id', '-')}:{mis.get('active_phase', '-')}(f={mis.get('findings_count', 0)},d={mis.get('differences_count', 0)})"
            print(
                f"[t={st.get('tick')} | {src_tag} | {topic} | id={ident} | strat={strat} | sk={sk_n} | pol={pol.get('active_count', 0)}(rw={rw_cur}) | m={m_tag} | blk={diag.get('blocker', 'none')} | wm={wm} | c={st.get('causal_links', 0)}] P42: {thought[:160]}"
            )
            low_t = thought.lower()
            if any(k in low_t for k in ("kedves programozó", "orvos", "újabb érzékszerv", "szeretném kérni", "építsd be", "szükségem lenne", "hiányolom")):
                print("NEW_NATURAL_REQUEST_DETECTED:", thought)
                break

        # Passive 2s monitor only — do NOT spam /api/say so human chat is never hijacked


if __name__ == "__main__":
    main()
