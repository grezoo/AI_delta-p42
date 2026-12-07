"""Live HTTP Dashboard for ΔP-42 (http://127.0.0.1:8742)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from nursery.audit_checklist import AuditChecklistV1
from nursery.mcw1_protocol import MCW1Runner

_HTML = """<!doctype html>
<html lang="hu"><head><meta charset="utf-8"><title>ΔP-42 V2 Live</title>
<style>body{background:#0b111a;color:#e2e8f0;font-family:system-ui;margin:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.card{background:#111a27;padding:12px;border-radius:8px;border:1px solid #1e293b;min-width:0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;margin:8px 0;font-size:13px;line-height:1.45}
input,button{padding:8px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#fff;cursor:pointer}</style></head>
<body><h2>ΔP-42 V2 Szuverén Kognitív Mag <a href="/copilot-docs" target="_blank" style="font-size:13px;color:#38bdf8;margin-left:12px">Copilot Bridge API Docs</a></h2>
<div class="grid"><div class="card"><img src="/api/cam.jpg" id="cam" style="width:100%;max-height:320px;object-fit:contain;border-radius:6px;margin-bottom:8px;background:#000"><pre id="tele">Betöltés...</pre></div>
<div class="card"><div><input id="msg" placeholder="Üzenet P42-nek... (Enter)" onkeydown="if(event.key==='Enter')send()" style="width:72%"><button onclick="send()">Küldés</button></div>
<div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap"><button onclick="taste(1,0,0,0,0)">Édes</button><button onclick="taste(0,1,0,0,0)">Sós</button><button onclick="taste(0,0,1,0,0)">Savanyú</button><button onclick="taste(0,0,0,1,0)">Keserű</button><button onclick="taste(0,0,0,0,1)">Umami</button></div>
<div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap"><button onclick="topic('kvantumszámítógép')">Kvantum-téma</button><button onclick="topic('neuroplaszticitás')">Neurobiológia</button><button onclick="topic('történelem')">Történelem</button><button onclick="topic('mesterséges általános intelligencia')">AGI-téma</button></div>
<h4>P42 Gondolata:</h4><pre id="thought"></pre>
<h4>Wikipédia / Felfedezés:</h4><pre id="epi"></pre>
<h4>P42 FEJLESZTÉS Kérései:</h4><pre id="reqs"></pre>
<h4>Tanárok Válaszai (Antigravity / Gemini / Groq):</h4><pre id="teachers"></pre>
<h4>AGI Kísérleti Labor (Iteratív Kutatás):</h4><pre id="explab"></pre></div></div>
<script>
async function poll(){try{const r=await fetch('/api/state');const d=await r.json();
document.getElementById('tele').innerText=JSON.stringify({tick:d.tick,theta:d.theta_deg,delta_p:d.delta_p,goal:d.active_goal,topic:d.active_topic,identity:d.identity?d.identity.stage+' ('+d.identity.maturity_score+')':'-',strategy:d.working_memory?d.working_memory.active_strategy_id:'-',skills:d.skills?d.skills.active_names:[],reflection:(d.reflection&&d.reflection.identified_problem)?{identified_problem:d.reflection.identified_problem,hypothesis:d.reflection.hypothesis,experiment:d.reflection.experiment,confidence:d.reflection.confidence}:(d.reflection?d.reflection.last_mutation:'none'),safety_ok:!d.safety_blocked,memory:d.hybrid_memory||{},wm:d.working_memory,delta_th:d.thalamus_delta,causal:d.causal_links,critique:d.last_critique,audio:d.acoustic_event,beta:d.beta_synesthesia,T:d.language_temperature,cortex:d.cortex_status,bus:d.bus_packets,vis:d.visual_percept},null,2);
document.getElementById('thought').innerText=d.latest_thought||'';
document.getElementById('epi').innerText=(d.epistemic_query?d.epistemic_query+' — ':'')+(d.epistemic_summary||'');
document.getElementById('reqs').innerText=(d.dev_requests||[]).join('\\n')||'nincs';
document.getElementById('teachers').innerText=(d.teacher_replies||[]).join('\\n\\n')||'nincs';
const el=d.experiment_lab||{};const cp=el.cognitive_profile||{};const cpTxt=Object.keys(cp).length?Object.entries(cp).map(([k,v])=>k+':'+(v?'OK':'FAIL')).join(' | '):'-';
document.getElementById('explab').innerText=el.iterations?('Fázis: '+(el.stage||'STANDARD_COGNITIVE')+' | Kognitív profil: '+cpTxt+'\\nHiányzó képesség: '+(el.current_self_gap||'-')+'\\nMegközelítés: '+(el.current_approach||'-')+' | Legjobb: v'+(el.best_version||0)+' ('+Math.round((el.best_score||0)*100)+'%) | Utolsó: '+Math.round((el.last_score||0)*100)+'%\\nElbukott tesztek: '+((el.last_failed_cases||[]).join(', ')||'nincs')+'\\nStruktúraváltozási javaslatok: '+((el.arch_proposals||[]).map(p=>p.proposal).join(' | ')||'nincs')):'még nincs futott kísérleti iteráció';
document.getElementById('cam').src='/api/cam.jpg?t='+Date.now();}catch(e){}finally{setTimeout(poll,450);}}
async function send(){const t=document.getElementById('msg').value;if(!t)return;
await fetch('/api/say',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:t})});
document.getElementById('msg').value='';}
async function taste(sweet,salty,sour,bitter,umami){
await fetch('/api/taste',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sweet,salty,sour,bitter,umami})});}
async function topic(name){
await fetch('/api/topic',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topic:name})});}
poll();
</script></body></html>"""

_COPILOT_DOCS_HTML = """<!doctype html>
<html lang="hu"><head><meta charset="utf-8"><title>ΔP-42 Copilot Bridge API</title>
<style>body{background:#0b111a;color:#e2e8f0;font-family:system-ui;max-width:900px;margin:24px auto;padding:0 16px;line-height:1.55}
code,pre{background:#111a27;border:1px solid #1e293b;border-radius:6px;padding:10px;display:block;overflow-x:auto;color:#7dd3fc}
h2,h3{color:#38bdf8} .ep{border-left:3px solid #38bdf8;padding-left:12px;margin:18px 0}</style></head>
<body>
<h1>ΔP-42 Copilot Bridge REST API</h1>
<p>Szabványos REST interfész külső LLM-ek (Copilot, Agentek) számára többkörös dialógushoz, vakteszteléshez és belső állapot-ellenőrzéshez.</p>
<div class="ep"><h3>GET /api/copilot/ping</h3><p>Szerver és élő ciklus ellenőrzése.</p><pre>{"ok": true, "service": "dp42-copilot-bridge", "tick": 123, "stage": "STANDARD_COGNITIVE"}</pre></div>
<div class="ep"><h3>GET /api/copilot/state</h3><p>Identitás, célok, memória, aktuális fókusz és kognitív profil lekérdezése.</p><pre>{"identity": {...}, "goals": {...}, "memory": {...}, "current_focus": {...}, "experiment_lab": {...}, "state_version": 123}</pre></div>
<div class="ep"><h3>POST /api/copilot/message</h3><p>Többkörös párbeszéd közvetlen belső gondolattal.</p><pre>Kérés: {"session": "copilot", "message": "Szia ΔP-42!"}\nVálasz: {"reply": "...", "thought": "...", "confidence": 0.86, "state_version": 123}</pre></div>
<div class="ep"><h3>POST /api/copilot/challenge</h3><p>Vakteszt / logikai vagy AGI-kihívás futtatása.</p><pre>Kérés: {"session": "copilot", "challenge": "Van három kapcsoló..."}\nVálasz: {"answer": "...", "reasoning": "...", "confidence": 0.86}</pre></div>
<div class="ep"><h3>GET /api/copilot/selftest</h3><p>Egyedi challenge ID generálása és memóriába mentése többkörös konzisztencia-teszthez.</p><pre>{"ok": true, "challenge_id": "a1b2c3d4", "challenge": "...", "state_version": 123}</pre></div>
<div class="ep"><h3>GET /api/copilot/transcript</h3><p>Minden Copilot session üzenet, válasz és belső állapotváltozás naplója.</p><pre>{"ok": true, "count": 3, "entries": [...]}</pre></div>
<div class="ep"><h3>GET /api/copilot/audit</h3><p>ΔP-42 Audit Checklist V1.0 — 10 szigorú mérésalapú ellenőrzés (narratíva nélkül).</p><pre>{"passed": 8, "total": 10, "overall": "PARTIAL", "checks": {...}}</pre></div>
<div class="ep"><h3>GET /api/copilot/mcw1</h3><p>ΔP-42 Minimal Cognitive World (MCW-1) — két doboz, 50. körös világcsere, 5 PASS feltétel.</p><pre>{"overall": "PASS", "pass_flags": {...}, "performance_after_switch": 0.96}</pre></div>
</body></html>"""


class BrainDashboardServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8742,
        on_say: Optional[Callable[[str], None]] = None,
        on_taste: Optional[Callable[[list], None]] = None,
        on_topic: Optional[Callable[[str], None]] = None,
        on_mission: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_copilot_message: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        on_copilot_challenge: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        on_run_exam: Optional[Callable[[], Dict[str, Any]]] = None,
        on_mcw1_backlog: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_run_curriculum: Optional[Callable[[], Dict[str, Any]]] = None,
        transcript_path: Optional[Path] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.on_say = on_say
        self.on_taste = on_taste
        self.on_topic = on_topic
        self.on_mission = on_mission
        self.on_copilot_message = on_copilot_message
        self.on_copilot_challenge = on_copilot_challenge
        self.on_run_exam = on_run_exam
        self.on_mcw1_backlog = on_mcw1_backlog
        self.on_run_curriculum = on_run_curriculum
        self._lock = threading.RLock()
        self._state: Dict[str, Any] = {}
        self._cam_jpg: bytes = b""
        self._transcript_path = Path(transcript_path) if transcript_path else Path("data/memory/copilot_transcript.jsonl")
        self._copilot_transcript: List[Dict[str, Any]] = []
        self._load_transcript()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _load_transcript(self) -> None:
        if not self._transcript_path.exists():
            return
        try:
            lines = self._transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]
            for ln in lines:
                if ln.strip():
                    self._copilot_transcript.append(json.loads(ln))
        except Exception:
            pass

    def _record_transcript(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._copilot_transcript.append(entry)
            self._copilot_transcript = self._copilot_transcript[-100:]
        try:
            self._transcript_path.parent.mkdir(parents=True, exist_ok=True)
            with self._transcript_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def update_state(self, state: Dict[str, Any], cam_jpeg: Optional[bytes] = None) -> None:
        with self._lock:
            self._state = dict(state)
            if cam_jpeg is not None:
                self._cam_jpg = cam_jpeg

    def start(self) -> int:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.end_headers()

            def do_GET(self) -> None:
                if self.path == "/api/state":
                    with parent._lock:
                        st = dict(parent._state)
                    self._send_json(200, st)
                elif self.path == "/api/copilot/ping":
                    with parent._lock:
                        st = dict(parent._state)
                    self._send_json(200, {
                        "ok": True,
                        "service": "dp42-copilot-bridge",
                        "tick": st.get("tick"),
                        "stage": (st.get("experiment_lab") or {}).get("stage", "unknown"),
                    })
                elif self.path == "/api/copilot/state":
                    with parent._lock:
                        st = dict(parent._state)
                    self._send_json(200, {
                        "identity": st.get("identity", {}),
                        "goals": {
                            "active_goal": st.get("active_goal"),
                            "active_topic": st.get("active_topic"),
                            "missions": st.get("missions"),
                        },
                        "memory": st.get("hybrid_memory", {}),
                        "current_focus": {
                            "working_memory": st.get("working_memory"),
                            "latest_thought": st.get("latest_thought"),
                            "cortex_status": st.get("cortex_status"),
                        },
                        "experiment_lab": st.get("experiment_lab", {}),
                        "teacher_exam": st.get("teacher_exam", {}),
                        "v3_improvement": st.get("v3_improvement", {}),
                        "v4_lifecycle": st.get("v4_lifecycle", {}),
                        "curiosity": st.get("curiosity", {}),
                        "state_version": st.get("tick", 0),
                    })
                elif self.path in ("/copilot-docs", "/api/copilot/docs"):
                    body = _COPILOT_DOCS_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/copilot/selftest":
                    cid = uuid.uuid4().hex[:8]
                    with parent._lock:
                        st = dict(parent._state)
                    challenge_txt = f"[SELFTEST:{cid}] Jegyezd meg ezt az egyedi azonosítót ({cid}) és válaszolj: mi az aktuális kísérleti fázisod és miért?"
                    if parent.on_copilot_challenge:
                        res = parent.on_copilot_challenge("copilot_selftest", challenge_txt)
                    else:
                        res = {"answer": f"Stored {cid}", "reasoning": "", "confidence": 0.6}
                    entry = {
                        "ts": time.time(),
                        "session": "copilot_selftest",
                        "mode": "selftest",
                        "challenge_id": cid,
                        "input": challenge_txt,
                        "output": res.get("answer", ""),
                        "thought": res.get("reasoning", ""),
                        "confidence": res.get("confidence", 0.6),
                        "state_version": st.get("tick", 0),
                    }
                    parent._record_transcript(entry)
                    self._send_json(200, {
                        "ok": True,
                        "challenge_id": cid,
                        "challenge": challenge_txt,
                        "answer": res.get("answer", ""),
                        "state_version": st.get("tick", 0),
                    })
                elif self.path == "/api/copilot/transcript":
                    with parent._lock:
                        entries = list(parent._copilot_transcript)
                    self._send_json(200, {"ok": True, "count": len(entries), "entries": entries})
                elif self.path == "/api/copilot/run_exam":
                    res = parent.on_run_exam() if parent.on_run_exam else {"ok": False, "error": "no_exam_hook"}
                    self._send_json(200, {"ok": True, "exam": res})
                elif self.path == "/api/copilot/audit":
                    with parent._lock:
                        st = dict(parent._state)
                    self._send_json(200, AuditChecklistV1().run_audit(st))
                elif self.path == "/api/copilot/mcw1":
                    res = MCW1Runner(on_backlog=parent.on_mcw1_backlog).run()
                    self._send_json(200, res)
                elif self.path == "/api/copilot/curriculum":
                    res = parent.on_run_curriculum() if parent.on_run_curriculum else {"ok": False, "error": "no_curriculum_hook"}
                    self._send_json(200, res)
                elif self.path.startswith("/api/cam.jpg"):
                    with parent._lock:
                        img = parent._cam_jpg
                    self.send_response(200 if img else 204)
                    self.send_header("Content-Type", "image/jpeg")
                    self.end_headers()
                    if img:
                        self.wfile.write(img)
                elif self.path == "/api/copilot/run_exam":
                    res = parent.on_run_exam() if parent.on_run_exam else {"ok": False, "error": "no_exam_hook"}
                    self._send_json(200, {"ok": True, "exam": res})
                elif self.path == "/api/copilot/audit":
                    with parent._lock:
                        st = dict(parent._state)
                    self._send_json(200, AuditChecklistV1().run_audit(st))
                elif self.path == "/api/copilot/mcw1":
                    res = MCW1Runner(on_backlog=parent.on_mcw1_backlog).run()
                    self._send_json(200, res)
                elif self.path == "/api/copilot/curriculum":
                    res = parent.on_run_curriculum() if parent.on_run_curriculum else {"ok": False, "error": "no_curriculum_hook"}
                    self._send_json(200, res)
                else:
                    body = _HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)

            def _read_json(self) -> Optional[Dict[str, Any]]:
                try:
                    raw_len = self.headers.get("Content-Length", "0")
                    n = max(0, min(65536, int(raw_len)))
                    raw = self.rfile.read(n).decode("utf-8") if n else "{}"
                    obj = json.loads(raw or "{}")
                    return obj if isinstance(obj, dict) else {}
                except Exception:
                    return None

            def do_POST(self) -> None:
                data = self._read_json()
                if data is None:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"invalid_json"}')
                    return
                if self.path == "/api/say":
                    txt = str(data.get("text", "")).strip()
                    if txt and parent.on_say:
                        parent.on_say(txt)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')
                elif self.path == "/api/taste":
                    vec = [float(data.get(k, 0.0)) for k in ("sweet", "salty", "sour", "bitter", "umami")]
                    if parent.on_taste:
                        parent.on_taste(vec)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')
                elif self.path == "/api/topic":
                    t_name = str(data.get("topic", "")).strip()
                    if t_name and parent.on_topic:
                        parent.on_topic(t_name)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')
                elif self.path == "/api/mission":
                    if parent.on_mission:
                        parent.on_mission(data)
                    self._send_json(200, {"ok": True})
                elif self.path == "/api/copilot/message":
                    session = str(data.get("session", "copilot") or "copilot")
                    msg = str(data.get("message", "")).strip()
                    if parent.on_copilot_message:
                        res = parent.on_copilot_message(session, msg)
                    else:
                        if msg and parent.on_say:
                            parent.on_say(msg)
                        with parent._lock:
                            st = dict(parent._state)
                        res = {
                            "reply": st.get("latest_thought", ""),
                            "thought": st.get("latest_thought", ""),
                            "confidence": 0.65,
                            "state_version": st.get("tick", 0),
                        }
                    out_payload = {
                        "reply": res.get("reply", ""),
                        "thought": res.get("thought", ""),
                        "confidence": res.get("confidence", 0.5),
                        "state_version": res.get("state_version", 0),
                    }
                    parent._record_transcript({
                        "ts": time.time(),
                        "session": session,
                        "mode": "message",
                        "input": msg,
                        "output": out_payload["reply"],
                        "thought": out_payload["thought"],
                        "confidence": out_payload["confidence"],
                        "state_version": out_payload["state_version"],
                    })
                    self._send_json(200, out_payload)
                elif self.path == "/api/copilot/challenge":
                    session = str(data.get("session", "copilot") or "copilot")
                    challenge = str(data.get("challenge", data.get("message", ""))).strip()
                    if parent.on_copilot_challenge:
                        res = parent.on_copilot_challenge(session, challenge)
                    else:
                        res = {
                            "answer": f"Offline challenge queued: {challenge[:100]}",
                            "reasoning": "",
                            "confidence": 0.5,
                        }
                    out_payload = {
                        "answer": res.get("answer", res.get("reply", "")),
                        "reasoning": res.get("reasoning", res.get("thought", "")),
                        "thought": res.get("thought", ""),
                        "confidence": res.get("confidence", 0.5),
                        "state_version": res.get("state_version", 0),
                    }
                    parent._record_transcript({
                        "ts": time.time(),
                        "session": session,
                        "mode": "challenge",
                        "input": challenge,
                        "output": out_payload["answer"],
                        "thought": out_payload["reasoning"],
                        "confidence": out_payload["confidence"],
                        "state_version": res.get("state_version", 0),
                    })
                    self._send_json(200, out_payload)
                elif self.path == "/api/copilot/run_exam":
                    res = parent.on_run_exam() if parent.on_run_exam else {"ok": False, "error": "no_exam_hook"}
                    self._send_json(200, {"ok": True, "exam": res})
                elif self.path == "/api/copilot/audit":
                    with parent._lock:
                        st = dict(parent._state)
                    self._send_json(200, AuditChecklistV1().run_audit(st))
                elif self.path == "/api/copilot/mcw1":
                    res = MCW1Runner(on_backlog=parent.on_mcw1_backlog).run()
                    self._send_json(200, res)
                elif self.path == "/api/copilot/curriculum":
                    res = parent.on_run_curriculum() if parent.on_run_curriculum else {"ok": False, "error": "no_curriculum_hook"}
                    self._send_json(200, res)
                else:
                    self.send_response(404)
                    self.end_headers()

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
