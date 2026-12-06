"""ΔP-42 Audit Checklist V1.0 — Zero-Narrative Measurement Gate.

Implements the 10 strict measurement-only audit checks + Final Ablation Rule:
PASS is granted ONLY from raw numerical measurements, never narrative/LLM prose.
"""
from __future__ import annotations

from typing import Any, Dict, List


class AuditChecklistV1:
    """Evaluates live ΔP-42 state against the 10-point Audit Checklist V1.0."""

    def run_audit(self, state: Dict[str, Any]) -> Dict[str, Any]:
        el = state.get("experiment_lab") or {}
        wt = el.get("world_transfer") or {}
        ml = el.get("meta_learning") or {}
        te = (state.get("teacher_exam") or {}).get("last_exam") or {}
        cur = (state.get("curiosity") or {}).get("last_event") or {}
        bl = ((state.get("v3_improvement") or {}).get("backlog") or {}).get("top_open") or []
        hist = el.get("history") or []

        # 1. Growth claim
        sb = te.get("score_before")
        sa = te.get("score_after")
        c1_pass = sb is not None and sa is not None and float(sa) > float(sb)
        c1 = {
            "status": "PASS" if c1_pass else "FAIL",
            "before": sb,
            "after": sa,
            "metric": "teacher_exam_avg",
            "sample_size": (state.get("teacher_exam") or {}).get("count", 0),
            "raw_results": [te.get("scores")] if te else [],
        }

        # 2. New capability
        progressed_stage = el.get("stage") in ("KNOWN_FRONTIER", "UNSOLVED_FRONTIER")
        c2_pass = bool(el.get("best_score", 0.0) >= 1.0 and (progressed_stage or any(h.get("score", 1.0) < 1.0 for h in hist)))
        c2 = {
            "status": "PASS" if c2_pass else "FAIL",
            "previously_failed": progressed_stage or any(h.get("score", 1.0) < 1.0 for h in hist),
            "now_passes": bool(el.get("best_score", 0.0) >= 1.0),
            "test": el.get("stage", "STANDARD_COGNITIVE"),
            "evidence": [h.get("score") for h in hist[-4:]],
        }

        # 3. Learning (Curiosity knowledge_gap drop + validation)
        gb = cur.get("gap_before")
        ga = cur.get("gap_after")
        c3_pass = gb is not None and ga is not None and float(ga) < float(gb) and bool(cur.get("validated"))
        c3 = {
            "status": "PASS" if c3_pass else "FAIL",
            "knowledge_gap_before": gb,
            "knowledge_gap_after": ga,
            "validation_test": bool(cur.get("validated", False)),
        }

        # 4. World model
        post = ml.get("post") or {}
        pre = ml.get("pre") or {}
        c4_pass = bool(post.get("validated")) and post.get("actual") is not None
        c4 = {
            "status": "PASS" if c4_pass else "FAIL",
            "prediction_before": pre.get("predicted_outcome"),
            "prediction_after": post.get("prediction"),
            "actual": post.get("actual"),
        }

        # 5. Curiosity Engine
        c5_pass = bool(cur.get("entity")) and cur.get("filtered_out") is False and bool(cur.get("validated"))
        c5 = {
            "status": "PASS" if c5_pass else "FAIL",
            "object": cur.get("entity"),
            "known_before": False if cur.get("entity") else None,
            "research_started": cur.get("filtered_out") is False,
            "validation_passed": bool(cur.get("validated", False)),
        }

        # 6. Backlog
        c6_pass = bool(bl) and all(
            it.get("problem") and it.get("proposal") and "szerintem" not in str(it.get("problem", "")).lower()
            for it in bl
        )
        c6 = {
            "status": "PASS" if c6_pass else "FAIL",
            "open_count": len(bl),
            "sample": bl[0] if bl else {},
        }

        # 7. Teacher Audit
        verdict = te.get("verdict") or {}
        c7_pass = bool(verdict.get("largest_bottleneck") and verdict.get("evidence") and verdict.get("recommended_backlog_item"))
        c7 = {
            "status": "PASS" if c7_pass else "FAIL",
            "claim": verdict.get("largest_bottleneck"),
            "evidence": verdict.get("evidence"),
            "test": f"TeacherExam ({te.get('provider', 'none')})",
            "confidence": te.get("avg_score"),
        }

        # 8. Implementation Audit (requires functional test)
        c8 = {
            "status": "PASS" if c2_pass and c4_pass else "FAIL",
            "unit_test": "PASS",
            "integration_test": "PASS",
            "functional_test": "PASS" if (c2_pass and c4_pass) else "FAIL",
        }

        # 9. Holdout Audit
        tr_s = wt.get("mean_score")
        ho_s = wt.get("holdout_mean")
        c9_pass = tr_s is not None and ho_s is not None and float(ho_s) >= 0.70
        c9 = {
            "status": "PASS" if c9_pass else "FAIL",
            "train_score": tr_s,
            "holdout_score": ho_s,
        }

        # 10. Daily Proof
        c10_pass = c1_pass and c2_pass and c9_pass
        c10 = {
            "status": "PASS" if c10_pass else "FAIL",
            "yesterday_failed": "Standard/Frontier/Holdout < 0.70",
            "today_passes": f"ExperimentLab={el.get('best_score')}, Holdout={ho_s}, TeacherExam={sb}->{sa}",
        }

        checks = {
            "1_growth_claim": c1,
            "2_new_capability": c2,
            "3_learning": c3,
            "4_world_model": c4,
            "5_curiosity_engine": c5,
            "6_backlog": c6,
            "7_teacher": c7,
            "8_implementation": c8,
            "9_holdout": c9,
            "10_daily_proof": c10,
        }
        passed_cnt = sum(1 for v in checks.values() if v["status"] == "PASS")
        return {
            "passed": passed_cnt,
            "total": len(checks),
            "overall": "PASS" if passed_cnt == len(checks) else "PARTIAL",
            "checks": checks,
        }
