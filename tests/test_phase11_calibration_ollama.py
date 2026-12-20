"""Phase 4C tests: Calibration intelligence, expanded Ollama assistance, isolation, thresholds, and v11 migration."""
from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from aitel import (
    ai_assist,
    calibration,
    db,
    evaluation,
    golden_datasets,
    human_qa,
    operations_dashboard,
    parallel_lab,
    quality_studio,
    video_lab,
    workspace_pages,
)
from aitel.providers import ollama_provider, parallel_provider

ROOT = Path(__file__).resolve().parent.parent
BACKUP_V10_DB = (
    ROOT.parent
    / "work"
    / "aitel_v2.1.0_pre_phase4c_backup_20261218_230840"
    / "aitel.db"
)


class Phase4CCalibrationOllamaTests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase4c.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def _seed_production_golden_set(self, *, ordinal: bool = False):
        _, ver_id, _ = golden_datasets.create_dataset_with_benchmark_profile(
            f"Cal Set {'Ord' if ordinal else 'Cat'}",
            "Sentiment and intent annotation",
            "Calibration benchmark",
            "curator",
            benchmark_category="Sentiment and intent annotation",
            provenance_type="human_reviewed",
        )
        items = (
            [("k1", "Text 1", 1), ("k2", "Text 2", 3), ("k3", "Text 3", 5), ("k4", "Text 4", 4)]
            if ordinal
            else [
                ("k1", "Order refund?", "Billing"),
                ("k2", "Where is package?", "Support"),
                ("k3", "Double billed!", "Billing"),
                ("k4", "Track courier please.", "Support"),
            ]
        )
        for key, text, lbl in items:
            golden_datasets.add_example(
                ver_id,
                key,
                text,
                lbl,
                "Observable cue",
                "Gold rule rationale",
                "human_reviewed",
                "Reviewed by lead curator",
                "curator",
                reviewer_approved_by="lead",
            )
        golden_datasets.approve_version(ver_id, "lead")
        return ver_id

    def test_v10_to_v11_additive_migration_and_existing_data_preserved(self):
        if not BACKUP_V10_DB.exists():
            self.skipTest("Pre-Phase-4C v10 backup database not found.")
        copy_db = Path(self.tmp.name) / "v10_copy.db"
        shutil.copy2(BACKUP_V10_DB, copy_db)

        before = sqlite3.connect(f"file:{copy_db}?mode=ro", uri=True)
        try:
            self.assertEqual(before.execute("PRAGMA user_version").fetchone()[0], 10)
            before_golden = before.execute("SELECT COUNT(*) FROM golden_dataset_versions").fetchone()[0]
        finally:
            before.close()

        db.DB_PATH = copy_db
        db.init_db()
        db.init_db()
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 16)
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(c.execute("SELECT COUNT(*) FROM golden_dataset_versions").fetchone()[0], before_golden)
            gdv_cols = {r["name"] for r in c.execute("PRAGMA table_info(golden_dataset_versions)")}
            self.assertTrue({"calibration_pass_threshold", "calibration_kappa_threshold"}.issubset(gdv_cols))
            sql_def = c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='ai_assistant_suggestions'").fetchone()[0]
            self.assertIn("calibration_attempt", sql_def)
            self.assertIn("iaa_report", sql_def)
            self.assertIn("training_operations", sql_def)
            self.assertIn("evaluation_report", sql_def)

    def test_calibration_metrics_thresholds_ordinal_longitudinal_and_cohorts(self):
        ver_id = self._seed_production_golden_set(ordinal=False)
        calibration.configure_pass_thresholds(ver_id, "lead", accuracy_threshold=0.75, kappa_threshold=0.5)

        # Evaluator A attempt 1: 2/4 = 0.5 accuracy, mixed answers -> Needs Remediation.
        a1 = calibration.start_attempt("Eval A", ver_id)
        ex_a1 = calibration.attempt(a1)["examples"]
        ans_a1 = {
            ex["response_id"]: {"answer": "Billing" if ex["example_key"] in {"k1", "k2"} else "Support"}
            for ex in ex_a1
        }
        # k1 (Billing==Billing ok), k2 (Support!=Billing err), k3 (Billing!=Support err), k4 (Support==Support ok) => 2/4 = 0.5, kappa=0.0
        res1 = calibration.submit(a1, ans_a1)
        sc1 = res1["score"]
        self.assertEqual(sc1["accuracy"], 0.5)
        self.assertEqual(sc1["cohen_kappa"], 0.0)
        self.assertEqual(sc1["macro_f1"], 0.5)
        self.assertEqual(sc1["weighted_f1"], 0.5)
        self.assertFalse(sc1["thresholds"]["passed"])
        self.assertEqual(sc1["thresholds"]["status_label"], "Needs Remediation")

        # Evaluator A attempt 2: 4/4 = 1.0 accuracy => Pass + longitudinal delta +0.5 accuracy, +1.0 kappa!
        a2 = calibration.start_attempt("Eval A", ver_id)
        ex_a2 = calibration.attempt(a2)["examples"]
        ans_a2 = {
            ex["response_id"]: {"answer": "Billing" if ex["example_key"] in {"k1", "k3"} else "Support"}
            for ex in ex_a2
        }
        res2 = calibration.submit(a2, ans_a2)
        sc2 = res2["score"]
        self.assertEqual(sc2["accuracy"], 1.0)
        self.assertEqual(sc2["cohen_kappa"], 1.0)
        self.assertEqual(sc2["macro_f1"], 1.0)
        self.assertTrue(sc2["thresholds"]["passed"])
        self.assertEqual(sc2["thresholds"]["status_label"], "Pass")

        prog = calibration.longitudinal_progress("Eval A", ver_id)
        self.assertEqual(prog["attempt_count"], 2)
        self.assertEqual(prog["attempts"][1]["accuracy_delta"], 0.5)
        self.assertEqual(prog["attempts"][1]["kappa_delta"], 1.0)

        # Evaluator B submits attempt 1 (3/4 = 0.75) on same immutable version -> cohort comparison!
        b1 = calibration.start_attempt("Eval B", ver_id)
        ex_b1 = calibration.attempt(b1)["examples"]
        ans_b1 = {
            ex["response_id"]: {"answer": "Billing" if ex["example_key"] in {"k1", "k3", "k4"} else "Support"}
            for ex in ex_b1
        }
        calibration.submit(b1, ans_b1)
        cohort = calibration.evaluator_cohort_comparison(ver_id)
        self.assertEqual(cohort["evaluator_count"], 2)
        self.assertFalse(cohort["demo_only"])
        self.assertIsNotNone(cohort["cohort_fleiss_kappa"])

        # Ordinal golden set computes linear & quadratic weighted kappa cleanly.
        ord_ver = self._seed_production_golden_set(ordinal=True)
        oa = calibration.start_attempt("Eval A", ord_ver)
        ex_ord = calibration.attempt(oa)["examples"]
        ans_ord = {
            ex["response_id"]: {"answer": {"k1": "2", "k2": "3", "k3": "4", "k4": "4"}[ex["example_key"]]}
            for ex in ex_ord
        }
        ord_res = calibration.submit(oa, ans_ord)["score"]
        self.assertTrue(ord_res["ordinal_applicable"])
        self.assertIsNotNone(ord_res["linear_weighted_kappa"])
        self.assertIsNotNone(ord_res["quadratic_weighted_kappa"])

        # Approved_demo dataset stays isolated when include_demo=False.
        _, demo_ver, _ = golden_datasets.create_dataset_with_benchmark_profile(
            "Demo Cal Set",
            "Sentiment and intent annotation",
            "Synthetic cal",
            "curator",
            benchmark_category="Sentiment and intent annotation",
            provenance_type="synthetic_demo",
        )
        golden_datasets.add_example(
            demo_ver, "dk1", "Demo input", "Positive", "ev", "exp", "synthetic_demo", "synthetic", "curator"
        )
        golden_datasets.add_example(
            demo_ver, "dk2", "Demo input 2", "Negative", "ev", "exp", "synthetic_demo", "synthetic", "curator"
        )
        golden_datasets.approve_version(demo_ver, "curator")
        da = calibration.start_attempt("Eval A", demo_ver)
        ex_d = calibration.attempt(da)["examples"]
        d_res = calibration.submit(da, {ex["response_id"]: {"answer": "Positive"} for ex in ex_d})
        self.assertTrue(d_res["score"]["demo_only"])
        self.assertEqual(len(calibration.history(include_demo=False)), 4)  # a1, a2, b1, oa — NOT da!

    def test_expanded_ollama_calibration_iaa_ops_and_eval_feedback_isolation(self):
        ver_id = self._seed_production_golden_set(ordinal=False)
        a1 = calibration.start_attempt("Eval A", ver_id)
        ex_a1 = calibration.attempt(a1)["examples"]
        calibration.submit(a1, {ex["response_id"]: {"answer": "Billing"} for ex in ex_a1})

        # Seed real human annotation pair for IAA + human eval + demo isolation.
        quality_studio.import_demo_dataset()
        gid = quality_studio.create_guideline(
            "Real Guide", "Hindi-English code-switching", "Hinglish", "Choose A/B.", {"A": "A", "B": "B"}, [{"input": "x", "label": "A"}], "curator"
        )
        eid = quality_studio.create_example("Test Hinglish text.", "Hindi-English code-switching", "Hinglish", "curator")
        quality_studio.save_annotation(eid, "R1", "A", {}, "n1", "e1", False, [], gid, "complete")
        quality_studio.save_annotation(eid, "R2", "B", {}, "n2", "e2", False, [], gid, "complete")
        eid2 = quality_studio.create_example("Test Hinglish 2.", "Hindi-English code-switching", "Hinglish", "curator")
        quality_studio.save_annotation(eid2, "R1", "A", {}, "n1", "e1", False, [], gid, "complete")
        quality_studio.save_annotation(eid2, "R2", "A", {}, "n2", "e2", False, [], gid, "complete")

        ev_id = evaluation.save(
            "Explain refunds.",
            "Refunds process in 5 days.",
            {k: 4 for k in evaluation.DIMENSIONS},
            "Clear explanation verified.",
            "Eval A",
        )

        captured_prompts = []

        def mock_runner(prompt, **kwargs):
            captured_prompts.append((kwargs["schema_name"], prompt))
            s = kwargs["schema_name"]
            if s == "aitel_calibration_feedback":
                payload = {
                    "incorrect_answer_explanations": [{"example_key": "k2", "mistake_reason": "Missed tracking cue", "decision_tip": "Check shipping verbs"}],
                    "recurring_mistakes": ["Over-using Billing"],
                    "confusion_matrix_patterns": "Support items predicted as Billing.",
                    "practice_recommendations": ["Review Support examples"],
                    "guideline_clarifications": ["Distinguish refund vs parcel status"],
                    "rationale": "Grounded in 2 missed Support items.",
                }
            elif s == "aitel_iaa_explanation":
                payload = {
                    "agreement_interpretation": "Moderate kappa (0.0? Wait: check supplied metric) with boundary confusion.",
                    "disagreement_drivers": ["Ambiguous support cue"],
                    "guideline_improvements": ["Clarify A vs B border"],
                    "reviewer_calibration_actions": ["Run blind double-check"],
                    "rationale": "Explains precomputed statistics only.",
                }
            elif s == "aitel_training_ops_summary":
                payload = {
                    "executive_summary": "4 real human annotations and 1 real evaluation recorded.",
                    "bottlenecks_and_risks": ["Unpaired/disagreement queue"],
                    "coaching_priorities": ["Calibrate Eval A on Support"],
                    "recommended_actions": ["Adjudicate eid"],
                    "rationale": "Strictly reflects non-demo human totals.",
                }
            else:
                payload = {
                    "summary": "Balanced rubric scores (4/5).",
                    "key_strengths": ["Clarity"],
                    "key_weaknesses": ["No edge cases mentioned"],
                    "follow_up_recommendations": ["Verify SLA timeline"],
                    "rationale": "Based strictly on saved scores.",
                }
            return {
                "model": kwargs.get("model") or "llama3.2:3b",
                "parsed_json": payload,
                "usage": {"input_tokens": 90, "output_tokens": 40, "total_tokens": 130},
                "latency_ms": 210,
                "parameters": {"num_ctx": kwargs["num_ctx"], "num_predict": kwargs["num_predict"]},
            }

        # Default provider is ollama!
        cal_fb = ai_assist.generate_calibration_feedback(a1, "curator", runner=mock_runner)
        self.assertEqual(cal_fb["provider_id"], "ollama")
        self.assertEqual(cal_fb["deployment_scope"], "local")
        self.assertEqual(cal_fb["advisory_label"], "AI-Assisted Feedback — Requires Human Verification")
        # Gold labels and scores unchanged; Accept/Dismiss status update works.
        self.assertEqual(calibration.report(a1)["score"]["correct_count"], 2)
        accepted = ai_assist.mark_suggestion_status(cal_fb["id"], "accepted", "curator")
        self.assertEqual(accepted["status"], "accepted")

        iaa_fb = ai_assist.explain_iaa_disagreements("curator", runner=mock_runner)
        self.assertEqual(iaa_fb["target_type"], "iaa_report")
        self.assertEqual(iaa_fb["advisory_label"], "AI-Assisted Feedback — Requires Human Verification")

        ops_fb = ai_assist.summarize_training_operations("curator", runner=mock_runner)
        self.assertEqual(ops_fb["target_type"], "training_operations")
        # Confirm synthetic demo count did NOT leak into prompt's completed_real_human_annotations!
        ops_prompt = next(p for s, p in captured_prompts if s == "aitel_training_ops_summary")
        self.assertIn('"completed_real_human_annotations": 4', ops_prompt)
        self.assertIn('"demo_and_ai_excluded": true', ops_prompt)

        eval_fb = ai_assist.explain_evaluation_report("human_evaluation", ev_id, "curator", runner=mock_runner)
        self.assertEqual(eval_fb["target_type"], "evaluation_report")

        # Explicit no-fallback guard when Ollama fails + Parallel regression still works.
        with patch.object(parallel_provider, "run", side_effect=AssertionError("Never fall back to cloud!")), \
             patch.object(ollama_provider, "_http_json", side_effect=ollama_provider.OllamaError("connection_error", "Down")):
            with self.assertRaises(ollama_provider.OllamaError):
                ai_assist.generate_calibration_feedback(a1, "curator")
            with self.assertRaises(ollama_provider.OllamaError):
                ai_assist.summarize_training_operations("curator")

        # Hardware bounds respected & Parallel explicit cloud call still functional.
        with self.assertRaises(ValueError):
            ai_assist.generate_calibration_feedback(a1, "curator", num_predict=512)
        with patch.object(parallel_provider, "run", return_value={
            "request_id": "par-cal-1",
            "provider": "parallel.ai",
            "model": "parallel",
            "response_text": json.dumps({
                "summary": "Cloud explanation",
                "key_strengths": ["Clear"],
                "key_weaknesses": ["None"],
                "follow_up_recommendations": ["Done"],
                "rationale": "Cloud test",
            }),
            "citations": [],
            "metadata": {},
            "usage": {"total_tokens": 30},
            "status": "completed",
        }):
            cloud_ev = ai_assist.explain_evaluation_report("human_evaluation", ev_id, "curator", provider_id="parallel")
            self.assertEqual(cloud_ev["provider_id"], "parallel")
            self.assertEqual(cloud_ev["deployment_scope"], "cloud")

        # UI smoke check on Calibration Workbench & Operations Dashboard with mocked Ollama health.
        with patch.object(ollama_provider, "health_check", return_value={
            "available": False, "base_url": "http://localhost:11434", "selected_model": "llama3.2:3b",
            "model_installed": False, "models": [], "error_type": "connection_error", "error_message": "Offline",
        }):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Calibration Workbench"]).run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Operations Dashboard"]).run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])


if __name__ == "__main__":
    unittest.main()
