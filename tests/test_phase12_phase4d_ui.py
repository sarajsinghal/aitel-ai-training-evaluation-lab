"""Phase 4D tests: Unified IAA, Calibration Workbench UI, provider controls, Accept/Dismiss, empty states, and exports."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from aitel import (
    ai_assist,
    calibration,
    db,
    golden_datasets,
    human_qa,
    iaa_reliability,
    language_studio,
    parallel_lab,
    quality_studio,
    training_ops,
    video_lab,
    workspace_pages,
)
from aitel.providers import ollama_provider, parallel_provider

ROOT = Path(__file__).resolve().parent.parent

OFFLINE_OLLAMA = {
    "available": False,
    "base_url": "http://localhost:11434",
    "selected_model": "llama3.2:3b",
    "model_installed": False,
    "models": [],
    "error_type": "connection_error",
    "error_message": "Connection refused (mocked offline).",
}

ONLINE_OLLAMA = {
    "available": True,
    "base_url": "http://localhost:11434",
    "selected_model": "llama3.2:3b",
    "model_installed": True,
    "models": [{"name": "llama3.2:3b", "size": 2000000000}],
    "error_type": None,
    "error_message": None,
}


class Phase4DUnifiedUITests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase4d.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def _seed_populated_workspace(self):
        # Demo data present in DB to verify strict isolation in UI and exports.
        quality_studio.import_demo_dataset()

        gid = quality_studio.create_guideline(
            "Hinglish Sentiment Guide",
            "Hindi-English code-switching",
            "Hinglish",
            "Assign Positive, Negative, or Neutral based on explicit sentiment cues.",
            {"Positive": "Clear praise", "Negative": "Clear complaint", "Neutral": "Informational"},
            [{"input": "Order bahut fast aaya!", "label": "Positive"}],
            "lead_curator",
        )
        e1 = quality_studio.create_example("Order bahut fast aaya!", "Hindi-English code-switching", "Hinglish", "lead_curator")
        e2 = quality_studio.create_example("Delivery late hui aur box broken tha.", "Hindi-English code-switching", "Hinglish", "lead_curator")
        e3 = quality_studio.create_example("Parcel shipped today, wait करना होगा।", "Hindi-English code-switching", "Hinglish", "lead_curator")

        # Paired + 3-rater real annotations (disagreement on e3 creates adjudication candidate).
        quality_studio.save_annotation(e1, "Riya Sharma", "Positive", {"polarity": "positive"}, "Fast praise", "bahut fast", False, [], gid, "complete")
        quality_studio.save_annotation(e1, "Aman Verma", "Positive", {"polarity": "positive"}, "Agree", "fast aaya", False, [], gid, "complete")

        quality_studio.save_annotation(e2, "Riya Sharma", "Negative", {"polarity": "negative"}, "Damaged delivery", "broken tha", True, ["incorrect_label"], gid, "complete")
        quality_studio.save_annotation(e2, "Aman Verma", "Negative", {"polarity": "negative"}, "Bad experience", "late hui", False, [], gid, "complete")

        quality_studio.save_annotation(e3, "Riya Sharma", "Neutral", {"polarity": "neutral"}, "Factual update", "shipped today", False, [], gid, "complete")
        quality_studio.save_annotation(e3, "Aman Verma", "Negative", {"polarity": "negative"}, "Delay frustration", "wait करना होगा", True, ["guideline_violation"], gid, "complete")
        quality_studio.save_annotation(e3, "Neha Gupta", "Neutral", {"polarity": "neutral"}, "Status notification", "Parcel shipped", False, [], gid, "complete")

        # Real Hindi-English paired reviews linked to e1 & gid.
        base_scores_a = {d: 4 for d in language_studio.DIMENSIONS}
        base_scores_b = {d: 4 for d in language_studio.DIMENSIONS}
        base_scores_b["naturalness"] = 5
        base_scores_b["meaning_preservation"] = 3
        language_studio.save(
            "English to Hindi",
            "Hinglish",
            "Please deliver my order quickly.",
            "कृपया मेरा order जल्दी भेजें।",
            "",
            base_scores_a,
            ["Code-switching mismatch"],
            {"meaning_preservation": "Preserves urgency cleanly"},
            "Natural code-switching",
            "Riya Sharma",
            metadata={"severity": "Minor"},
            example_id=e1,
            guideline_id=gid,
            status="complete",
        )
        language_studio.save(
            "English to Hindi",
            "Hinglish",
            "Please deliver my order quickly.",
            "कृपया मेरा order जल्दी भेजें।",
            "",
            base_scores_b,
            [],
            {"meaning_preservation": "Slight soften on please"},
            "Smooth and polite",
            "Aman Verma",
            metadata={"severity": "None (style difference only)"},
            example_id=e1,
            guideline_id=gid,
            status="complete",
        )

        # Production approved Golden Dataset + thresholds + 2 evaluators across attempts.
        _, prod_ver, _ = golden_datasets.create_dataset_with_benchmark_profile(
            "Hinglish Cal Set",
            "Hindi-English language quality",
            "Production calibration set",
            "lead_curator",
            benchmark_category="Hindi-English language quality",
            provenance_type="human_reviewed",
        )
        for key, txt, lbl in [
            ("hc1", "Great service yaar", "Positive"),
            ("hc2", "Bekar packaging thi", "Negative"),
            ("hc3", "Invoice attach hai", "Neutral"),
            ("hc4", "Thanks bhai, fast delivery", "Positive"),
        ]:
            golden_datasets.add_example(
                prod_ver, key, txt, lbl, "Lexical cue", "Verified gold label",
                "human_reviewed", "Two-curator consensus", "lead_curator", reviewer_approved_by="qa_lead",
            )
        golden_datasets.approve_version(prod_ver, "qa_lead")
        calibration.configure_pass_thresholds(prod_ver, "qa_lead", accuracy_threshold=0.75, kappa_threshold=0.50)

        a1 = calibration.start_attempt("Riya Sharma", prod_ver)
        calibration.submit(a1, {
            ex["response_id"]: {"answer": "Positive" if ex["example_key"] in {"hc1", "hc4", "hc3"} else "Negative"}
            for ex in calibration.attempt(a1)["examples"]
        })
        a2 = calibration.start_attempt("Riya Sharma", prod_ver)
        calibration.submit(a2, {
            ex["response_id"]: {"answer": {"hc1": "Positive", "hc2": "Negative", "hc3": "Neutral", "hc4": "Positive"}[ex["example_key"]]}
            for ex in calibration.attempt(a2)["examples"]
        })
        b1 = calibration.start_attempt("Aman Verma", prod_ver)
        calibration.submit(b1, {
            ex["response_id"]: {"answer": "Positive" if ex["example_key"] == "hc1" else "Negative"}
            for ex in calibration.attempt(b1)["examples"]
        })

        # Approved_demo dataset + demo attempt (must stay clearly separate).
        _, demo_ver, _ = golden_datasets.create_dataset_with_benchmark_profile(
            "Synthetic Demo Cal",
            "Sentiment and intent annotation",
            "Demo only",
            "lead_curator",
            benchmark_category="Sentiment and intent annotation",
            provenance_type="synthetic_demo",
        )
        golden_datasets.add_example(demo_ver, "dk1", "Demo ok", "Positive", "ev", "exp", "synthetic_demo", "synthetic", "lead_curator")
        golden_datasets.add_example(demo_ver, "dk2", "Demo bad", "Negative", "ev", "exp", "synthetic_demo", "synthetic", "lead_curator")
        golden_datasets.approve_version(demo_ver, "qa_lead")
        da = calibration.start_attempt("Riya Sharma", demo_ver)
        calibration.submit(da, {ex["response_id"]: {"answer": "Positive"} for ex in calibration.attempt(da)["examples"]})

        return {"gid": gid, "examples": (e1, e2, e3), "prod_ver": prod_ver, "a2": a2, "b1": b1, "da": da}

    def test_empty_db_renders_cleanly_without_fabricated_metrics_and_preserves_tabs(self):
        # Include synthetic demo data only; real IAA & calibration must still report unavailable / empty.
        quality_studio.import_demo_dataset()
        with patch.object(ollama_provider, "health_check", return_value=OFFLINE_OLLAMA):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Annotation Quality Studio"]).run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            self.assertEqual(
                [t.label for t in at.tabs],
                [
                    "Examples & annotations",
                    "Guidelines",
                    "Agreement & adjudication",
                    "Dataset import",
                    "Dataset library & QA",
                ],
            )
            seg = at.segmented_control(key="iaa_tab_view_mode")
            self.assertEqual(
                list(seg.options),
                [
                    "IAA Overview",
                    "Confusion Matrix",
                    "Hindi-English Reliability",
                    "Reviewer Pair Reliability",
                    "Adjudication & AI Explanations",
                ],
            )
            info_texts = " ".join(i.value for i in at.info)
            self.assertIn("IAA metrics are unavailable", info_texts)

            for view_name in list(seg.options):
                at.segmented_control(key="iaa_tab_view_mode").set_value(view_name).run()
                self.assertEqual(len(at.exception), 0, f"Exception in {view_name}: {[e.value for e in at.exception]}")

            # Calibration Workbench empty state.
            at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Calibration Workbench"]).run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            rendered_text = " ".join(
                [m.value for m in at.markdown]
                + [i.value for i in at.info]
                + [str(getattr(h, "body", getattr(h, "value", ""))) for h in at.get("html")]
            )
            self.assertIn("No calibration attempts have been submitted yet", rendered_text)
            self.assertIn("No approved Golden Dataset versions are ready for calibration yet", rendered_text)

    def test_populated_views_provider_toggle_and_accept_dismiss_without_mutation(self):
        seeded = self._seed_populated_workspace()

        def mock_runner(prompt, **kwargs):
            s = kwargs["schema_name"]
            if s == "aitel_calibration_feedback":
                payload = {
                    "incorrect_answer_explanations": [],
                    "recurring_mistakes": ["None in latest attempt"],
                    "confusion_matrix_patterns": "Clean diagonal alignment.",
                    "practice_recommendations": ["Maintain Neutral boundary checks"],
                    "guideline_clarifications": ["Keep Hindi cue notes brief"],
                    "rationale": "Grounded in stored attempt metrics.",
                }
            else:
                payload = {
                    "agreement_interpretation": "Moderate pair disagreement on mixed Hindi-English items.",
                    "disagreement_drivers": ["Delay cues interpreted differently"],
                    "guideline_improvements": ["Clarify shipping status vs sentiment"],
                    "reviewer_calibration_actions": ["Review Neutral shipping items"],
                    "rationale": "Grounded in computed IAA statistics.",
                }
            return {
                "model": "llama3.2:3b",
                "parsed_json": payload,
                "usage": {"input_tokens": 50, "output_tokens": 30, "total_tokens": 80},
                "latency_ms": 110,
                "parameters": {"num_ctx": 2048, "num_predict": 256},
            }

        cal_fb = ai_assist.generate_calibration_feedback(seeded["a2"], "qa_lead", runner=mock_runner)
        iaa_fb = ai_assist.explain_iaa_disagreements("qa_lead", runner=mock_runner)

        before_score = calibration.report(seeded["a2"])["score"]["accuracy"]
        before_gold = golden_datasets.version_detail(seeded["prod_ver"])["examples"][0]["reference_label"]

        # Test all 5 Agreement & adjudication views + Dismiss on IAA AI feedback in offline Ollama state (shows offline error cleanly without crashing).
        with patch.object(ollama_provider, "health_check", return_value=OFFLINE_OLLAMA):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Annotation Quality Studio"]).run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            for view_name in [
                "IAA Overview",
                "Confusion Matrix",
                "Hindi-English Reliability",
                "Reviewer Pair Reliability",
                "Adjudication & AI Explanations",
            ]:
                at.segmented_control(key="iaa_tab_view_mode").set_value(view_name).run()
                self.assertEqual(len(at.exception), 0, f"Failed view {view_name}: {[e.value for e in at.exception]}")

            # Advisory label visible and Dismiss works from Adjudication & AI Explanations view.
            warnings_joined = " | ".join(w.value for w in at.warning)
            self.assertIn("AI-Assisted Feedback — Requires Human Verification", warnings_joined)
            at.button(key=f"iaa_fb_dismiss_{iaa_fb['id']}").click().run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            iaa_after = next(x for x in ai_assist.list_suggestions(target_type="iaa_report") if x["id"] == iaa_fb["id"])
            self.assertEqual(iaa_after["status"], "dismissed")

        # Calibration Workbench with online Ollama mock + Accept button interaction + provider radio check.
        with patch.object(ollama_provider, "health_check", return_value=ONLINE_OLLAMA):
            at_cal = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
            at_cal.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Calibration Workbench"]).run()
            self.assertEqual(len(at_cal.exception), 0, [e.value for e in at_cal.exception])

            # Inspect production attempt a2 so cal_fb card renders.
            at_cal.selectbox(key="cal_inspect_select").set_value(seeded["a2"]).run()
            self.assertEqual(len(at_cal.exception), 0, [e.value for e in at_cal.exception])

            # Default provider control starts on Ollama when online.
            prov_ctrl = at_cal.radio(key=f"cal_{seeded['a2']}_ai_provider")
            self.assertEqual(prov_ctrl.value, "ollama")
            # Switching provider control to explicit Parallel renders cleanly without calling Parallel automatically.
            prov_ctrl.set_value("parallel").run()
            self.assertEqual(len(at_cal.exception), 0, [e.value for e in at_cal.exception])

            # Accept feedback button updates suggestion status only — no calibration/gold mutation.
            at_cal.button(key=f"cal_fb_{seeded['a2']}_accept_{cal_fb['id']}").click().run()
            self.assertEqual(len(at_cal.exception), 0, [e.value for e in at_cal.exception])

        cal_after = next(x for x in ai_assist.list_suggestions(target_type="calibration_attempt") if x["id"] == cal_fb["id"])
        self.assertEqual(cal_after["status"], "accepted")
        self.assertEqual(calibration.report(seeded["a2"])["score"]["accuracy"], before_score)
        self.assertEqual(golden_datasets.version_detail(seeded["prod_ver"])["examples"][0]["reference_label"], before_gold)

        # Settings & Providers renders Ollama status & Parallel Playground regression remains functional.
        with patch.object(ollama_provider, "health_check", return_value=OFFLINE_OLLAMA):
            at_set = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
            at_set.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Settings & Providers"]).run()
            self.assertEqual(len(at_set.exception), 0, [e.value for e in at_set.exception])

        with patch.object(
            parallel_provider,
            "run",
            return_value={
                "request_id": "par-ui-reg-1",
                "provider": "parallel.ai",
                "model": "parallel",
                "response_text": json.dumps({
                    "incorrect_answer_explanations": [],
                    "recurring_mistakes": ["None"],
                    "confusion_matrix_patterns": "Clean",
                    "practice_recommendations": ["Keep checking edge cases"],
                    "guideline_clarifications": ["None"],
                    "rationale": "Verified parallel regression",
                }),
                "citations": [{"url": "https://example.org", "title": "Ref"}],
                "metadata": {},
                "usage": {"total_tokens": 12},
                "status": "completed",
            },
        ):
            par_raw = parallel_provider.run("Check Parallel regression.")
            par_id = parallel_lab.save("Check Parallel regression.", "medium", par_raw)
            self.assertEqual(parallel_lab.get(par_id)["status"], "completed")
            par_ai = ai_assist.generate_calibration_feedback(seeded["a2"], "qa_lead", provider_id="parallel")
            self.assertEqual(par_ai["provider_id"], "parallel")
            self.assertEqual(par_ai["deployment_scope"], "cloud")

    def test_formula_safe_csv_and_json_exports_with_demo_isolation(self):
        seeded = self._seed_populated_workspace()

        # Add an additional real example + annotations + evaluator containing CSV formula characters & Unicode.
        gid = seeded["gid"]
        e_inj = quality_studio.create_example("=CMD|'/C calc'!A0 यह ठीक है", "Hindi-English code-switching", "Hinglish", "lead_curator")
        quality_studio.save_annotation(e_inj, "=EvilRater", "+Positive", {}, "@note", "यह ठीक है", False, [], gid, "complete")
        quality_studio.save_annotation(e_inj, "-SecondRater", "@Negative", {}, "=reason", "यह ठीक है", False, [], gid, "complete")

        rep = iaa_reliability.categorical_iaa_report()

        # 1. IAA CSV/JSON/JSONL exports
        iaa_csv = iaa_reliability.export_iaa_csv(rep)
        for row in csv.reader(io.StringIO(iaa_csv)):
            for cell in row:
                if len(cell) > 1 and cell[0] in ("=", "+", "-", "@"):
                    self.fail(f"Unescaped formula cell in IAA CSV: {cell!r}")
        iaa_json = json.loads(iaa_reliability.export_iaa_json(rep))
        self.assertIn("overall", iaa_json)
        iaa_jsonl_lines = [json.loads(line) for line in iaa_reliability.export_iaa_jsonl(rep).splitlines() if line.strip()]
        self.assertGreaterEqual(len(iaa_jsonl_lines), 1)

        # 2. Confusion matrix CSV/JSON exports
        cm_csv = iaa_reliability.export_confusion_matrix_csv(rep)
        self.assertIn("'+Positive", cm_csv)
        self.assertIn("'@Negative", cm_csv)
        cm_json = json.loads(iaa_reliability.export_confusion_matrix_json(rep))
        self.assertIn("+Positive", cm_json["confusion_matrix"]["counts"])

        # 3. Reviewer-pair CSV/JSON exports
        rp_csv = iaa_reliability.export_reviewer_pairs_csv(rep)
        self.assertIn("'=EvilRater", rp_csv)
        self.assertIn("'-SecondRater", rp_csv)
        rp_json = json.loads(iaa_reliability.export_reviewer_pairs_json(rep))
        self.assertGreaterEqual(len(rp_json["reviewer_pairs"]), 1)

        # 4. Calibration CSV/JSON exports preserve Unicode and respect include_demo isolation
        cal_prod_csv = calibration.export_calibration_csv(include_demo=False)
        self.assertNotIn("Synthetic Demo Cal", cal_prod_csv)
        self.assertIn("Hinglish Cal Set", cal_prod_csv)
        cal_all_json = json.loads(calibration.export_calibration_json(include_demo=True))
        self.assertEqual(len(cal_all_json), 4)
        self.assertTrue(any(a["version_status"] == "approved_demo" for a in cal_all_json))

        # 5. Evaluator performance CSV/JSON exports formula-safe and exclude demo records
        perf_csv = training_ops.export_performance_csv()
        self.assertIn("'=EvilRater", perf_csv)
        self.assertIn("'-SecondRater", perf_csv)
        perf_json = json.loads(training_ops.export_performance_json())
        self.assertGreaterEqual(len(perf_json["evaluators"]), 4)


if __name__ == "__main__":
    unittest.main()
