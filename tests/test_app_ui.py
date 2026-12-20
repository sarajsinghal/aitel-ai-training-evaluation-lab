"""Automated UI and chart-helper tests for the AITEL dashboard and navigation."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from aitel import (
    annotation,
    benchmarking,
    calibration,
    dashboard_ui,
    db,
    evaluation,
    executive_dashboard,
    golden_datasets,
    language_studio,
    parallel_lab,
    quality_control,
    quality_studio,
    rag_evaluation,
    video_lab,
    workspace_pages,
)

ROOT = Path(__file__).resolve().parent.parent
DARK_ONLY_HEXES = {"#0B1220", "#090F1B", "#111C2E", "#17243A", "#293A52", "#A8B5C9", "#F1F5F9"}


def _app_path() -> str:
    raw = os.environ.get("AITEL_APP_PATH")
    if not raw:
        return str(ROOT / "app.py")
    path = Path(raw)
    return str(path if path.is_absolute() else (ROOT / path))


class DashboardUiHelperTests(unittest.TestCase):
    def test_bar_chart_options_are_theme_aware_and_integer_safe(self):
        frame = pd.DataFrame([{"category": "Very long category name", "records": 2}])
        horizontal = dashboard_ui.build_bar_chart_option(
            frame,
            "category",
            "records",
            horizontal=True,
            value_label="Records",
        )
        self.assertIs(horizontal["dataset"]["source"], frame)
        self.assertEqual(horizontal["xAxis"]["minInterval"], 1)
        self.assertTrue(horizontal["yAxis"]["inverse"])
        self.assertEqual(horizontal["yAxis"]["axisLabel"]["overflow"], "truncate")
        self.assertTrue(horizontal["grid"]["containLabel"])
        self.assertNotIn("color", horizontal)
        serialized = str(horizontal)
        for bad_hex in DARK_ONLY_HEXES:
            self.assertNotIn(bad_hex, serialized)

        rating = dashboard_ui.build_bar_chart_option(
            pd.DataFrame([{"criterion": "Faithfulness", "mean": 4.25}]),
            "criterion",
            "mean",
            horizontal=True,
            integer_axis=False,
            value_max=5,
            value_label="Mean rating",
        )
        self.assertNotIn("minInterval", rating["xAxis"])
        self.assertEqual(rating["xAxis"]["max"], 5)
        self.assertEqual(rating["tooltip"]["valueFormatter"], "%.2f")

    def test_trend_chart_options_add_zoom_only_on_dense_history(self):
        short = pd.DataFrame({"day": ["2026-12-15", "2026-12-16"], "Evaluations": [1, 2]})
        short_opt = dashboard_ui.build_trend_chart_option(short)
        self.assertEqual(short_opt["yAxis"]["minInterval"], 1)
        self.assertNotIn("dataZoom", short_opt)

        long_df = pd.DataFrame(
            {"day": [f"2026-12-{i:02d}" for i in range(1, 16)], "Evaluations": list(range(1, 16))}
        )
        long_opt = dashboard_ui.build_trend_chart_option(long_df)
        self.assertIn("dataZoom", long_opt)


class AppUiTests(unittest.TestCase):
    def setUp(self):
        self.old_db = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "ui-test.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_db
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def test_advanced_workspaces_render_without_provider_calls(self):
        routes = (
            "Judge Validation",
            "Bias Testing",
            "Statistical Analysis",
            "Preference Dataset Management",
            "Preference Analysis",
            "Reward Model Evaluation",
            "DPO Training",
            "Experiment Tracking",
            "Benchmark Design",
            "Governance & Audit",
        )
        self.assertTrue(all(route in workspace_pages.ROUTE_TO_PAGE_PATH for route in routes))
        at = AppTest.from_file(_app_path(), default_timeout=45)
        at.run()
        self.assertEqual(len(at.exception), 0, [error.value for error in at.exception])
        for route in routes:
            with self.subTest(route=route):
                at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH[route]).run()
                self.assertEqual(len(at.exception), 0, [error.value for error in at.exception])

    def test_overview_renders_empty_state_with_tabs_and_no_writes(self):
        before = db.rows("SELECT COUNT(*) AS n FROM evaluator_profiles")[0]["n"]
        at = AppTest.from_file(_app_path(), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(
            [t.label for t in at.tabs],
            [
                ":material/analytics: Evaluation & Benchmarking",
                ":material/verified: Data & Language Quality",
                ":material/school: Training Operations",
            ],
        )
        html_blob = "\n".join(getattr(el, "value", "") for el in at.get("html"))
        for label in (
            "Annotation Tasks",
            "Completed Annotations",
            "Human Evaluations",
            "Automated Evaluations",
            "Benchmark Runs",
            "Benchmark Datasets",
            "Calibration Attempts",
            "Quality-Control Actions",
        ):
            self.assertIn(label, html_blob)
        after = db.rows("SELECT COUNT(*) AS n FROM evaluator_profiles")[0]["n"]
        self.assertEqual(after, before)

    def test_overview_renders_populated_metrics_tables_and_regression(self):
        tid = annotation.create_task("Classify sentiment.", "Sentiment", "English", "rev-a", "curator")
        annotation.update_task(tid, "positive", "Clear wording.", "Complete", "rev-a")

        gid = quality_studio.create_guideline(
            "UI Guideline",
            "Sentiment annotation",
            "English",
            "Use explicit sentiment.",
            {"positive": "Favorable", "negative": "Unfavorable"},
            [],
            "curator",
        )
        ex_id = quality_studio.create_example("Great product.", "Sentiment annotation", "English", "curator")
        quality_studio.save_annotation(ex_id, "rev-a", "positive", {}, "", "Positive word.", False, [], gid)
        quality_studio.save_annotation(ex_id, "rev-b", "positive", {}, "", "Clearly positive.", False, [], gid)
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO quality_examples(example_key,input_text,task_type,language,is_demo,created_by) "
                "VALUES('demo-ui','Synthetic','Sentiment annotation','English',1,'synthetic')"
            )
            demo_id = conn.execute("SELECT id FROM quality_examples WHERE example_key='demo-ui'").fetchone()[0]
        quality_studio.save_annotation(demo_id, "demo-rev", "positive", {}, "", "Demo note.", False, [], None)

        scores = {key: 4 for key in evaluation.DIMENSIONS}
        hid = evaluation.save("Prompt", "Response", scores, "Evidence.", "rev-a")
        rid = parallel_lab.save(
            "Prompt",
            "medium",
            {"request_id": "ui-resp-1", "response_text": "Answer", "status": "completed"},
        )
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO automated_evaluations(response_id,method_version,status,max_claims) VALUES(?,?,?,?)",
                (rid, "v1", "completed", 3),
            )
            # Backdate one evaluation so daily_activity spans at least two dates.
            conn.execute("UPDATE evaluations SET created_at=datetime('now','-2 day') WHERE id=?", (hid,))

        did, _ = benchmarking.create_dataset("UI Benchmark", "Cases", "Instruction Following", "curator")
        vid = golden_datasets.versions(did)[0]["id"]
        benchmarking.add_case(
            vid,
            "UI-1",
            "Summarize in one sentence.",
            reference_answer={"ok": True},
            expected_behavior="One sentence.",
            provenance="synthetic_demo",
            provenance_details="Test fixture.",
            actor="curator",
        )
        golden_datasets.approve_version(vid, "curator")
        run_a = benchmarking.create_run(vid, "manual_import", "model-a", "operator")
        run_b = benchmarking.create_run(vid, "manual_import", "model-b", "operator")
        case_a = benchmarking.run_cases(run_a)[0]
        case_b = benchmarking.run_cases(run_b)[0]
        benchmarking.import_manual_response(case_a["id"], provider_name="Vendor", model="model-a", response="One sentence.")
        benchmarking.import_manual_response(case_b["id"], provider_name="Vendor", model="model-b", response="Short sentence.")
        ev_evidence = {key: "Checked." for key in evaluation.DIMENSIONS}
        evaluation.save(case_a["input_text"], "One sentence.", scores, "Good.", "rev-a", None, ev_evidence, case_a["id"], [])
        evaluation.save(case_b["input_text"], "Short sentence.", {key: 5 for key in evaluation.DIMENSIONS}, "Better.", "rev-a", None, ev_evidence, case_b["id"], [])

        calibration.start_attempt("cal-rev", vid)
        flag_id = quality_control.manual_flag("human_evaluation", hid, "check", "Check fixture.", "low", "qa")
        quality_control.take_action(flag_id, "qa", "comment", "Checked.")
        language_studio.save(
            "Hindi-English mixed-language",
            "Hinglish",
            "Source",
            "Candidate",
            "Corrected",
            {key: 4 for key in language_studio.DIMENSIONS},
            ["Awkward phrasing"],
            {"fluency": "Reads naturally."},
            "Reviewed.",
            "lang-rev",
        )
        rag_evaluation.save_review(
            "Query",
            "Context",
            "Answer",
            None,
            "",
            [],
            {key: 4 for key in rag_evaluation.ALL_DIMENSIONS},
            "Grounded.",
            "rag-rev",
        )

        expected = executive_dashboard.summary()["top_metrics"]
        at = AppTest.from_file(_app_path(), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        html_blob = "\n".join(getattr(el, "value", "") for el in at.get("html"))
        expected_pairs = [
            ("Annotation Tasks", f"{expected['annotation_tasks']:,}"),
            ("Completed Annotations", f"{expected['completed_annotations']:,}"),
            ("Human Evaluations", f"{expected['human_evaluations']:,}"),
            ("Automated Evaluations", f"{expected['automated_evaluations']:,}"),
            ("Benchmark Runs", f"{expected['benchmark_runs']:,}"),
            ("Benchmark Datasets", f"{expected['benchmark_datasets']:,}"),
            ("Calibration Attempts", f"{expected['calibration_attempts']:,}"),
            ("Quality-Control Actions", f"{expected['quality_control_actions']:,}"),
        ]
        for label, formatted in expected_pairs:
            self.assertIn(label, html_blob)
            self.assertIn(formatted, html_blob)

        # Exercise the preserved regression comparison widget.
        method_box = next(s for s in at.selectbox if s.key == "dashboard_regression_method")
        method_box.select("automated").run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        # Exercise Model Comparison page with two evaluated runs (verifies chart & table rendering).
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Model Comparison"]).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        ms = at.multiselect[0]
        ms.select(ms.options[0]).select(ms.options[1]).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        # Verify Settings & Providers page never reveals secret values.
        with self.subTest("settings_no_secret_leak"):
            old_pkey = os.environ.get("PARALLEL_API_KEY")
            os.environ["PARALLEL_API_KEY"] = "super-secret-do-not-render"
            try:
                at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Settings & Providers"]).run()
                self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
                rendered_text = " ".join(
                    [getattr(x, "value", "") for x in (*at.markdown, *at.caption, *at.text, *at.info, *at.success, *at.get("html"))]
                )
                self.assertNotIn("super-secret-do-not-render", rendered_text)
            finally:
                if old_pkey is None:
                    os.environ.pop("PARALLEL_API_KEY", None)
                else:
                    os.environ["PARALLEL_API_KEY"] = old_pkey

    def test_all_sidebar_routes_and_video_workflows_render_without_exceptions(self):
        at = AppTest.from_file(_app_path(), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        self.assertEqual(len(workspace_pages.NAV_ITEMS), 45)
        for item in workspace_pages.NAV_ITEMS:
            page_path = f"app_pages/{item['slug']}.py"
            with self.subTest(route=item["route"]):
                at.switch_page(page_path).run()
                self.assertEqual(len(at.exception), 0, f"{item['route']}: {[e.value for e in at.exception]}")

        # Also exercise all 8 nested Video Intelligence workflows.
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["VIDEO INTELLIGENCE LAB"]).run()
        video_sections = [
            "Video Dataset Manager",
            "Video Annotation Studio",
            "Physical Plausibility Evaluation",
            "Timestamped Error Analysis",
            "Pairwise Preference Ranking",
            "Rubric Builder",
            "Evaluation Reports",
            "Quality Assurance Dashboard",
        ]
        for sec in video_sections:
            with self.subTest(video_section=sec):
                at.session_state["video_section"] = sec
                at.run()
                self.assertEqual(len(at.exception), 0, f"video/{sec}: {[e.value for e in at.exception]}")

        # Verify ML Engineering interactive experiment execution and feature importance chart.
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["ML Engineering"]).run()
        train_btn = next(b for b in at.button if b.label == "Train and evaluate")
        train_btn.click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertGreaterEqual(len(at.metric), 6)

    def test_prioritized_workflows_render_and_operate_end_to_end(self):
        # Populate representative workflow data on disposable DB.
        gid = quality_studio.create_guideline(
            "UI Flow Guideline",
            "Intent classification",
            "English",
            "Classify explicit intent.",
            {"billing": "Invoice question", "support": "Help request"},
            [],
            "lead",
        )
        ex = quality_studio.create_example("Where can I download my GST invoice?", "Intent classification", "English", "lead")
        a1 = quality_studio.save_annotation(ex, "rev-1", "billing", {}, "", "Invoice wording.", False, [], gid)
        b1 = quality_studio.save_annotation(ex, "rev-2", "support", {}, "", "Download help.", False, ["label-boundary confusion"], gid)
        quality_studio.adjudicate(ex, a1, b1, "lead", "billing", {}, "Primary goal is invoice retrieval.")

        rid = parallel_lab.save(
            "Verify SLA guarantee.",
            "low",
            {"request_id": "wf-auto-1", "response_text": "Uptime is 99.9%.", "status": "completed"},
        )
        scores_h = {k: 4 for k in evaluation.DIMENSIONS}
        evaluation.save("Verify SLA guarantee.", "Uptime is 99.9%.", scores_h, "Verified SLA.", "rev-1", rid)
        with db.connection() as conn:
            ae_id = int(
                conn.execute(
                    "INSERT INTO automated_evaluations(response_id,method_version,status,max_claims,criteria_json,metrics_json) VALUES(?,?,?,?,?,?)",
                    (
                        rid,
                        "parallel_assisted_v1",
                        "completed",
                        3,
                        '{"accuracy":{"score":5,"confidence":0.9,"method":"deterministic_claim_verdict_ratio","explanation":"Supported"},"relevance":{"score":4,"confidence":0.8,"method":"parallel_provider_assisted_rubric_v1","explanation":"Direct"}}',
                        '{"factual_accuracy_score":5,"supported_claim_count":1,"contradicted_claim_count":0,"partially_supported_claim_count":0,"insufficient_evidence_claim_count":0}',
                    ),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO automated_claims(evaluation_id,response_id,claim_text,category,objectively_verifiable,verdict,verification_status,explanation) VALUES(?,?,?,?,?,?,?,?)",
                (ae_id, rid, "Uptime is 99.9%.", "Statistical claim", 1, "Supported", "assessed", "Matches published SLA."),
            )

        did, _ = benchmarking.create_dataset("WF Bench", "Workflow test suite", "Instruction Following", "lead")
        vid = golden_datasets.versions(did)[0]["id"]
        benchmarking.add_case(vid, "WF-1", "Say hello.", expected_behavior="Concise greeting.", provenance="synthetic_demo", provenance_details="Test fixture.", actor="lead")
        golden_datasets.approve_version(vid, "lead")
        r1 = benchmarking.create_run(vid, "manual_import", "model-x", "op")
        r2 = benchmarking.create_run(vid, "manual_import", "model-y", "op")
        c1 = benchmarking.run_cases(r1)[0]
        c2 = benchmarking.run_cases(r2)[0]
        benchmarking.import_manual_response(c1["id"], provider_name="Test", model="model-x", response="Hello!")
        benchmarking.import_manual_response(c2["id"], provider_name="Test", model="model-y", response="Hello there!")
        evaluation.save(c1["input_text"], "Hello!", scores_h, "Good.", "rev-1", None, None, c1["id"], [])
        evaluation.save(c2["input_text"], "Hello there!", {k: 5 for k in evaluation.DIMENSIONS}, "Great.", "rev-1", None, None, c2["id"], [])

        language_studio.save(
            "Hindi to English",
            "Formal Hindi",
            "कृपया फाइल भेजें।",
            "Please send the file.",
            "Kindly send the file.",
            {k: 4 for k in language_studio.DIMENSIONS},
            ["Dialect/style preference only"],
            {"fluency": "Polite phrasing."},
            "Clear translation.",
            "lang-rev",
            metadata={"severity": "None (style difference only)"},
        )

        at = AppTest.from_file(_app_path(), default_timeout=30)
        for route_name in (
            "Hindi-English Quality Studio",
            "Annotation Quality Studio",
            "Automated Evaluation",
            "Response Evaluation",
            "Response Collection",
            "Model Comparison",
            "Regression Testing",
            "Benchmark Reports",
            "Benchmark Failure Analysis",
            "Operations & Audit",
        ):
            with self.subTest(workflow=route_name):
                at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH[route_name]).run()
                self.assertEqual(len(at.exception), 0, f"{route_name}: {[e.value for e in at.exception]}")

        # Verify Video Intelligence storage & deployment requirements expander is present on Dataset Manager.
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["VIDEO INTELLIGENCE LAB"]).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        expander_labels = [e.label for e in at.expander]
        self.assertTrue(any("Storage, privacy, and production deployment requirements" in lbl for lbl in expander_labels))


if __name__ == "__main__":
    unittest.main()
