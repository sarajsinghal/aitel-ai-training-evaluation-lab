import tempfile
import unittest
from pathlib import Path

from aitel import (
    annotation,
    benchmarking,
    calibration,
    db,
    executive_dashboard,
    evaluation,
    golden_datasets,
    language_studio,
    parallel_lab,
    quality_control,
    quality_studio,
    rag_evaluation,
    video_lab,
)


class ExecutiveDashboardTests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.tmp = tempfile.TemporaryDirectory()
        db.DB_PATH = Path(self.tmp.name) / "executive-dashboard.sqlite"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        self.tmp.cleanup()

    def test_empty_dashboard_shows_zeroes_without_creating_records(self):
        before = db.rows("SELECT COUNT(*) AS n FROM evaluator_profiles")[0]["n"]
        result = executive_dashboard.summary()
        metrics = result["top_metrics"]
        self.assertEqual(metrics["annotation_tasks"], 0)
        self.assertEqual(metrics["completed_annotations"], 0)
        self.assertEqual(metrics["human_evaluations"], 0)
        self.assertEqual(metrics["automated_evaluations"], 0)
        self.assertEqual(metrics["benchmark_runs"], 0)
        self.assertEqual(metrics["benchmark_datasets"], 0)
        self.assertEqual(metrics["calibration_attempts"], 0)
        self.assertEqual(metrics["quality_control_actions"], 0)
        expected_activity = db.rows("SELECT action,entity AS module,created_at AS timestamp FROM audit_log ORDER BY id DESC LIMIT 15")
        self.assertEqual(result["recent_activity"], expected_activity)
        after = db.rows("SELECT COUNT(*) AS n FROM evaluator_profiles")[0]["n"]
        self.assertEqual(after, before, "Dashboard reads must not register reviewer profiles.")

    def test_dashboard_metrics_trace_to_saved_records_and_exclude_demo_quality(self):
        task_id = annotation.create_task("Classify this short review.", "Sentiment", "English", "reviewer-a", "curator")
        annotation.update_task(task_id, "positive", "Evidence supports positive sentiment.", "Complete", "reviewer-a")

        guideline_id = quality_studio.create_guideline(
            "Dashboard guideline", "Sentiment annotation", "English", "Use the explicit sentiment.",
            {"positive": "Favorable wording", "negative": "Unfavorable wording"}, [], "curator",
        )
        example_id = quality_studio.create_example("This is excellent.", "Sentiment annotation", "English", "curator")
        quality_studio.save_annotation(example_id, "reviewer-a", "positive", {}, "", "Excellent is favorable.", False, [], guideline_id)
        quality_studio.save_annotation(example_id, "reviewer-b", "positive", {}, "", "The wording is favorable.", False, [], guideline_id)
        with db.connection() as conn:
            conn.execute("INSERT INTO quality_examples(example_key,input_text,task_type,language,is_demo,created_by) VALUES('demo-one','Synthetic example','Sentiment annotation','English',1,'synthetic')")
            demo_id = conn.execute("SELECT id FROM quality_examples WHERE example_key='demo-one'").fetchone()[0]
        quality_studio.save_annotation(demo_id, "demo-reviewer", "positive", {}, "", "Synthetic sample.", False, [], None)

        scores = {key: 4 for key in evaluation.DIMENSIONS}
        human_id = evaluation.save("Question", "Answer", scores, "Evidence supports the scores.", "reviewer-a")
        response_id = parallel_lab.save("Question", "medium", {"request_id": "dashboard-response", "response_text": "Answer", "status": "completed"})
        with db.connection() as conn:
            conn.execute("INSERT INTO automated_evaluations(response_id,method_version,status,max_claims) VALUES(?,?,'failed',3)", (response_id, "test-v1"))

        dataset_id, profile_id = benchmarking.create_dataset("Dashboard dataset", "Dashboard test cases", "Instruction Following", "curator")
        version_id = golden_datasets.versions(dataset_id)[0]["id"]
        benchmarking.add_case(version_id, "DASH-1", "Return one short answer.", reference_answer={"label": "ok"}, expected_behavior="A concise answer.", provenance="synthetic_demo", provenance_details="Synthetic dashboard fixture.", actor="curator")
        golden_datasets.approve_version(version_id, "curator")
        run_id = benchmarking.create_run(version_id, "manual_import", "fixture-model", "operator")
        attempt_id = calibration.start_attempt("calibration-label", version_id)

        flag_id = quality_control.manual_flag("human_evaluation", human_id, "review", "Review this fixture.", "low", "quality-reviewer")
        quality_control.take_action(flag_id, "quality-reviewer", "comment", "Reviewed the fixture.")
        lang_scores = {key: 4 for key in language_studio.DIMENSIONS}
        language_studio.save("Hindi-English mixed-language", "Hinglish", "Test source", "Test candidate", "Corrected version", lang_scores, ["Awkward phrasing"], {"fluency": "Natural phrasing."}, "Reviewed against the supplied text.", "language-reviewer")
        rag_scores = {key: 4 for key in rag_evaluation.ALL_DIMENSIONS}
        rag_evaluation.save_review("Query", "Retrieved text", "Generated answer", None, "", [], rag_scores, "Reviewed separately.", "rag-reviewer")

        result = executive_dashboard.summary()
        metrics = result["top_metrics"]
        self.assertEqual(metrics["annotation_tasks"], 1)
        self.assertEqual(metrics["completed_annotations"], 3, "One completed task plus two completed real annotations; demo review excluded.")
        self.assertEqual(metrics["human_evaluations"], 1)
        self.assertEqual(metrics["automated_evaluations"], 1)
        self.assertEqual(metrics["benchmark_runs"], 1)
        self.assertEqual(metrics["benchmark_datasets"], 1)
        self.assertEqual(metrics["calibration_attempts"], 1)
        self.assertEqual(metrics["quality_control_actions"], 1)
        self.assertEqual(result["annotation_quality"]["completed_reviews"], 2)
        self.assertEqual(result["annotation_quality"]["agreement"]["paired_examples"], 1)
        self.assertEqual(result["language"]["review_count"], 1)
        self.assertEqual(result["language"]["hinglish_count"], 1)
        self.assertEqual(result["rag"]["review_count"], 1)
        self.assertEqual(result["benchmarking"]["available_runs"][0]["id"], run_id)
        self.assertEqual(result["recent_activity"], sorted(result["recent_activity"], key=lambda row: row["timestamp"], reverse=True))


if __name__ == "__main__":
    unittest.main()
