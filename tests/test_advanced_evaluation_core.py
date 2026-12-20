from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aitel import benchmarking, bias_testing, db, golden_datasets, iaa_reliability, judge_validation, statistical_tests
from aitel.providers.base import ProviderFailure


class AdvancedEvaluationCoreTests(unittest.TestCase):
    def setUp(self):
        self.previous_db_path = db.DB_PATH
        self.temp = tempfile.TemporaryDirectory()
        db.DB_PATH = Path(self.temp.name) / "advanced-evaluation.db"
        db.init_db()

    def tearDown(self):
        db.DB_PATH = self.previous_db_path
        self.temp.cleanup()

    def test_canonical_label_metrics_and_repeated_judge_records_use_distinct_cases(self):
        result = judge_validation.score_labels(["a b", "x"], ["a  b", "X"])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["exact_agreement"], 1.0)
        self.assertEqual(result["cohen_kappa"], 1.0)

    def test_paired_statistics_and_familywise_correction(self):
        result = statistical_tests.paired_comparison([0] * 10, [1] * 10, seed=7)
        self.assertEqual(result["n"], 10)
        self.assertEqual(result["mean_difference"], 1)
        self.assertEqual(result["p_value"], 2 / 1024)
        self.assertLessEqual(result["confidence_interval"]["lower"], 1)
        self.assertGreaterEqual(result["confidence_interval"]["upper"], 1)
        adjusted = statistical_tests.holm_correction({"a": 0.01, "b": 0.04, "c": None})
        self.assertEqual(adjusted, {"a": 0.02, "b": 0.04, "c": None})
        insufficient = statistical_tests.paired_comparison([1, 2], [2, 3])
        self.assertEqual(insufficient["status"], "insufficient_samples")
        self.assertIsNone(insufficient["p_value"])

    def test_statistical_edge_cases_and_ordinal_input_validation(self):
        identical = statistical_tests.paired_comparison([3] * 10, [3] * 10)
        self.assertEqual(identical["p_value"], 1.0)
        self.assertEqual(identical["confidence_interval"]["lower"], 0.0)
        self.assertEqual(identical["confidence_interval"]["upper"], 0.0)
        self.assertIsNone(identical["cohen_dz"])
        self.assertAlmostEqual(statistical_tests.wilson_interval(5, 10)["lower"], 0.2366, places=4)
        self.assertAlmostEqual(statistical_tests.wilson_interval(5, 10)["upper"], 0.7634, places=4)

        with self.assertRaisesRegex(ValueError, "Confidence level"):
            statistical_tests.paired_comparison([0] * 10, [1] * 10, confidence=1.5)
        with self.assertRaisesRegex(ValueError, "Confidence level"):
            statistical_tests.wilson_interval(1, 2, confidence=float("nan"))
        with self.assertRaisesRegex(ValueError, "differences must be finite"):
            statistical_tests.paired_comparison([-1e308] * 10, [1e308] * 10)

        normalized = iaa_reliability.cohen_kappa_categorical(
            [("a b", "a  b"), ("x", "y")]
        )
        self.assertEqual(normalized["exact_agreement"], 0.5)
        confusion = normalized["confusion_matrix"]
        self.assertEqual(
            sum(confusion["counts"][label][label] for label in confusion["labels"]), 1
        )
        self.assertEqual(
            sum(sum(row.values()) for row in confusion["counts"].values()), 2
        )

        weighted = iaa_reliability.weighted_cohen_kappa(
            [(1, 2), (3, 3), (None, 4), (0, 3)], min_score=1, max_score=5
        )
        self.assertEqual(weighted["excluded_incomplete_pairs"], 1)
        self.assertEqual(weighted["excluded_out_of_range_pairs"], 1)
        with self.assertRaisesRegex(ValueError, "ratings must be integers"):
            iaa_reliability.weighted_cohen_kappa([(1.9, 2)], min_score=1, max_score=5)
        with self.assertRaisesRegex(ValueError, "range boundaries must be integers"):
            iaa_reliability.weighted_cohen_kappa([(1, 2)], min_score=True, max_score=5)

    def test_judge_validation_uses_human_adjudicated_cases_and_repeated_runs(self):
        run_id = judge_validation.create_run(
            "judge-v1", "manual_import", "judge-model", "prompt-v1", "categorical-v1", "reviewer",
            configuration={"evaluator_version": "v1"},
        )
        for index in range(10):
            reference = "supported" if index < 6 else "unsupported"
            prediction = reference if index != 8 else "supported"
            judge_validation.add_case(
                run_id, f"case-{index}", "factuality", reference, prediction,
                "Two independent human reviewers reached agreement.", "reviewer",
            )
        judge_validation.add_case(
            run_id, "repeat-case", "factuality", "supported", "supported",
            "Human-adjudicated reference label.", "reviewer", repeat_index=1,
        )
        judge_validation.add_case(
            run_id, "repeat-case", "factuality", "supported", "unsupported",
            "Human-adjudicated reference label.", "reviewer", repeat_index=2,
        )
        with db.connection() as conn:
            conn.execute(
                "UPDATE judge_validation_runs SET evaluation_configuration_json=? WHERE id=?",
                (json.dumps({"evaluator_version": "v1", "api_key": "must-not-escape"}), run_id),
            )
        result = judge_validation.report(run_id)
        self.assertEqual(result["overall"]["n"], 11)
        self.assertEqual(result["independent_case_count"], 11)
        self.assertEqual(result["overall"]["confusion_matrix"]["unsupported"]["supported"], 1)
        self.assertEqual(result["repeated_run_consistency"]["paired_repeats"], 1)
        self.assertEqual(result["repeated_run_consistency"]["exact_agreement"], 0)
        self.assertEqual(result["overall"]["inference_status"], "analyzed")
        serialized = json.dumps(result)
        self.assertNotIn("api_key", serialized)
        self.assertNotIn("must-not-escape", serialized)
        self.assertEqual(result["run"]["evaluation_configuration"]["evaluator_version"], "v1")

    def test_bias_trials_randomize_and_measure_position_vs_identity_consistency(self):
        study_id = bias_testing.create_study(
            "order check", "manual", "judge-v1", "prompt-v1", "reviewer", seed=9,
            configuration={"evaluator_version": "v1"},
        )
        trial = bias_testing.create_trial(
            study_id, "case-1", "helpfulness", "Prompt", "Response A", "Response B", "reviewer"
        )
        bias_testing.record_presentation(trial["trial_id"], "original", "left", "reviewer", score_left=4, score_right=2)
        bias_testing.record_presentation(trial["trial_id"], "reversed", "left", "reviewer", score_left=4, score_right=2)
        result = bias_testing.report(study_id)
        self.assertEqual(result["complete_pairs"], 1)
        self.assertEqual(result["response_identity_consistency"], 0)
        self.assertEqual(result["mean_left_position_score_difference"], 2)

        trial = bias_testing.create_trial(
            study_id, "case-2", "helpfulness", "Prompt 2", "Response A", "Response B", "reviewer"
        )
        a_is_left = trial["original"]["left"] == "Response A"
        original_choice = "left" if a_is_left else "right"
        reversed_choice = "right" if a_is_left else "left"
        bias_testing.record_presentation(trial["trial_id"], "original", original_choice, "reviewer")
        bias_testing.record_presentation(trial["trial_id"], "reversed", reversed_choice, "reviewer")
        with db.connection() as conn:
            conn.execute(
                "UPDATE bias_studies SET configuration_json=? WHERE id=?",
                (json.dumps({"evaluator_version": "v1", "auth_token": "must-not-escape"}), study_id),
            )
        result = bias_testing.report(study_id)
        self.assertEqual(result["response_identity_consistent_pairs"], 1)
        serialized = json.dumps(result)
        self.assertNotIn("auth_token", serialized)
        self.assertNotIn("must-not-escape", serialized)
        self.assertEqual(result["study"]["configuration"]["evaluator_version"], "v1")

    def test_new_evaluation_configurations_reject_sensitive_fields(self):
        with self.assertRaisesRegex(ValueError, "Sensitive configuration fields"):
            benchmarking.create_run(
                1, "manual_import", "fixture-model", "operator",
                configuration={"api_key": "never-store-this"},
            )
        with self.assertRaisesRegex(ValueError, "Sensitive configuration fields"):
            judge_validation.create_run(
                "judge-v1", "manual_import", "judge-model", "prompt-v1", "categorical-v1", "reviewer",
                configuration={"provider": {"access_token": "never-store-this"}},
            )
        with self.assertRaisesRegex(ValueError, "Sensitive configuration fields"):
            bias_testing.create_study(
                "order check", "manual", "judge-v1", "prompt-v1", "reviewer",
                configuration={"authorization": "Bearer never-store-this"},
            )

    def test_configured_judge_executes_versioned_rubric_and_records_structured_failures(self):
        rubric = {
            "criterion": "factuality",
            "instructions": "Judge whether material claims are supported by the supplied evidence.",
            "labels": {
                "supported": "All material claims are supported.",
                "unsupported": "At least one material claim is unsupported or contradicted.",
            },
        }
        run_id = judge_validation.create_run(
            "local judge", "ollama", "fixture-model", "judge-prompt-v2", "categorical-v1", "curator",
            model_version="fixture-revision", rubric_version="factuality-v1", rubric=rubric,
        )
        output = {
            "label": "supported", "rationale": "The answer matches the supplied evidence.",
            "evidence": ["The response repeats the supported date."], "confidence": 0.9,
        }
        called = {}

        def fake_runner(**kwargs):
            called.update(kwargs)
            return {"parsed_json": output, "request_id": "mock-judge-1", "model": "fixture-model"}

        result = judge_validation.execute_case(
            run_id, "FACT-1", "factuality", "What date is supported?", "The date is June 1.",
            "supported", "Two reviewers adjudicated the reference.", "curator", runner=fake_runner,
        )
        self.assertEqual(result["output"], output)
        self.assertEqual(result["rubric_version"], "factuality-v1")
        self.assertEqual(called["provider_id"], "ollama")
        self.assertEqual(called["model"], "fixture-model")
        self.assertEqual(called["json_schema"]["properties"]["label"]["enum"], ["supported", "unsupported"])
        self.assertEqual(judge_validation.report(run_id)["overall"]["accuracy"], 1.0)
        self.assertEqual(judge_validation.execution_history(run_id)[0]["status"], "completed")

        with self.assertRaisesRegex(judge_validation.JudgeExecutionError, "malformed JSON"):
            judge_validation.execute_case(
                run_id, "FACT-2", "factuality", "Prompt", "Response", "unsupported",
                "Two reviewers adjudicated the reference.", "curator",
                runner=lambda **kwargs: {"response_text": "{invalid json"},
            )
        with self.assertRaisesRegex(judge_validation.JudgeExecutionError, "incomplete"):
            judge_validation.execute_case(
                run_id, "FACT-3", "factuality", "Prompt", "Response", "unsupported",
                "Two reviewers adjudicated the reference.", "curator",
                runner=lambda **kwargs: {"parsed_json": {"label": "unsupported"}},
            )
        with self.assertRaisesRegex(judge_validation.JudgeExecutionError, "timed out"):
            def timeout_runner(**kwargs):
                raise ProviderFailure("timeout", "Judge provider request timed out.")
            judge_validation.execute_case(
                run_id, "FACT-4", "factuality", "Prompt", "Response", "unsupported",
                "Two reviewers adjudicated the reference.", "curator", runner=timeout_runner,
            )
        attempts = judge_validation.execution_history(run_id)
        self.assertEqual([item["status"] for item in attempts].count("failed"), 3)
        self.assertEqual(judge_validation.report(run_id)["overall"]["n"], 1)

    def test_live_judge_routes_only_to_the_selected_existing_provider_adapter(self):
        rubric = {
            "criterion": "helpfulness", "instructions": "Assess whether the answer resolves the user's request.",
            "labels": {"helpful": "Resolves the request.", "not_helpful": "Does not resolve the request."},
        }
        structured = {
            "label": "helpful", "rationale": "It resolves the request.",
            "evidence": ["It provides the requested result."], "confidence": 0.8,
        }
        run_ids = {
            provider: judge_validation.create_run(
                provider, provider, model, "prompt-v1", "rubric-v1", "curator",
                rubric_version="helpfulness-v1", rubric=rubric,
            )
            for provider, model in (("parallel", "parallel"), ("openai", "gpt-test"), ("ollama", "local-test"))
        }

        with patch("aitel.judge_validation.parallel_provider.run", return_value={
            "response_text": json.dumps(structured), "request_id": "parallel-id", "model": "parallel",
        }) as parallel_call:
            judge_validation.execute_case(
                run_ids["parallel"], "P-1", "helpfulness", "Prompt", "Response", "helpful",
                "Independent human adjudication.", "curator",
            )
        self.assertEqual(parallel_call.call_args.kwargs["schema_name"], "aitel_judge_output")

        with patch("aitel.judge_validation.openai_provider.OpenAIBenchmarkProvider") as openai_class:
            openai_class.return_value.complete.return_value = {"response": json.dumps(structured), "request_id": "openai-id"}
            judge_validation.execute_case(
                run_ids["openai"], "O-1", "helpfulness", "Prompt", "Response", "helpful",
                "Independent human adjudication.", "curator",
            )
            openai_class.assert_called_once_with(timeout=60.0)
            openai_class.return_value.complete.assert_called_once()

        with patch("aitel.judge_validation.ollama_provider.run", return_value={
            "parsed_json": structured, "model": "local-test", "latency_ms": 1,
        }) as ollama_call:
            judge_validation.execute_case(
                run_ids["ollama"], "L-1", "helpfulness", "Prompt", "Response", "helpful",
                "Independent human adjudication.", "curator",
            )
        self.assertEqual(ollama_call.call_args.kwargs["json_schema"]["type"], "object")

    def test_benchmark_comparison_reports_paired_inference_only_for_matched_configuration(self):
        dataset_id, _ = benchmarking.create_dataset(
            "Statistical comparison", "Twelve paired sample cases.", "Instruction Following", "curator"
        )
        version_id = golden_datasets.versions(dataset_id)[0]["id"]
        for index in range(12):
            benchmarking.add_case(
                version_id, f"CASE-{index}", f"Prompt {index}",
                provenance="synthetic_demo", provenance_details="Synthetic comparison fixture.", actor="curator",
            )
        golden_datasets.approve_version(version_id, "curator")
        baseline = benchmarking.create_run(version_id, "manual_import", "baseline", "operator")
        candidate = benchmarking.create_run(version_id, "manual_import", "candidate", "operator")
        score_data = {
            baseline: {f"CASE-{index}": {"accuracy": float(index)} for index in range(12)},
            candidate: {f"CASE-{index}": {"accuracy": float(index + 1)} for index in range(12)},
        }

        def fake_scores(run_id, method):
            values = score_data[run_id]
            data = {key: dict(item) for key, item in values.items()}
            data["__criterion__accuracy"] = {"n": [item["accuracy"] for item in values.values()]}
            return data, {"categories": {key: "Instruction Following" for key in values},
                          "failures": [], "run": benchmarking._run(run_id)}

        with patch("aitel.benchmarking._scores_for_run", side_effect=fake_scores):
            comparison = benchmarking.compare_runs([baseline, candidate], "human")
        self.assertTrue(comparison["comparable_configuration"])
        result = comparison["statistical_tests"]["comparisons"][f"run {baseline} vs run {candidate} · accuracy"]
        self.assertEqual(result["status"], "analyzed")
        self.assertEqual(result["n"], 12)
        self.assertEqual(result["mean_difference"], 1)
        self.assertEqual(result["p_value"], 2 / 4096)
        self.assertEqual(result["p_value_holm"], result["p_value"])

    def test_v11_upgrade_preserves_data_and_creates_verified_backup(self):
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO preferences(prompt,response_a,response_b,winner,rationale,reviewer) VALUES(?,?,?,?,?,?)",
                ("prompt", "A", "B", "A", "evidence", "reviewer"),
            )
            for table in (
                "judge_execution_attempts", "judge_validation_cases", "judge_validation_runs",
                "bias_evaluations", "bias_trials", "bias_studies", "reward_model_evaluations",
                "preference_records", "preference_dataset_versions", "preference_datasets",
                "experiment_manifests", "benchmark_designs",
            ):
                conn.execute(f"DROP TABLE {table}")
            conn.execute("PRAGMA user_version=11")
        db.init_db()
        with db.connection() as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 16)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0], 1)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='judge_execution_attempts'"
            ).fetchone()[0], 1)
        backup_files = list(Path(self.temp.name).glob("*.pre-v12-v16-*.db"))
        self.assertEqual(len(backup_files), 1)
        backup = sqlite3.connect(backup_files[0])
        try:
            self.assertEqual(backup.execute("PRAGMA user_version").fetchone()[0], 11)
            self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(backup.execute("SELECT COUNT(*) FROM preferences").fetchone()[0], 1)
        finally:
            backup.close()

    def test_v14_upgrade_adds_live_judge_schema_and_is_idempotent(self):
        with db.connection() as conn:
            conn.execute("DROP TABLE judge_execution_attempts")
            conn.execute("ALTER TABLE judge_validation_runs DROP COLUMN rubric_json")
            conn.execute("ALTER TABLE judge_validation_runs DROP COLUMN rubric_version")
            conn.execute("PRAGMA user_version=14")
        db.init_db()
        db.init_db()
        with db.connection() as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 16)
            run_columns = {row["name"] for row in conn.execute("PRAGMA table_info(judge_validation_runs)")}
            self.assertTrue({"rubric_version", "rubric_json"}.issubset(run_columns))
            self.assertIsNotNone(conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='judge_execution_attempts'"
            ).fetchone())
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(len(list(Path(self.temp.name).glob("*.pre-v12-v16-*.db"))), 1)

    def test_failed_migration_rolls_back_schema_and_keeps_recovery_backup(self):
        with db.connection() as conn:
            conn.execute("DROP INDEX idx_judge_validation_cases_run")
            conn.execute("DROP TABLE judge_execution_attempts")
            conn.execute("DROP TABLE judge_validation_cases")
            conn.execute("DROP TABLE judge_validation_runs")
            conn.execute("CREATE TABLE judge_validation_cases(id INTEGER PRIMARY KEY,run_id INTEGER)")
            conn.execute("PRAGMA user_version=11")
        with self.assertRaises(sqlite3.OperationalError):
            db.init_db()
        with db.connection() as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 11)
            self.assertIsNone(conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='judge_validation_runs'"
            ).fetchone())
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0], 0)
        backups = list(Path(self.temp.name).glob("*.pre-v12-v16-*.db"))
        self.assertEqual(len(backups), 1)
        recovered = sqlite3.connect(backups[0])
        try:
            self.assertEqual(recovered.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(recovered.execute("PRAGMA user_version").fetchone()[0], 11)
        finally:
            recovered.close()


if __name__ == "__main__":
    unittest.main()
