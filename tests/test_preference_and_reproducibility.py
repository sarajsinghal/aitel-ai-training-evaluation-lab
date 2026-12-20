from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aitel import (
    benchmark_design,
    benchmarking,
    db,
    dpo_training,
    experiment_tracking,
    golden_datasets,
    preference_analysis,
    preference_datasets,
    reward_model,
)


class PreferenceAndReproducibilityTests(unittest.TestCase):
    def setUp(self):
        self.previous_db_path = db.DB_PATH
        self.temp = tempfile.TemporaryDirectory()
        db.DB_PATH = Path(self.temp.name) / "preference-reproducibility.db"
        db.init_db()

    def tearDown(self):
        db.DB_PATH = self.previous_db_path
        self.temp.cleanup()

    def _preference_version(self):
        dataset_id, version_id = preference_datasets.create_dataset(
            "Preference evaluation", "Small reviewer agreement and DPO fixture.", "curator"
        )
        for index in range(12):
            preferred = "A" if index < 9 else "B"
            for reviewer in ("reviewer-a", "reviewer-b"):
                preference_datasets.add_record(
                    version_id, f"Prompt {index}", f"Preferred response {index}", f"Other response {index}",
                    preferred, reviewer, "human_review", "Human comparison under the versioned rubric.",
                    model_a="model-a", model_b="model-b", confidence=0.9, category="helpfulness",
                )
        records = preference_datasets.records(version_id)
        with self.assertRaisesRegex(ValueError, "cannot independently QA-review"):
            preference_datasets.review_record(version_id, records[0]["id"], "approved", "reviewer-a")
        for record in records:
            preference_datasets.review_record(version_id, record["id"], "approved", "independent-qa")
        split_counts = preference_datasets.assign_splits(version_id, "curator", seed=17)
        self.assertTrue(all(split_counts[name] > 0 for name in ("train", "validation", "test")))
        preference_datasets.approve_version(version_id, "independent-approver")
        record_id = preference_datasets.records(version_id)[0]["id"]
        with db.connection() as conn:
            with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable"):
                conn.execute("UPDATE preference_records SET rationale='tampered' WHERE id=?", (record_id,))
            with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable"):
                conn.execute("DELETE FROM preference_records WHERE id=?", (record_id,))
        return dataset_id, version_id

    def _production_benchmark(self):
        dataset_id, _ = benchmarking.create_dataset(
            "Production benchmark", "Adjudicated factuality cases.", "General LLM Evaluation",
            "curator", provenance="adjudicated_reference",
        )
        version_id = golden_datasets.versions(dataset_id)[0]["id"]
        for index in range(10):
            benchmarking.add_case(
                version_id, f"FACT-{index}", f"Factuality prompt {index}",
                expected_behavior="Match evidence and avoid unsupported claims.",
                tags=["factuality"], provenance="adjudicated_reference",
                provenance_details="Curated and adjudicated by an independent reviewer.",
                actor="curator", reviewer_approval="peer-reviewer",
            )
        golden_datasets.approve_version(version_id, "approver")
        return dataset_id, version_id

    def test_versioned_preferences_are_prompt_disjoint_qa_gated_and_analysis_ready(self):
        dataset_id, version_id = self._preference_version()
        validation = preference_datasets.validate_version(version_id)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["training_ready"])
        self.assertEqual(validation["distinct_prompts_by_split"]["train"] +
                         validation["distinct_prompts_by_split"]["validation"] +
                         validation["distinct_prompts_by_split"]["test"], 12)

        analysis = preference_analysis.analyze(version_id)
        self.assertEqual(analysis["items_with_multiple_reviewers"], 12)
        self.assertEqual(analysis["cohen_kappa"]["cohen_kappa"], 1.0)
        self.assertEqual(analysis["fleiss_kappa"]["fleiss_kappa"], 1.0)
        self.assertEqual(analysis["bradley_terry"]["status"], "exploratory")
        self.assertEqual(analysis["bradley_terry"]["rankings"][0]["model"], "model-a")

        prepared = dpo_training.prepare_records(version_id)
        self.assertTrue(all(prepared[split] for split in ("train", "validation", "test")))
        self.assertEqual(prepared["train"][0]["chosen"].split()[0], "Preferred")
        with self.assertRaisesRegex(ValueError, "never downloads"):
            dpo_training.validate_training_config({
                "model_path": "organization/model", "output_dir": str(Path(self.temp.name) / "out")
            })

        next_version = preference_datasets.create_version(dataset_id, "curator")
        self.assertEqual(len(preference_datasets.records(next_version)), 24)
        with self.assertRaisesRegex(ValueError, "Only records in a draft"):
            preference_datasets.review_record(version_id, preference_datasets.records(version_id)[0]["id"], "rejected", "qa")

    def test_reward_model_scores_are_test_only_and_persist_held_out_metrics(self):
        _, version_id = self._preference_version()
        test_record = next(item for item in preference_datasets.records(version_id) if item["split"] == "test")
        score_a, score_b = (1.2, 0.1) if test_record["preferred_response"] == "A" else (0.1, 1.2)
        result = reward_model.evaluate_pairwise_scores(
            version_id, "local-reward-model",
            [{"record_id": test_record["id"], "score_a": score_a, "score_b": score_b}],
            "evaluator", model_revision="sha256:fixture",
        )
        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["pairwise_accuracy"], 1.0)
        self.assertEqual(reward_model.history(version_id)[0]["id"], result["id"])
        other = next(item for item in preference_datasets.records(version_id) if item["split"] != "test")
        with self.assertRaisesRegex(ValueError, "held-out test split"):
            reward_model.evaluate_pairwise_scores(
                version_id, "local-reward-model", [{"record_id": other["id"], "score_a": 1, "score_b": 0}], "evaluator"
            )

    def test_dpo_training_preflight_rejects_low_resource_and_existing_outputs(self):
        model_path = Path(self.temp.name) / "local-model"
        model_path.mkdir()
        config = dpo_training.validate_training_config({
            "model_path": str(model_path),
            "output_dir": str(Path(self.temp.name) / "new-output"),
            "device": "cpu",
            "max_sequence_length": 256,
            "batch_size": 1,
        })
        with self.assertRaisesRegex(RuntimeError, "below 4 GB"):
            dpo_training._validate_resource_budget(config, 100_000_000, 3_000_000_000)
        dpo_training._validate_resource_budget(config, 100_000_000, 8_000_000_000)
        with self.assertRaisesRegex(RuntimeError, "not have enough"):
            dpo_training._validate_resource_budget({**config, "device": "cuda"}, 1_000_000_000, None, 2_000_000_000)
        with self.assertRaisesRegex(ValueError, "already exists"):
            dpo_training.validate_training_config({
                "model_path": str(model_path), "output_dir": str(model_path),
            })

    def test_optional_dpo_dependency_absence_is_explicit_and_never_creates_artifacts(self):
        _, version_id = self._preference_version()
        model_path = Path(self.temp.name) / "local-model"
        model_path.mkdir()
        (model_path / "model.safetensors").write_bytes(b"test-only-weight-marker")
        output_path = Path(self.temp.name) / "output-not-created"
        config = {
            "model_path": str(model_path), "output_dir": str(output_path),
            "device": "cpu", "max_sequence_length": 256, "batch_size": 1,
        }
        with patch("aitel.dpo_training.importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Optional DPO training dependencies are missing"):
                dpo_training.train_dpo(version_id, config)
        self.assertFalse(output_path.exists())

    def test_legacy_preference_import_is_atomic_and_does_not_change_source_rows(self):
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO preferences(prompt,response_a,response_b,winner,rationale,reviewer) VALUES(?,?,?,?,?,?)",
                ("Legacy prompt", "Response A", "Response B", "B", "Legacy rationale", "legacy-reviewer"),
            )
        original_count = db.rows("SELECT COUNT(*) AS n FROM preferences")[0]["n"]
        _, version_id = preference_datasets.create_dataset(
            "Legacy import target", "Provenance-tested import.", "curator"
        )
        self.assertEqual(preference_datasets.import_legacy_preferences(version_id, "importer"), 1)
        self.assertEqual(preference_datasets.import_legacy_preferences(version_id, "importer"), 0)
        imported = preference_datasets.records(version_id)[0]
        self.assertEqual(imported["provenance_type"], "legacy_import")
        self.assertEqual(imported["preferred_response"], "B")
        self.assertEqual(db.rows("SELECT COUNT(*) AS n FROM preferences")[0]["n"], original_count)

    def test_benchmark_design_validation_and_secret_minimized_experiment_manifest(self):
        _, version_id = self._production_benchmark()
        design_id = benchmark_design.create_design(
            "Factuality v1", "Measure evidence support.", version_id, ["factuality"], 10,
            "Use frozen prompts, independent authoring, and no training/test overlap.", "curator",
        )
        design_report = benchmark_design.validate_design(design_id)
        self.assertTrue(design_report["valid"])
        self.assertEqual(design_report["dimension_coverage"]["factuality"], 10)
        benchmark_design.approve_design(design_id, "approver")

        run_id = benchmarking.create_run(
            version_id, "manual_import", "fixture-model", "operator",
            configuration={"evaluator_version": "v1"},
        )
        with db.connection() as conn:
            conn.execute(
                "UPDATE benchmark_runs SET model_version=?,configuration_json=? WHERE id=?",
                ("sk-secret-value", json.dumps({
                    "score_scale": "1-5_v1", "evaluator_version": "v1",
                    "api_key": "must-not-be-exported", "method_version": "Bearer secret-value",
                }), run_id),
            )
        manifest_id = experiment_tracking.create_manifest("reproducible run", run_id, "operator", seed=123)
        manifest = experiment_tracking.manifest(manifest_id)
        self.assertEqual(len(manifest["dataset_sha256"]), 64)
        self.assertEqual(manifest["configuration"]["evaluator_version"], "v1")
        self.assertNotIn("api_key", json.dumps(manifest))
        self.assertNotIn("secret-value", json.dumps(manifest))
        self.assertEqual(manifest["model_revision"], "")
        self.assertEqual(manifest["random_seed"], 123)


if __name__ == "__main__":
    unittest.main()
