"""Phase 6 hardening tests: upload limits, secrets forwarding, Ollama caps & refresh, WAL concurrency, canonical IAA alignment."""
from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from aitel import (
    ai_assist,
    benchmarking,
    calibration,
    dataset_qa,
    db,
    executive_dashboard,
    golden_datasets,
    iaa_reliability,
    operations_dashboard,
    quality_studio,
    video_lab,
    workspace_pages,
)
from aitel.providers import base as provider_base, ollama_provider, openai_provider, parallel_provider

ROOT = Path(__file__).resolve().parent.parent


class Phase6HardeningTests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase6.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def test_upload_byte_row_nul_and_encoding_guards_preserve_unicode(self):
        # 1. Unicode + BOM works cleanly.
        bom_csv = "\ufeffexample_key,input_text,task_type,language\nk1,यह हिंदी टेक्स्ट ठीक है,Hindi-English code-switching,Hindi\n".encode("utf-8")
        parsed = dataset_qa.parse_dataset_bytes(bom_csv, "hindi_test.csv")
        self.assertEqual(parsed["encoding"], "utf-8-sig")
        self.assertEqual(parsed["rows"][0]["raw"]["input_text"], "यह हिंदी टेक्स्ट ठीक है")

        # 2. Binary NUL bytes and invalid encodings rejected cleanly.
        with self.assertRaisesRegex(ValueError, "NUL"):
            dataset_qa.parse_dataset_bytes(b"a,b\n1,x\x00y\n", "bad.csv")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            dataset_qa.parse_dataset_bytes(b"\xff\xfeinvalid", "bad.csv")

        # 3. Byte limit & row limit enforced cleanly without full decoding/OOM.
        with patch.object(dataset_qa, "MAX_DATASET_UPLOAD_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "safety limit"):
                dataset_qa.parse_dataset_bytes(b"input_text\n" + b"x" * 128, "large.csv")

        four_rows_csv = "input_text\nr1\nr2\nr3\nr4\n".encode("utf-8")
        four_rows_jsonl = "\n".join(f'{{"input_text": "r{i}"}}' for i in range(4)).encode("utf-8")
        with patch.object(dataset_qa, "MAX_DATASET_ROWS", 3):
            with self.assertRaisesRegex(ValueError, "3-row safety limit"):
                dataset_qa.parse_dataset_bytes(four_rows_csv, "many.csv")
            with self.assertRaisesRegex(ValueError, "3-row safety limit"):
                dataset_qa.parse_dataset_bytes(four_rows_jsonl, "many.jsonl")

    def test_streamlit_secrets_forwarding_and_ollama_benchmark_case_cap(self):
        fake_secrets = {
            "PARALLEL_API_KEY": "par-secret-mock",
            "OPENAI_API_KEY": "oai-secret-mock",
            "AITEL_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            "AITEL_OLLAMA_MODEL": "llama3.2:3b",
        }
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"PARALLEL_API_KEY", "OPENAI_API_KEY", "AITEL_OLLAMA_BASE_URL", "AITEL_OLLAMA_MODEL"}
        }
        with patch.dict(os.environ, clean_env, clear=True), patch.object(
            provider_base, "active_streamlit_secrets", return_value=fake_secrets
        ):
            self.assertEqual(parallel_provider._key_from_sources(), "par-secret-mock")
            self.assertEqual(openai_provider._key(), "oai-secret-mock")
            cfg = ollama_provider.resolve_config()
            self.assertEqual(cfg["base_url"], "http://127.0.0.1:11434")
            self.assertEqual(cfg["default_model"], "llama3.2:3b")

        # Verify Ollama benchmark executes bounded suites cleanly but blocks > MAX_OLLAMA_BENCHMARK_CASES.
        ds_id, _ = benchmarking.create_dataset("Cap Bench", "Local bound check", "Hindi Language Quality", "curator")
        ver_id = golden_datasets.versions(ds_id)[0]["id"]
        for i in range(benchmarking.MAX_OLLAMA_BENCHMARK_CASES + 1):
            benchmarking.add_case(
                ver_id, f"CASE-{i+1}", f"Prompt {i+1}", provenance="synthetic_demo", provenance_details="Synthetic", actor="curator"
            )
        golden_datasets.approve_version(ver_id, "curator")
        run_id = benchmarking.create_run(ver_id, "ollama", "llama3.2:3b", "operator")
        with patch.object(parallel_provider, "run", side_effect=AssertionError("Must never fall back to Parallel!")):
            with self.assertRaisesRegex(ValueError, f"{benchmarking.MAX_OLLAMA_BENCHMARK_CASES} cases"):
                benchmarking.execute_run(run_id)

    def test_sqlite_wal_mode_concurrent_reads_writes_and_integrity(self):
        with db.connection() as c:
            mode = c.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")

        errors: list[Exception] = []

        def writer():
            try:
                for i in range(8):
                    quality_studio.create_example(f"Concurrent sample {i}", "Text classification", "English", "worker")
            except Exception as exc:
                errors.append(exc)

        def reader():
            try:
                for _ in range(8):
                    iaa_reliability.categorical_iaa_report()
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        self.assertEqual(errors, [])

        con = sqlite3.connect(f"file:{db.DB_PATH}?mode=ro", uri=True)
        try:
            self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(con.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(con.execute("SELECT COUNT(*) FROM quality_examples").fetchone()[0], 8)
        finally:
            con.close()

    def test_canonical_iaa_alignment_across_dashboards_and_inline_ollama_refresh_ui(self):
        gid = quality_studio.create_guideline(
            "Align Guide", "Hindi-English code-switching", "Hinglish", "Choose Positive or Negative.",
            {"Positive": "Pos", "Negative": "Neg"}, [], "lead",
        )
        e1 = quality_studio.create_example("Great service bhai", "Hindi-English code-switching", "Hinglish", "lead")
        e2 = quality_studio.create_example("Bad parcel delivery", "Hindi-English code-switching", "Hinglish", "lead")
        e3 = quality_studio.create_example("Rejected item test", "Hindi-English code-switching", "Hinglish", "lead")

        quality_studio.save_annotation(e1, "R1", "Positive", {}, "n1", "ev1", False, [], gid, "complete")
        quality_studio.save_annotation(e1, "R2", "Positive", {}, "n2", "ev2", False, [], gid, "complete")
        quality_studio.save_annotation(e2, "R1", "Positive", {}, "n1", "ev1", False, [], gid, "complete")
        quality_studio.save_annotation(e2, "R2", "Negative", {}, "n2", "ev2", False, [], gid, "complete")
        a3_bad = quality_studio.save_annotation(e3, "R1", "Negative", {}, "n3", "ev3", False, [], gid, "complete")
        quality_studio.save_annotation(e3, "R2", "Positive", {}, "n3b", "ev3b", False, [], gid, "complete")
        quality_studio.submit_qa_review(
            "quality_annotation",
            a3_bad,
            "qa_lead",
            "rejected",
            error_categories=["incorrect_label"],
            severity="major",
            comments="Wrong label",
        )

        canon = iaa_reliability.categorical_iaa_report(version_basis="latest_eligible")
        legacy = quality_studio.agreement_report()
        exec_sum = executive_dashboard.summary()
        ops_sum = operations_dashboard.summary()

        self.assertEqual(legacy["canonical_engine"], "iaa_reliability")
        self.assertEqual(legacy["excluded_rejected_records"], 1)
        self.assertEqual(legacy["paired_examples"], canon["overall"]["paired_examples"])
        self.assertEqual(legacy["cohen_kappa"], canon["overall"]["cohen_kappa"])
        self.assertEqual(exec_sum["annotation_quality"]["agreement"]["cohen_kappa"], canon["overall"]["cohen_kappa"])
        self.assertEqual(ops_sum["evaluators"]["exact_interannotator_agreement"]["kappa"], canon["overall"]["cohen_kappa"])

        # Verify inline Refresh Ollama status button clears stale offline cache cleanly in Calibration UI.
        _, ver, _ = golden_datasets.create_dataset_with_benchmark_profile(
            "UI Refresh Set", "Hindi-English language quality", "desc", "lead",
            benchmark_category="Hindi-English language quality", provenance_type="human_reviewed",
        )
        golden_datasets.add_example(ver, "k1", "Text 1", "Positive", "ev", "exp", "human_reviewed", "reviewed", "lead", reviewer_approved_by="qa")
        golden_datasets.approve_version(ver, "qa")
        aid = calibration.start_attempt("R1", ver)
        ex = calibration.attempt(aid)["examples"]
        calibration.submit(aid, {ex[0]["response_id"]: {"answer": "Positive"}})

        offline = {
            "available": False, "base_url": "http://localhost:11434", "selected_model": "llama3.2:3b",
            "model_installed": False, "models": [], "error_type": "connection_error", "error_message": "Offline initially",
        }
        online = {
            "available": True, "base_url": "http://localhost:11434", "selected_model": "llama3.2:3b",
            "model_installed": True, "models": [{"name": "llama3.2:3b"}], "error_type": None, "error_message": None,
        }
        with patch.object(ollama_provider, "health_check", side_effect=[offline, online]):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Calibration Workbench"]).run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            self.assertTrue(any("Offline initially" in w.value for w in at.warning))
            at.button(key=f"cal_{aid}_refresh_ollama").click().run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            self.assertFalse(any("Offline initially" in w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()
