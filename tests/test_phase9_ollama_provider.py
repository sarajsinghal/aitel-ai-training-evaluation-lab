"""Phase 3.5 tests: Ollama local provider, AI assistance isolation, benchmarking, UI, and v10 migration."""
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
    automated_evaluation,
    benchmarking,
    dataset_qa,
    db,
    golden_datasets,
    human_qa,
    language_studio,
    parallel_lab,
    quality_studio,
    video_lab,
    workspace_pages,
)
from aitel.providers import benchmark_adapters, ollama_provider, parallel_provider

ROOT = Path(__file__).resolve().parent.parent
BACKUP_V9_DB = (
    ROOT.parent
    / "work"
    / "aitel_v2.1.0_pre_phase35_backup_20261218_222253"
    / "aitel.db"
)


class Phase35OllamaTests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase35.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def _seed_example(self):
        gid = quality_studio.create_guideline(
            "Hinglish Intent Guide",
            "Hindi-English code-switching",
            "Hinglish",
            "Label customer intent cleanly.",
            {"Support": "Requests help", "Billing": "Asks about invoice"},
            [{"input": "Bill check karo", "label": "Billing"}],
            "curator",
        )
        eid = quality_studio.create_example(
            "Mera refund abhi tak process nahi hua hai, please check karein.",
            "Hindi-English code-switching",
            "Hinglish",
            "curator",
        )
        return gid, eid

    def test_v9_to_v10_additive_migration_and_safe_select(self):
        if BACKUP_V9_DB.exists():
            copy_db = Path(self.tmp.name) / "v9_copy.db"
            shutil.copy2(BACKUP_V9_DB, copy_db)
            before = sqlite3.connect(f"file:{copy_db}?mode=ro", uri=True)
            try:
                self.assertEqual(before.execute("PRAGMA user_version").fetchone()[0], 9)
                before_assigns = before.execute("SELECT COUNT(*) FROM annotation_review_assignments").fetchone()[0]
            finally:
                before.close()
            db.DB_PATH = copy_db
            db.init_db()
            db.init_db()
            with db.connection() as c:
                self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 16)
                self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(c.execute("SELECT COUNT(*) FROM annotation_review_assignments").fetchone()[0], before_assigns)
                tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertIn("ai_assistant_suggestions", tables)
            self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM ai_assistant_suggestions")[0]["n"], 0)
        else:
            with db.connection() as c:
                self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 16)
            self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM ai_assistant_suggestions")[0]["n"], 0)

    def test_ollama_health_check_and_model_discovery(self):
        def ok_transport(method, url, payload, timeout):
            self.assertEqual(method, "GET")
            self.assertTrue(url.endswith("/api/tags"))
            return 200, {
                "models": [
                    {
                        "name": "llama3.2:3b",
                        "size": 2019393189,
                        "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M", "family": "llama"},
                    }
                ]
            }

        models = ollama_provider.list_models(transport=ok_transport)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["name"], "llama3.2:3b")

        health_ok = ollama_provider.health_check(model="llama3.2:3b", transport=ok_transport)
        self.assertTrue(health_ok["available"])
        self.assertTrue(health_ok["model_installed"])

        health_missing = ollama_provider.health_check(model="missing-model:1b", transport=ok_transport)
        self.assertTrue(health_missing["available"])
        self.assertFalse(health_missing["model_installed"])
        self.assertEqual(health_missing["error_type"], "model_not_installed")

        def down_transport(method, url, payload, timeout):
            raise ollama_provider.OllamaError("connection_error", "Connection refused.")

        health_down = ollama_provider.health_check(transport=down_transport)
        self.assertFalse(health_down["available"])
        self.assertEqual(health_down["error_type"], "connection_error")

        # Non-local or credentialed base URLs are rejected safely.
        with self.assertRaises(ollama_provider.OllamaError):
            ollama_provider.validate_base_url("http://user:pass@localhost:11434")
        with self.assertRaises(ollama_provider.OllamaError):
            ollama_provider.validate_base_url("http://example.com:11434")

    def test_ollama_run_structured_json_hardware_limits_and_errors(self):
        schema = {
            "type": "object",
            "properties": {"label": {"type": "string"}, "confidence": {"type": "number"}},
            "required": ["label"],
            "additionalProperties": False,
        }
        seen_bodies = []

        def ok_chat(method, url, payload, timeout):
            self.assertEqual(method, "POST")
            self.assertTrue(url.endswith("/api/chat"))
            self.assertFalse(payload["stream"])
            seen_bodies.append(payload)
            return 200, {
                "model": "llama3.2:3b",
                "done_reason": "stop",
                "prompt_eval_count": 30,
                "eval_count": 12,
                "message": {"role": "assistant", "content": json.dumps({"label": "Billing", "confidence": 0.85})},
            }

        res = ollama_provider.run("Classify bill", json_schema=schema, transport=ok_chat)
        self.assertEqual(res["provider_id"], "ollama")
        self.assertEqual(res["deployment_scope"], "local")
        self.assertEqual(res["parsed_json"], {"label": "Billing", "confidence": 0.85})
        self.assertEqual(res["usage"], {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42})
        self.assertEqual(seen_bodies[0]["options"]["num_ctx"], 2048)
        self.assertEqual(seen_bodies[0]["options"]["num_predict"], 256)

        # Opt-in 4096 allowed, > 2048 rejected without opt-in, > 384 num_predict rejected.
        ollama_provider.run("Classify bill", num_ctx=4096, allow_extended_context=True, json_schema=schema, transport=ok_chat)
        with self.assertRaises(ValueError):
            ollama_provider.run("Classify bill", num_ctx=4096, allow_extended_context=False, transport=ok_chat)
        with self.assertRaises(ValueError):
            ollama_provider.run("Classify bill", num_predict=512, transport=ok_chat)

        # Malformed JSON -> invalid_json error.
        def bad_json_chat(method, url, payload, timeout):
            return 200, {"model": "llama3.2:3b", "message": {"content": "not valid json"}}

        with self.assertRaises(ollama_provider.OllamaError) as bad_ctx:
            ollama_provider.run("Classify", json_schema=schema, transport=bad_json_chat)
        self.assertEqual(bad_ctx.exception.kind, "invalid_json")

        # Schema mismatch -> schema_validation_failed error.
        def bad_schema_chat(method, url, payload, timeout):
            return 200, {"model": "llama3.2:3b", "message": {"content": json.dumps({"wrong_field": 123})}}

        with self.assertRaises(ollama_provider.OllamaError) as sch_ctx:
            ollama_provider.run("Classify", json_schema=schema, transport=bad_schema_chat)
        self.assertEqual(sch_ctx.exception.kind, "schema_validation_failed")

        # Timeout & connection error cleanly via mocked opener.
        def timeout_opener(req, timeout):
            raise TimeoutError("timed out")

        with self.assertRaises(ollama_provider.OllamaError) as to_ctx:
            ollama_provider.run("Classify", opener=timeout_opener)
        self.assertEqual(to_ctx.exception.kind, "timeout")

        def conn_opener(req, timeout):
            import urllib.error
            raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

        with self.assertRaises(ollama_provider.OllamaError) as ce_ctx:
            ollama_provider.run("Classify", opener=conn_opener)
        self.assertEqual(ce_ctx.exception.kind, "connection_error")

    def test_no_automatic_cloud_fallback_on_ollama_failure(self):
        gid, eid = self._seed_example()

        def failing_ollama_chat(*args, **kwargs):
            raise ollama_provider.OllamaError("connection_error", "Ollama unreachable")

        with patch.object(parallel_provider, "run", side_effect=AssertionError("Cloud fallback is strictly forbidden!")), \
             patch.object(ollama_provider, "_http_json", side_effect=failing_ollama_chat):
            with self.assertRaises(ollama_provider.OllamaError):
                ai_assist.suggest_annotation_draft(eid, "curator", provider_id="ollama", guideline_id=gid)

        # Failed attempt logged cleanly without contacting Parallel cloud API.
        suggs = ai_assist.list_suggestions(target_type="quality_example", target_id=eid, include_failed=True)
        self.assertEqual(len(suggs), 1)
        self.assertEqual(suggs[0]["status"], "failed")
        self.assertEqual(suggs[0]["provider_id"], "ollama")
        self.assertEqual(suggs[0]["deployment_scope"], "local")

    def test_benchmark_ollama_provider_execution_and_retry(self):
        avail = benchmark_adapters.available_benchmark_providers(ollama_available=True, ollama_models=["llama3.2:3b"])
        self.assertTrue(any(p["provider_id"] == "ollama" for p in avail))

        ds_id, ver_id, _ = golden_datasets.create_dataset_with_benchmark_profile(
            "Local Benchmark DS",
            "Sentiment and intent annotation",
            "Test DS",
            "curator",
            benchmark_category="Sentiment and intent annotation",
            provenance_type="human_reviewed",
        )
        golden_datasets.add_example(
            ver_id,
            "ex-1",
            "Order cancelled; issue refund.",
            {"intent": "Billing"},
            "refund mention",
            "Clear refund request",
            "human_reviewed",
            "Curated Hinglish billing benchmark case",
            "curator",
            reviewer_approved_by="lead",
        )
        golden_datasets.approve_version(ver_id, "lead")

        run_id = benchmarking.create_run(ver_id, "ollama", "llama3.2:3b", "curator")
        # First call fails, second succeeds on retry_failed_case.
        attempts = {"n": 0}

        def flaky_transport(method, url, payload, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ollama_provider.OllamaError("timeout", "Cold timeout")
            return 200, {
                "model": "llama3.2:3b",
                "prompt_eval_count": 20,
                "eval_count": 8,
                "message": {"content": "Billing"},
            }

        adapter = ollama_provider.OllamaBenchmarkProvider(transport=flaky_transport)
        first = benchmarking.execute_run(run_id, provider=adapter)
        self.assertEqual(first["status"], "failed")

        case_id = benchmarking.run_cases(run_id)[0]["id"]
        benchmarking.retry_failed_case(case_id, provider=adapter)
        report = benchmarking.run_report(run_id)
        latest = benchmarking._latest_response(case_id)
        self.assertEqual(report["summary"]["completed"], 1, latest)
        self.assertEqual(latest["provider_id"], "ollama")
        self.assertEqual(latest["model_name"], "llama3.2:3b")
        self.assertEqual(latest["response_text"], "Billing")

    def test_ai_assist_isolation_human_workflow_and_provenance(self):
        gid, eid = self._seed_example()

        def mock_runner(prompt, **kwargs):
            target_schema = kwargs.get("schema_name")
            if target_schema == "aitel_annotation_suggestion":
                payload = {
                    "suggested_primary_label": "Billing",
                    "suggested_error_categories": ["code-switching error"],
                    "confidence": 0.91,
                    "rationale": "AI_DRAFT_RATIONALE_DO_NOT_LEAK_TO_BLIND",
                }
            elif target_schema == "aitel_language_quality_suggestion":
                payload = {
                    "suggested_corrected_text": "Mera refund abhi tak process nahi hua hai, kripya check karein.",
                    "suggested_issues": ["Code-switching error"],
                    "suggested_severity": "Minor",
                    "rationale": "Minor politeness adjustment.",
                }
            else:
                payload = {
                    "summary": "Deterministic rule flagged missing label.",
                    "recommended_human_action": "Ask annotator to supply a valid label.",
                    "possible_error_categories": ["missing_label"],
                    "rationale": "Empty primary_label field.",
                }
            return {
                "model": kwargs.get("model") or "llama3.2:3b",
                "parsed_json": payload,
                "usage": {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
                "latency_ms": 145,
                "parameters": {"num_ctx": kwargs["num_ctx"], "num_predict": kwargs["num_predict"]},
            }

        # 1. Generate annotation suggestion & verify provenance + human/IAA/metric isolation.
        ann_sugg = ai_assist.suggest_annotation_draft(eid, "curator", provider_id="ollama", guideline_id=gid, runner=mock_runner)
        self.assertEqual(ann_sugg["provider_id"], "ollama")
        self.assertEqual(ann_sugg["deployment_scope"], "local")
        self.assertEqual(ann_sugg["prompt_version"], ai_assist.PROMPT_VERSIONS["quality_example"])
        self.assertTrue(len(ann_sugg["prompt_hash"]) == 64)
        self.assertEqual(ann_sugg["latency_ms"], 145)
        self.assertEqual(ann_sugg["suggestion"]["suggested_error_categories"], ["code_switching_error"])
        self.assertEqual(ann_sugg["advisory_label"], "AI Suggestion — Requires Human Verification")

        # Batch limit > 5 rejected.
        with self.assertRaises(ValueError):
            ai_assist.suggest_annotation_batch([eid, 9991, 9992, 9993, 9994, 9995], "curator", runner=mock_runner)

        # AI suggestion must NEVER create a human annotation, affect IAA, or enter human QA metrics.
        self.assertEqual(quality_studio.annotation_history(eid), [])
        self.assertEqual(quality_studio.agreement_report()["paired_examples"], 0)
        self.assertEqual(human_qa.human_qa_metrics()["total_annotations_submitted"], 0)

        # Human reviews suggestion as draft; still must NOT create human annotation automatically.
        marked = ai_assist.mark_suggestion_status(ann_sugg["id"], "used_as_draft", "Reviewer A")
        self.assertEqual(marked["status"], "used_as_draft")
        self.assertEqual(quality_studio.annotation_history(eid), [])

        # Human explicitly submits 1st annotation; blind 2nd reviewer must NOT see peer label or AI draft leakage.
        quality_studio.save_annotation(eid, "Reviewer A", "Billing", {}, "Human verified", "refund", False, [], gid, "complete")
        blind = human_qa.get_blind_review_context(eid, "Reviewer B")
        self.assertTrue(blind["blind_mode"])
        self.assertNotIn("AI_DRAFT_RATIONALE", str(blind))

        # 2. Language quality suggestion must NOT add rows to language_reviews.
        lang_sugg = ai_assist.suggest_language_quality(
            "Please check my refund status.",
            "Mera refund status check karo.",
            language_studio.DIRECTIONS[2],
            language_studio.STYLES[2],
            "curator",
            provider_id="ollama",
            runner=mock_runner,
        )
        self.assertEqual(lang_sugg["provider_id"], "ollama")
        self.assertEqual(language_studio.history(), [])

        # 3. Single-record Dataset QA explanation preserves deterministic finding untouched.
        ds = dataset_qa.import_dataset(
            "input_text,language\n\"Hello नमस्ते\",Hindi\n".encode("utf-8"),
            "qa_sample.csv",
            "curator",
            dataset_name="AI Explain DS",
        )
        dataset_qa.run_dataset_qa(ds["dataset_id"])
        finding = dataset_qa.list_qa_findings(dataset_id=ds["dataset_id"])[0]
        exp = ai_assist.explain_dataset_qa_finding(finding["id"], "curator", provider_id="ollama", runner=mock_runner)
        self.assertEqual(exp["target_type"], "dataset_qa_finding")
        self.assertEqual(dataset_qa.list_qa_findings(dataset_id=ds["dataset_id"])[0]["review_status"], finding["review_status"])

        # Synthetic demo isolation preserved.
        quality_studio.import_demo_dataset()
        self.assertEqual(human_qa.human_qa_metrics()["total_annotations_submitted"], 1)

    def test_parallel_ai_regression_and_streamlit_ui_renders(self):
        # Parallel AI Playground & Automated Evaluation remain functional when Ollama is offline.
        with patch.object(parallel_provider, "run", return_value={
            "request_id": "req-par-35",
            "provider": "parallel.ai",
            "model": "parallel",
            "response_text": json.dumps({"claims": [{"text": "Earth orbits the Sun.", "category": "Scientific fact", "section": "Body", "objectively_verifiable": True}]}),
            "citations": [{"title": "NASA", "url": "https://www.nasa.gov"}],
            "metadata": {"id": "req-par-35", "status": "completed"},
            "usage": {"total_tokens": 25},
            "status": "completed",
        }):
            saved_id = parallel_lab.save("Does Earth orbit the Sun?", "low", parallel_provider.run("Does Earth orbit the Sun?", "low"))
            eval_id = automated_evaluation.start_evaluation(saved_id, max_claims=1)
            self.assertGreater(eval_id, 0)

        self._seed_example()
        offline_health = {
            "available": False,
            "base_url": "http://localhost:11434",
            "selected_model": "llama3.2:3b",
            "model_installed": False,
            "models": [],
            "error_type": "connection_error",
            "error_message": "Ollama offline in test.",
        }
        online_health = {
            "available": True,
            "base_url": "http://localhost:11434",
            "selected_model": "llama3.2:3b",
            "model_installed": True,
            "models": [{"name": "llama3.2:3b", "parameter_size": "3.2B", "quantization": "Q4_K_M"}],
            "error_type": None,
            "error_message": None,
        }

        for health_payload in (offline_health, online_health):
            with patch.object(ollama_provider, "health_check", return_value=health_payload):
                at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
                at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Settings & Providers"]).run()
                self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
                at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Annotation Quality Studio"]).run()
                self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
                at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Hindi-English Quality Studio"]).run()
                self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])


if __name__ == "__main__":
    unittest.main()
