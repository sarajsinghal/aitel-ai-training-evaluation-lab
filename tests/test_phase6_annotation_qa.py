"""Phase 1 tests: SQLite v7 migration, canonical taxonomy, datasets, QA reviews, and validation hardening."""
from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from aitel import (
    db,
    error_analysis,
    language_studio as ls,
    quality_control as qc,
    quality_studio as qs,
    taxonomy,
    training_ops,
    video_lab,
)

BACKUP_V6_DB = (
    Path(__file__).resolve().parent.parent.parent
    / "work"
    / "aitel_v2.1.0_pre_phase1_backup_20261218_210016"
    / "aitel.db"
)


class Phase1AnnotationQATests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.tmp = tempfile.TemporaryDirectory()
        db.DB_PATH = Path(self.tmp.name) / "phase1_qa.db"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        self.tmp.cleanup()

    def test_v6_backup_copy_migration_is_additive_and_idempotent(self):
        if not BACKUP_V6_DB.exists():
            self.skipTest("Pre-Phase-1 v6 backup database is not present at expected sibling path.")
        copy_db = Path(self.tmp.name) / "v6_copy.db"
        shutil.copy2(BACKUP_V6_DB, copy_db)

        before_conn = sqlite3.connect(f"file:{copy_db}?mode=ro", uri=True)
        try:
            self.assertEqual(before_conn.execute("PRAGMA user_version").fetchone()[0], 6)
            before_datasets = before_conn.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0]
            before_audit = before_conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
            before_parallel = before_conn.execute("SELECT COUNT(*) FROM parallel_responses").fetchone()[0]
        finally:
            before_conn.close()

        db.DB_PATH = copy_db
        db.init_db()
        db.init_db()

        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 11)
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(c.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0], before_datasets)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0], before_audit)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM parallel_responses").fetchone()[0], before_parallel)
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"annotation_datasets", "annotation_qa_reviews"}.issubset(tables))

        self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM annotation_datasets")[0]["n"], 0)
        self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM annotation_qa_reviews")[0]["n"], 0)
        with self.assertRaises(sqlite3.Error):
            db.safe_select("SELECT * FROM golden_version_examples")

    def test_canonical_taxonomy_and_legacy_mappings_in_error_analysis(self):
        for code in taxonomy.CANONICAL_ERROR_CODES:
            self.assertEqual(taxonomy.normalize_error_category(code), code)
            mapped = taxonomy.map_to_error_analysis_type(code)
            self.assertIn(mapped, error_analysis.ERROR_TYPES)
            self.assertNotEqual(mapped, "Other")

        for tag in qs.ERROR_CATEGORIES:
            norm = taxonomy.normalize_error_category(tag)
            self.assertTrue(norm in taxonomy.CANONICAL_ERROR_CODES or norm == "other")
            mapped = taxonomy.map_to_error_analysis_type(tag)
            self.assertIn(mapped, error_analysis.ERROR_TYPES)

        for issue in ls.ISSUES:
            norm = taxonomy.normalize_error_category(issue)
            self.assertTrue(norm in taxonomy.CANONICAL_ERROR_CODES or norm == "other")
            mapped = taxonomy.map_to_error_analysis_type(issue)
            self.assertIn(mapped, error_analysis.ERROR_TYPES)
            if issue != "Other":
                self.assertNotEqual(mapped, "Other", f"Language issue {issue!r} should not fall back to Other")

        ds_id = qs.create_dataset("Hinglish Batch 1", "Hindi-English code-switching", "lead")
        ex_id = qs.create_example(
            "Kal meeting reschedule kar do, please.",
            "Hindi-English code-switching",
            "Hinglish",
            "lead",
            dataset_id=ds_id,
        )
        ann_id = qs.save_annotation(
            ex_id,
            "annotator-1",
            "Hindi-English mixed",
            {"switches": ["meeting", "reschedule", "please"]},
            "Code-switch check.",
            "Hindi matrix with English verbs/nouns.",
            False,
            ["code_switching_error", "formatting_inconsistency"],
        )
        ls.save(
            "Hindi-English mixed-language",
            "Hinglish",
            "कल मीटिंग 3 बजे होगी।",
            "Kal meeting 3 baje cancel hogi.",
            "Kal meeting 3 baje hogi.",
            {k: 3 for k in ls.DIMENSIONS},
            ["Terminology mismatch", "Formatting/punctuation", "Dialect/style preference only"],
            {"meaning_preservation": "Cancel inverted meaning."},
            "Meaning distortion and formatting issue.",
            "lang-annotator",
            metadata={
                "severity": "Critical (meaning change)",
                "dimension_details": {
                    "meaning_preservation": {
                        "explanation": "Inverted confirmation vs cancellation.",
                        "error_category": "Meaning omission/addition",
                        "comment": "Critical fix required.",
                    }
                },
            },
            dataset_id=ds_id,
            example_id=ex_id,
        )
        qs.submit_qa_review(
            "quality_annotation",
            ann_id,
            "qa-lead",
            "correction_required",
            error_categories=["guideline_violation"],
            severity="major",
            comments="Clarify switch span boundaries.",
        )

        report = error_analysis.report()
        self.assertGreaterEqual(report["event_count"], 7)
        self.assertIn("critical", report["by_severity"])
        self.assertIn("Formatting inconsistency", report["by_category"])
        self.assertIn("Guideline violation", report["by_category"])
        self.assertEqual(report["by_dataset"].get("Hinglish Batch 1", 0), 6)
        self.assertIn("code_switching_error", report["by_canonical_code"])

    def test_guideline_label_and_schema_validation_advisory_vs_strict(self):
        schema = {
            "type": "object",
            "required": ["switches"],
            "properties": {"switches": {"type": "array", "items": {"type": "string"}}},
        }
        with self.assertRaisesRegex(ValueError, "Invalid guideline JSON Schema"):
            qs.create_guideline("Bad", "Hindi-English code-switching", "Hinglish", "Rules", {"A": "Desc"}, [], "lead", label_schema={"type": "invalid-type"})

        adv_guide = qs.create_guideline(
            "Advisory CS Guide",
            "Hindi-English code-switching",
            "Hinglish",
            "Label mixed utterances.",
            {"Hindi-English mixed": "Mixed clauses", "Hindi only": "Single language"},
            [],
            "lead",
            label_schema=schema,
            validation_mode="advisory",
        )
        strict_guide = qs.create_guideline(
            "Strict CS Guide",
            "Hindi-English code-switching",
            "Hinglish",
            "Strict label and schema enforcement.",
            {"Hindi-English mixed": "Mixed clauses", "Hindi only": "Single language"},
            [],
            "lead",
            label_schema=schema,
            validation_mode="strict",
        )
        ex = qs.create_example("Bhai file send कर दो।", "Hindi-English code-switching", "Hinglish", "lead")

        # Advisory saves mismatched label & schema, then flags via validate & QC checks.
        adv_ann = qs.save_annotation(ex, "rev-adv", "Unknown label", {"switches": "not-a-list"}, "", "Evidence", False, [], adv_guide)
        diag = qs.validate_annotation_against_guideline("Unknown label", {"switches": "not-a-list"}, qs.guideline_history()[0])
        self.assertFalse(diag["valid"])
        qc.run_checks("qa-bot")
        codes = {f["code"] for f in qc.queue() if f["source_module"] == "quality_annotation" and f["source_record_id"] == adv_ann}
        self.assertTrue({"guideline_label_mismatch", "guideline_schema_mismatch"}.issubset(codes))

        # Strict rejects invalid label or invalid JSON schema without writing.
        with self.assertRaisesRegex(ValueError, "not defined in the selected guideline"):
            qs.save_annotation(ex, "rev-strict", "Bad Label", {"switches": ["file"]}, "", "Evidence", False, [], strict_guide)
        with self.assertRaisesRegex(ValueError, "JSON Schema validation"):
            qs.save_annotation(ex, "rev-strict", "Hindi-English mixed", {"switches": "not-a-list"}, "", "Evidence", False, [], strict_guide)
        ok_id = qs.save_annotation(ex, "rev-strict", "Hindi-English mixed", {"switches": ["file", "send"]}, "", "Valid spans.", False, [], strict_guide)
        self.assertGreater(ok_id, 0)

    def test_qa_lifecycle_language_versioning_self_review_and_identity_guards(self):
        ds_id = qs.create_dataset("Hindi QA Dataset", "Translation quality", "lead", language_scope="Hindi to English")
        with self.assertRaisesRegex(ValueError, "already exists"):
            qs.create_dataset("  hindi qa dataset ", "Translation quality", "lead")

        ex = qs.create_example("कृपया रसीद संभालकर रखें।", "Translation quality", "Hindi to English", "lead", dataset_id=ds_id)

        # Case-insensitive normalized identity creates v2 instead of duplicate v1.
        a1 = qs.save_annotation(ex, "Alice", "Please keep the receipt.", {}, "v1", "Explicit request.", False, [])
        a2 = qs.save_annotation(ex, "  alice  ", "Please keep the receipt safely.", {}, "v2", "Preserves tone.", False, [])
        hist = [x for x in qs.annotation_history(ex) if x["annotator"].casefold() == "alice"]
        self.assertEqual([x["version"] for x in hist], [2, 1])
        self.assertEqual(hist[0]["correction_of"], a1)

        # Direct SQL duplicate version with different case is blocked by DB trigger.
        with self.assertRaises(sqlite3.IntegrityError):
            with db.connection() as c:
                c.execute(
                    "INSERT INTO quality_annotations(example_id,annotator,version,primary_label,status) VALUES(?,?,?,?,?)",
                    (ex, "ALICE", 2, "Duplicate attempt", "complete"),
                )

        # Self-review blocked at service and DB levels.
        with self.assertRaisesRegex(ValueError, "Self-review"):
            qs.submit_qa_review("quality_annotation", a2, " alice ", "approved")
        with self.assertRaises(sqlite3.IntegrityError):
            with db.connection() as c:
                c.execute(
                    "INSERT INTO annotation_qa_reviews(target_type,target_id,qa_reviewer,decision,reviewer_comments) VALUES(?,?,?,?,?)",
                    ("quality_annotation", a2, "ALICE", "approved", "Bypass attempt"),
                )

        # Reject/correction_required -> resubmitted -> approved lifecycle.
        with self.assertRaisesRegex(ValueError, "comments are required"):
            qs.submit_qa_review("quality_annotation", a2, "QA Lead", "rejected")
        qs.submit_qa_review("quality_annotation", a2, "QA Lead", "correction_required", error_categories=["translation_error"], severity="minor", comments="Add register note.")
        self.assertEqual(qs.annotation_history(ex)[0]["qa_status"], "correction_required")

        a3 = qs.save_annotation(ex, "Alice", "Please keep the receipt safely.", {}, "Added register note", "Polite Hindi imperative.", False, [])
        self.assertEqual(next(x for x in qs.annotation_history(ex) if x["id"] == a3)["qa_status"], "resubmitted")
        qs.submit_qa_review("quality_annotation", a3, "QA Lead", "approved", comments="Verified.")
        self.assertEqual(next(x for x in qs.annotation_history(ex) if x["id"] == a3)["qa_status"], "approved")

        # Self-adjudication blocked at service and DB levels.
        b1 = qs.save_annotation(ex, "Bob", "Keep the receipt.", {}, "", "Literal.", False, [])
        with self.assertRaisesRegex(ValueError, "own annotation"):
            qs.adjudicate(ex, a3, b1, "  bob ", "Please keep the receipt safely.", {}, "Cannot self-adjudicate.")
        with self.assertRaises(sqlite3.IntegrityError):
            with db.connection() as c:
                c.execute(
                    "INSERT INTO quality_adjudications(example_id,annotation_a_id,annotation_b_id,adjudicator,final_label,rationale) VALUES(?,?,?,?,?,?)",
                    (ex, a3, b1, "alice", "Final", "Bypass attempt"),
                )
        adj_id = qs.adjudicate(
            ex,
            a3,
            b1,
            "Adjudicator One",
            "Please keep the receipt safely.",
            {},
            "Preserves polite register.",
            error_attribution={"Bob": ["translation_error"]},
        )
        self.assertEqual(qs.adjudication_history()[0]["id"], adj_id)
        self.assertEqual(qs.adjudication_history()[0]["error_attribution"], {"Bob": ["translation_error"]})

        # Language review versioning, QA review, and QC checks.
        lr1 = ls.save(
            "Hindi to English",
            "Formal Hindi",
            "कृपया दस्तावेज़ भेजें।",
            "Send doc.",
            "",
            {k: 2 for k in ls.DIMENSIONS},
            [],
            {"register_tone": "Too abrupt."},
            "Needs formal register and correction.",
            "Lang Rev",
            metadata={"severity": "Major"},
            dataset_id=ds_id,
            example_id=ex,
        )
        qc.run_checks("qa-bot")
        lr_codes = {f["code"] for f in qc.queue() if f["source_module"] == "language_review" and f["source_record_id"] == lr1}
        self.assertIn("missing_correction", lr_codes)

        with self.assertRaisesRegex(ValueError, "Self-review"):
            qs.submit_qa_review("language_review", lr1, " lang rev ", "approved")
        qs.submit_qa_review("language_review", lr1, "QA Lead", "rejected", error_categories=["translation_error"], severity="major", comments="Supply corrected translation.")
        lr2 = ls.save(
            "Hindi to English",
            "Formal Hindi",
            "कृपया दस्तावेज़ भेजें।",
            "Send doc.",
            "Please send the document.",
            {k: 4 for k in ls.DIMENSIONS},
            ["Register/tone shift"],
            {"register_tone": "Polite phrasing added."},
            "Updated with polite correction.",
            "Lang Rev",
            metadata={"severity": "Minor"},
            correction_of=lr1,
        )
        lr_hist = {x["id"]: x for x in ls.history()}
        self.assertEqual(lr_hist[lr2]["version"], 2)
        self.assertEqual(lr_hist[lr2]["correction_of"], lr1)
        self.assertEqual(lr_hist[lr2]["qa_status"], "resubmitted")
        qs.submit_qa_review("language_review", lr2, "QA Lead", "approved", comments="Looks good.")

        # Evaluator QA stats appear cleanly without breaking existing shape.
        profile = next(p for p in training_ops.discover_evaluators() if p["evaluator_key"] == "alice")
        perf = training_ops.performance_report(profile["id"])
        self.assertEqual(perf["quality"]["qa_status_counts"].get("approved"), 1)

    def test_demo_isolation_and_csv_formula_safety(self):
        qs.import_demo_dataset()
        demo_ex = qs.examples(include_demo=True)[0]["id"]
        qs.save_annotation(demo_ex, "demo-user", "=HYPERLINK(\"http://x\")", {}, "", "Demo note.", False, [])

        demo_ds = qs.create_dataset("Demo Lang Set", "Translation quality", "lead", provenance_type="synthetic_demo", is_demo=True)
        ls.save(
            "Hindi to English",
            "Hinglish",
            "=SUM(1,2)",
            "Candidate",
            "+Corrected",
            {k: 4 for k in ls.DIMENSIONS},
            ["Dialect/style preference only"],
            {"fluency": "Fine."},
            "Demo lang review.",
            "demo-lang",
            dataset_id=demo_ds,
        )

        summary = qs.qa_summary(include_demo=False)
        self.assertEqual(summary["annotation_total"], 0)
        self.assertEqual(summary["language_review_total"], 0)
        self.assertTrue(summary["demo_excluded"])
        self.assertEqual(qs.agreement_report()["paired_examples"], 0)

        ann_csv = next(csv.DictReader(io.StringIO(qs.export_annotations_csv())))
        self.assertTrue(ann_csv["primary_label"].startswith("'="))
        self.assertIn("qa_status", ann_csv)
        ann_jsonl = json.loads(qs.export_annotations_jsonl().splitlines()[0])
        self.assertTrue(ann_jsonl["primary_label"].startswith("="))

        lang_csv = next(csv.DictReader(io.StringIO(ls.export_csv())))
        self.assertTrue(lang_csv["source_text"].startswith("'="))
        self.assertTrue(lang_csv["corrected_text"].startswith("'+"))


if __name__ == "__main__":
    unittest.main()
