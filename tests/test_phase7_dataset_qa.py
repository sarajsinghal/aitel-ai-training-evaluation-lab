"""Phase 2 tests: CSV/JSONL dataset import/export, management, Hindi-English deterministic QA, and UI."""
from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from aitel import (
    dataset_qa,
    db,
    language_studio as ls,
    quality_studio as qs,
    video_lab,
    workspace_pages,
)

ROOT = Path(__file__).resolve().parent.parent
BACKUP_V7_DB = (
    ROOT.parent
    / "work"
    / "aitel_v2.1.0_pre_phase2_backup_20261218_212113"
    / "aitel.db"
)


class Phase2DatasetQATests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase2.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def test_v7_backup_copy_migration_to_v8_is_additive_and_idempotent(self):
        if not BACKUP_V7_DB.exists():
            self.skipTest("Pre-Phase-2 v7 backup database is not present at expected sibling path.")
        copy_db = Path(self.tmp.name) / "v7_copy.db"
        shutil.copy2(BACKUP_V7_DB, copy_db)

        before = sqlite3.connect(f"file:{copy_db}?mode=ro", uri=True)
        try:
            self.assertEqual(before.execute("PRAGMA user_version").fetchone()[0], 7)
            before_golden = before.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0]
        finally:
            before.close()

        db.DB_PATH = copy_db
        db.init_db()
        db.init_db()
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 16)
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(c.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0], before_golden)
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"dataset_imports", "dataset_qa_findings"}.issubset(tables))

        self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM dataset_imports")[0]["n"], 0)
        self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM dataset_qa_findings")[0]["n"], 0)

    def test_csv_utf8_bom_mapping_unicode_preservation_and_search(self):
        csv_text = (
            "utterance,lang,reviewer,gold_label,structured,notes,errors\n"
            "\"Kal meeting hai, please notes share kar dena.\",Hinglish,rev-a,Hindi-English mixed,\"{\"\"switches\"\": [\"\"meeting\"\", \"\"notes\"\"]}\",Natural Hinglish,code_switching_error\n"
            "\"कृपया मेरा पता बदल दीजिए।\",Hindi,rev-b,Hindi only,{},Devanagari request,\n"
        )
        bom_bytes = b"\xef\xbb\xbf" + csv_text.encode("utf-8")
        preview = dataset_qa.preview_import(
            bom_bytes,
            "hinglish_bom.csv",
            default_task_type="Hindi-English code-switching",
            default_language="Hinglish",
        )
        self.assertEqual(preview["encoding"], "utf-8-sig")
        self.assertEqual(preview["total_rows"], 2)
        self.assertEqual(preview["valid_rows"], 2)
        self.assertEqual(preview["invalid_rows"], 0)
        self.assertEqual(preview["rows"][0]["script_profile"], "latin_script")
        self.assertEqual(preview["rows"][1]["script_profile"], "devanagari_script")

        result = dataset_qa.import_dataset(
            bom_bytes,
            "hinglish_bom.csv",
            "curator",
            dataset_name="Hindi-English Batch BOM",
            description="Mixed Hinglish and Devanagari corpus.",
            language_scope="Hindi-English",
            task_type="Hindi-English code-switching",
            source_name="corpus_bom.csv",
            metadata={"batch": "2026-Q4"},
        )
        self.assertEqual(result["imported_examples"], 2)
        self.assertEqual(result["imported_annotations"], 2)
        self.assertEqual(result["import_status"], "imported")

        # Duplicate SHA-256 file import blocked
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            dataset_qa.import_dataset(
                bom_bytes,
                "hinglish_bom.csv",
                "curator",
                dataset_id=result["dataset_id"],
            )

        found = dataset_qa.search_datasets(query="Batch BOM", language_scope="Hindi-English", import_status="imported")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["metadata"], {"batch": "2026-Q4"})
        self.assertEqual(found[0]["example_count"], 2)

        detail = dataset_qa.get_dataset(result["dataset_id"])
        self.assertEqual(len(detail["imports"]), 1)
        recs = dataset_qa.dataset_records(result["dataset_id"])
        self.assertTrue(any("कृपया मेरा पता बदल दीजिए।" in r["input_text"] for r in recs))

    def test_jsonl_validation_errors_duplicates_and_rollback_safety(self):
        jsonl_text = "\n".join([
            json.dumps({"input_text": "मैंने file save कर दी है।", "language": "Hindi-English mixed", "annotator": "rev-1", "primary_label": "Mixed"}, ensure_ascii=False),
            "{not valid json",
            json.dumps([1, 2, 3]),
            json.dumps({"input_text": "", "language": "Hindi"}),
            json.dumps({"input_text": "Valid row with bad lang", "language": "Klingon"}),
            json.dumps({"input_text": "मैंने file save कर दी है।", "language": "Hindi-English mixed"}, ensure_ascii=False),
        ])
        preview = dataset_qa.preview_import(jsonl_text.encode("utf-8"), "mixed.jsonl")
        self.assertEqual(preview["total_rows"], 6)
        self.assertEqual(preview["valid_rows"], 1)
        self.assertEqual(preview["invalid_rows"], 4)
        self.assertEqual(preview["duplicate_rows"], 1)
        rule_codes = {e["rule_code"] for e in preview["errors"]}
        self.assertTrue({"malformed_jsonl", "jsonl_non_object", "missing_required_field", "invalid_language_identifier"}.issubset(rule_codes))

        # Blocked by default when invalid rows exist -> zero DB writes (rollback / clean state)
        with self.assertRaisesRegex(ValueError, "4 invalid row"):
            dataset_qa.import_dataset(jsonl_text.encode("utf-8"), "mixed.jsonl", "curator", dataset_name="Should Not Exist")
        self.assertEqual(len(qs.list_datasets()), 0)
        self.assertEqual(len(qs.examples()), 0)

        # Partial import explicitly allowed -> imports valid row and records invalid count
        partial = dataset_qa.import_dataset(
            jsonl_text.encode("utf-8"),
            "mixed.jsonl",
            "curator",
            dataset_name="Partial JSONL Dataset",
            allow_partial=True,
            skip_duplicates=True,
        )
        self.assertEqual(partial["import_status"], "partial")
        self.assertEqual(partial["validation_status"], "warnings")
        self.assertEqual(partial["imported_examples"], 1)
        self.assertEqual(partial["skipped_duplicates"], 1)
        self.assertEqual(partial["invalid_rows"], 4)

        # Rollback when skip_duplicates=False hits duplicate row after valid row
        dup_jsonl = "\n".join([
            json.dumps({"input_text": "Unique sentence one.", "language": "English"}),
            json.dumps({"input_text": "Unique sentence one.", "language": "English"}),
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate detected"):
            dataset_qa.import_dataset(
                dup_jsonl.encode("utf-8"),
                "dup.jsonl",
                "curator",
                dataset_name="Rollback Check Dataset",
                skip_duplicates=False,
            )
        self.assertFalse(any(d["name"] == "Rollback Check Dataset" for d in qs.list_datasets()))

        # Invalid UTF-8 rejected cleanly
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            dataset_qa.parse_dataset_bytes(b"\xff\xfe\x00\x00", "bad.csv")

    def test_deterministic_qa_rules_and_hindi_english_script_checks(self):
        schema = {"type": "object", "required": ["switches"], "properties": {"switches": {"type": "array"}}}
        guide = qs.create_guideline(
            "Strict Hinglish Guide",
            "Hindi-English code-switching",
            "Hinglish",
            "Label mixed utterances.",
            {"Hindi-English mixed": "Mixed clauses", "Hindi only": "Single language"},
            [],
            "lead",
            label_schema=schema,
            validation_mode="advisory",
        )
        ds_id = qs.create_dataset("QA Rule Suite", "Hindi-English code-switching", "lead", guideline_id=guide)

        # 1. Romanized Hindi labeled 'Hindi' -> flagged for human review, NOT reclassified as English
        ex_roman = qs.create_example("Kal meeting hai yaar", "Hindi-English code-switching", "Hindi", "lead", dataset_id=ds_id)
        # 2. English labeled with Devanagari
        ex_eng_dev = qs.create_example("Please send दस्तावेज़ now", "Hindi-English code-switching", "English", "lead", dataset_id=ds_id)
        # 3. Unexpected Unicode + repeated word + empty segment + placeholder
        ex_bad_uni = qs.create_example("Hello hello\ufffd\n\nworld ???", "Hindi-English code-switching", "Hinglish", "lead", dataset_id=ds_id)
        # 4. Duplicate pair + guideline mismatch + schema mismatch + ambiguity without notes
        ex_dup1 = qs.create_example("Duplicate Hinglish sentence", "Hindi-English code-switching", "Hinglish", "lead", dataset_id=ds_id)
        ex_dup2 = qs.create_example("Duplicate Hinglish sentence", "Hindi-English code-switching", "Hinglish", "lead", dataset_id=ds_id)
        qs.save_annotation(ex_dup1, "rev-1", "Unlisted label", {"switches": "bad-type"}, "", "Evidence", True, [], guide)
        # 5. Direct SQL malformed annotation format & unsupported error category & invalid language
        with db.connection() as c:
            c.execute("INSERT INTO quality_examples(example_key,input_text,task_type,language,is_demo,dataset_id,created_by) VALUES(?,?,?,?,0,?,?)", ("bad-lang-key", "   ", "Hindi-English code-switching", "Martian", ds_id, "lead"))
            c.execute("INSERT INTO quality_annotations(example_id,annotator,version,primary_label,labels_json,error_categories_json,status) VALUES(?,?,?,?,?,?,?)", (ex_dup2, "rev-2", 1, " ", "{bad-json", '["made_up_error"]', "complete"))

        # 6. Language review checks: missing severe correction + contradiction + identical translation
        ls.save(
            "Hindi to English",
            "Formal Hindi",
            "कृपया दस्तावेज़ भेजें।",
            "कृपया दस्तावेज़ भेजें।",
            "",
            {k: 2 for k in ls.DIMENSIONS},
            [],
            {"translation_accuracy": "Source copied verbatim."},
            "Untranslated candidate.",
            "lang-rev-1",
            metadata={"severity": "None (style difference only)"},
            dataset_id=ds_id,
            example_id=ex_dup1,
        )
        ls.save(
            "English to Hindi",
            "Formal Hindi",
            "Please confirm tomorrow.",
            "Confirm tomorrow.",
            "",
            {k: 2 for k in ls.DIMENSIONS},
            ["Incorrect translation"],
            {"translation_accuracy": "Critical error."},
            "Missing correction.",
            "lang-rev-2",
            metadata={"severity": "Critical (meaning change)"},
            dataset_id=ds_id,
        )

        qa_res = dataset_qa.run_dataset_qa(ds_id, actor="qa-engine")
        self.assertGreater(qa_res["active_findings"], 0)
        findings = dataset_qa.list_qa_findings(dataset_id=ds_id)
        rules = {f["rule_code"] for f in findings}
        self.assertTrue(
            {
                "script_language_review_needed",
                "unexpected_unicode_character",
                "repeated_or_malformed_segment",
                "empty_or_whitespace_segment",
                "duplicate_record",
                "guideline_label_mismatch",
                "guideline_schema_mismatch",
                "missing_ambiguity_notes",
                "missing_required_field",
                "invalid_language_identifier",
                "empty_annotation_label",
                "invalid_annotation_format",
                "unsupported_error_category",
                "inconsistent_language_review",
                "missing_severe_correction",
            }.issubset(rules)
        )

        # Romanized Hindi example must remain 'Hindi' (never auto-relabeled) and original text untouched
        roman_row = next(x for x in qs.examples(dataset_id=ds_id) if x["id"] == ex_roman)
        self.assertEqual(roman_row["language"], "Hindi")
        bad_uni_row = next(x for x in qs.examples(dataset_id=ds_id) if x["id"] == ex_bad_uni)
        self.assertIn("\ufffd", bad_uni_row["input_text"])

        # Finding status workflow
        first_id = findings[0]["id"]
        dataset_qa.update_finding_status(first_id, "acknowledged", "qa-lead")
        self.assertEqual(next(f for f in dataset_qa.list_qa_findings(dataset_id=ds_id) if f["id"] == first_id)["review_status"], "acknowledged")

    def test_exports_csv_formula_safety_and_demo_isolation(self):
        # Synthetic demo dataset + real dataset with formula-like text
        qs.import_demo_dataset()
        demo_ds = qs.create_dataset("Demo QA Set", "Hindi-English code-switching", "lead", provenance_type="synthetic_demo", is_demo=True)
        qs.create_example("=1+1", "Hindi-English code-switching", "Hinglish", "lead", dataset_id=demo_ds)
        dataset_qa.run_dataset_qa(demo_ds, actor="qa-bot", include_demo=True)

        csv_payload = "input_text,language,annotator,primary_label\n\"=CMD()\",Hinglish,rev-1,\"+Positive\"\n\"नमस्ते दुनिया\",Hindi,rev-1,Greeting\n\"Unannotated check ???\",Hinglish,,\n"
        imp = dataset_qa.import_dataset(
            csv_payload.encode("utf-8"),
            "export_test.csv",
            "curator",
            dataset_name="Export Safety Dataset",
            language_scope="Hindi-English",
        )
        ds_id = imp["dataset_id"]

        # Demo findings excluded by default
        real_findings = dataset_qa.list_qa_findings(include_demo=False)
        self.assertTrue(all(f["dataset_id"] != demo_ds for f in real_findings))

        # Dataset CSV/JSONL exports preserve Unicode & neutralize formulas in CSV only
        ds_csv_rows = list(csv.DictReader(io.StringIO(dataset_qa.export_dataset_csv(ds_id))))
        self.assertEqual(len(ds_csv_rows), 3)
        formula_row = next(r for r in ds_csv_rows if "CMD" in r["input_text"])
        self.assertTrue(formula_row["input_text"].startswith("'="))
        self.assertTrue(formula_row["latest_label"].startswith("'+"))
        self.assertTrue(any(r["input_text"] == "नमस्ते दुनिया" for r in ds_csv_rows))

        ds_jsonl_rows = [json.loads(line) for line in dataset_qa.export_dataset_jsonl(ds_id).splitlines()]
        self.assertTrue(any(r["input_text"] == "=CMD()" for r in ds_jsonl_rows))

        meta_json = json.loads(dataset_qa.export_dataset_metadata_json(ds_id))
        self.assertEqual(meta_json["name"], "Export Safety Dataset")
        meta_csv = next(csv.DictReader(io.StringIO(dataset_qa.export_dataset_metadata_csv(ds_id))))
        self.assertEqual(meta_csv["import_count"], "1")

        tax_json = json.loads(dataset_qa.export_error_taxonomy_json())
        self.assertEqual(len(tax_json["canonical_categories"]), 10)
        tax_csv = list(csv.DictReader(io.StringIO(dataset_qa.export_error_taxonomy_csv())))
        self.assertEqual(len(tax_csv), 10)

        status_csv = list(csv.DictReader(io.StringIO(dataset_qa.export_annotation_status_csv(dataset_id=ds_id))))
        self.assertEqual(len(status_csv), 3)
        qa_csv = list(csv.DictReader(io.StringIO(dataset_qa.export_qa_findings_csv(dataset_id=ds_id))))
        self.assertGreaterEqual(len(qa_csv), 1)

    def test_annotation_quality_studio_ui_renders_dataset_and_qa_tabs(self):
        csv_bytes = "input_text,language,annotator,primary_label\n\"Kal milte hain\",Hinglish,rev-a,Greeting\n".encode("utf-8")
        dataset_qa.import_dataset(csv_bytes, "ui_sample.csv", "curator", dataset_name="UI Dataset")

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Annotation Quality Studio"]).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        tab_labels = [t.label for t in at.tabs]
        self.assertEqual(
            tab_labels,
            ["Examples & annotations", "Guidelines", "Agreement & adjudication", "Dataset import", "Dataset library & QA"],
        )


if __name__ == "__main__":
    unittest.main()
