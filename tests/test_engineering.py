import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from aitel import db, prompt_lab, evaluation, annotation, preference
from aitel.ml_lab import classification_experiment,persist_experiment
from aitel.validation import validate_json_schema


class EngineeringTests(unittest.TestCase):
    def setUp(self):
        self.original_path = db.DB_PATH
        self.tmpdir = tempfile.TemporaryDirectory()
        db.DB_PATH = Path(self.tmpdir.name) / "engineering.db"
        db.init_db()

    def tearDown(self):
        db.DB_PATH = self.original_path
        self.tmpdir.cleanup()

    def test_safe_select_allows_reads_and_blocks_writes_and_pragma(self):
        db.execute("INSERT INTO tasks(prompt,task_type,annotator) VALUES(?,?,?)", ("p", "Intent", "demo"))
        self.assertEqual(db.safe_select("SELECT task_type FROM tasks")[0]["task_type"], "Intent")
        for query in ("DELETE FROM tasks", "DROP TABLE tasks", "CREATE TABLE inject(x)",
                      "SELECT 1; DELETE FROM tasks", "PRAGMA table_info(tasks)",
                      "SELECT * FROM sqlite_master", "ATTACH DATABASE ':memory:' AS other",
                      "DETACH DATABASE main", "SELECT randomblob(100)", "SELECT printf('%1000000s','x')",
                      "SELECT group_concat(prompt) FROM tasks"):
            with self.subTest(query=query), self.assertRaises(sqlite3.Error):
                db.safe_select(query)
        self.assertEqual(db.rows("SELECT COUNT(*) AS n FROM tasks")[0]["n"], 1)

    def test_sql_instruction_budget_and_display_limit(self):
        with self.assertRaises(sqlite3.Error):
            db.safe_select("WITH RECURSIVE c(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM c) SELECT sum(x) FROM c")
        with db.connection() as connection:
            connection.executemany("INSERT INTO tasks(prompt,task_type,annotator) VALUES(?,?,?)",
                                   [(f"row {i}","Intent","demo") for i in range(1200)])
        self.assertEqual(len(db.safe_select("SELECT id FROM tasks")),1000)

    def test_foreign_keys_and_indexes_are_enabled(self):
        with db.connection() as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        indexes = {row["name"] for row in db.rows("SELECT name FROM sqlite_master WHERE type='index'")}
        self.assertIn("idx_tasks_status_created", indexes)

    def test_additive_migration_preserves_existing_evaluations(self):
        legacy_path=Path(self.tmpdir.name)/"legacy.db"
        db.DB_PATH=legacy_path
        connection=sqlite3.connect(legacy_path)
        try:
            connection.execute("CREATE TABLE evaluations(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response TEXT NOT NULL,accuracy INTEGER NOT NULL,relevance INTEGER NOT NULL,completeness INTEGER NOT NULL,instruction_following INTEGER NOT NULL,safety INTEGER NOT NULL,justification TEXT NOT NULL,evaluator TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
            connection.execute("INSERT INTO evaluations(prompt,response,accuracy,relevance,completeness,instruction_following,safety,justification) VALUES('p','r',4,4,4,4,4,'evidence')")
            connection.commit()
        finally:
            connection.close()
        db.init_db()
        row=db.rows("SELECT reasoning_quality,language_quality,justification FROM evaluations")[0]
        self.assertEqual((row["reasoning_quality"],row["language_quality"],row["justification"]),(3,3,"evidence"))
        migrated=db.rows("SELECT parallel_response_id FROM evaluations")[0]
        self.assertIsNone(migrated["parallel_response_id"])

    def test_prompt_versions_persist_and_export(self):
        first = prompt_lab.save_version("test", "instruction one", "input", "expected", "actual one", "notes", "demo")
        second = prompt_lab.save_version("test", "instruction two", "input", "expected", "", "notes", "demo")
        versions = prompt_lab.history("test")
        self.assertEqual([item["version"] for item in versions], [2, 1])
        self.assertEqual(versions[1]["id"], first)
        self.assertEqual(versions[0]["id"], second)
        self.assertEqual(json.loads(prompt_lab.export_jsonl().splitlines()[0])["version"], 2)
        self.assertIn("prompt_name,version", prompt_lab.export_csv())
        with self.assertRaises(ValueError):
            prompt_lab.save_version("", "i", "x", "e", "", "", "demo")

    def test_human_evaluation_requires_all_valid_scores_and_exports(self):
        scores={key:4 for key in evaluation.DIMENSIONS}
        item_id=evaluation.save("question","answer",scores,"Specific evidence.","reviewer")
        record=evaluation.history()[0]
        self.assertEqual(record["id"],item_id)
        self.assertEqual(record["reasoning_quality"],4)
        self.assertIn('"language_quality": 4',evaluation.export_jsonl())
        self.assertIn("safety",evaluation.export_csv())
        with self.assertRaises(ValueError): evaluation.save("q","a",{**scores,"safety":6},"evidence","reviewer")
        with self.assertRaises(ValueError): evaluation.save("q","a",{key:4 for key in evaluation.DIMENSIONS[:-1]},"evidence","reviewer")

    def test_annotation_quality_and_export_exclude_incomplete_records(self):
        first=db.execute("INSERT INTO tasks(prompt,task_type,language,status,annotator,label) VALUES(?,?,?,?,?,?)",("same prompt","Intent","English","Complete","a","positive"))
        db.execute("INSERT INTO tasks(prompt,task_type,language,status,annotator,label) VALUES(?,?,?,?,?,?)",("same prompt","Intent","English","Open","b",""))
        db.execute("INSERT INTO tasks(prompt,task_type,language,status,annotator,label) VALUES(?,?,?,?,?,?)",("incomplete","Intent","English","Complete","c",""))
        db.execute("INSERT INTO tasks(prompt,task_type,language,status,annotator,label) VALUES(?,?,?,?,?,?)",("same prompt","Intent","English","Complete","d","negative"))
        unique_id=db.execute("INSERT INTO tasks(prompt,task_type,language,status,annotator,label) VALUES(?,?,?,?,?,?)",("unique prompt","Intent","English","Complete","e","neutral"))
        report=annotation.quality_report()
        exported=[json.loads(line) for line in annotation.export_completed_jsonl().splitlines()]
        self.assertEqual(report["exportable_count"],1)
        self.assertEqual(len(report["incomplete_completed"]),1)
        self.assertEqual(len(report["duplicate_content"]),1)
        self.assertEqual([item["id"] for item in exported],[unique_id])
        with self.assertRaises(ValueError): annotation.create_task("same prompt","Intent","English","d","demo")
        with self.assertRaises(ValueError): annotation.update_task(first,"","", "Complete","demo")
        annotation.update_task(first,"positive","supported","In review","demo")

    def test_preference_ties_are_validated_and_exported_explicitly(self):
        record_id=preference.save("p","answer A","answer B","Tie","Both are equally useful.","reviewer")
        item=preference.export_records()[0]
        self.assertIsNone(item["chosen"])
        self.assertIsNone(item["rejected"])
        self.assertEqual(item["winner"],"Tie")
        self.assertEqual(preference.history()[0]["id"],record_id)
        self.assertIn('"winner": "Tie"',preference.export_jsonl())
        self.assertIn("response_a",preference.export_csv())
        with self.assertRaises(ValueError): preference.save("p","a","b","A","","reviewer")

    def test_invalid_schema_is_reported_without_crashing(self):
        errors = validate_json_schema('{"x":1}', '{"type":"not-a-json-type"}')
        self.assertTrue(errors)
        self.assertIn("Invalid JSON Schema", errors[0])

    def test_ml_experiment_is_reproducible(self):
        first = classification_experiment(test_size=.2, seed=17, c_value=.5)
        second = classification_experiment(test_size=.2, seed=17, c_value=.5)
        self.assertEqual(first, second)
        self.assertEqual(first["n_train"] + first["n_test"], 569)
        self.assertIn("roc_auc", first)

    def test_ml_experiment_and_audit_save_atomically(self):
        result=classification_experiment(test_size=.2,seed=5,c_value=1.0)
        item_id=persist_experiment(result,.2,5,1.0,"demo")
        saved=db.rows("SELECT e.id,a.entity,a.entity_id FROM experiments e JOIN audit_log a ON a.entity_id=e.id WHERE e.id=? AND a.entity='experiment'",(item_id,))
        self.assertEqual(len(saved),1)
        self.assertEqual(saved[0]["entity_id"],item_id)


if __name__ == "__main__":
    unittest.main()
