import json
import tempfile
import unittest
from pathlib import Path
from aitel import db
from aitel.validation import validate_json_schema

class CoreWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.original_path=db.DB_PATH
        self.tmpdir=tempfile.TemporaryDirectory()
        db.DB_PATH=Path(self.tmpdir.name)/'workspace.db'
        db.init_db()
    def tearDown(self):
        db.DB_PATH=self.original_path
        self.tmpdir.cleanup()
    def test_task_create_and_complete(self):
        tid=db.execute("INSERT INTO tasks(prompt,task_type,language,annotator) VALUES(?,?,?,?)",("नमस्ते","Sentiment","Hindi","reviewer"))
        db.execute("UPDATE tasks SET label=?,status=? WHERE id=?",("positive","Complete",tid))
        row=db.rows("SELECT * FROM tasks WHERE id=?",(tid,))[0]
        self.assertEqual((row['label'],row['status']),('positive','Complete'))
    def test_preference_record_export_shape(self):
        db.execute("INSERT INTO preferences(prompt,response_a,response_b,winner,rationale) VALUES(?,?,?,?,?)",("p","better","worse","A","accurate"))
        row=db.rows("SELECT * FROM preferences ORDER BY id DESC LIMIT 1")[0]
        payload={"prompt":row['prompt'],"chosen":row['response_a'] if row['winner']=='A' else row['response_b'],"rejected":row['response_b'] if row['winner']=='A' else row['response_a']}
        self.assertEqual(json.loads(json.dumps(payload))['chosen'],'better')
        self.assertEqual(payload['rejected'],'worse')
    def test_json_schema_valid_and_invalid(self):
        schema='{"type":"object","required":["x"],"properties":{"x":{"type":"integer"}}}'
        self.assertEqual(validate_json_schema('{"x":2}',schema),[])
        self.assertTrue(validate_json_schema('{"x":"2"}',schema))
    def test_invalid_json_reported(self):
        self.assertIn('Invalid JSON instance',validate_json_schema('{oops}', '{}')[0])

if __name__=='__main__': unittest.main()
