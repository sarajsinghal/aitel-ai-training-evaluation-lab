import csv,io,json,tempfile,unittest
from pathlib import Path
from aitel import db,quality_studio as qs,golden_datasets as gd,calibration,training_ops,quality_control as qc,error_analysis,operations_dashboard
from aitel import video_lab

class Phase4Tests(unittest.TestCase):
    def setUp(self):
        self.old=db.DB_PATH;self.tmp=tempfile.TemporaryDirectory();db.DB_PATH=Path(self.tmp.name)/"ops.db";db.init_db();video_lab.init_video_db()
    def tearDown(self):db.DB_PATH=self.old;self.tmp.cleanup()

    def add(self,version,key,label,*,provenance="human_reviewed",reviewer="independent reviewer",details="Reviewed from source record."):
        return gd.add_example(version,key,f"Input {key}",{"label":label},"Evidence from the record.",f"Reference explanation for {label}.",provenance,details,"dataset curator",reviewer)

    def test_golden_dataset_provenance_approval_version_snapshots_and_diff(self):
        did=gd.create_dataset("Support references","Customer support evaluation","Synthetic and reviewed support outcomes.","curator",guideline_text="Follow the task rubric.",label_schema={"labels":["resolved","not_resolved"]})
        v1=gd.version_detail(gd.versions(did)[0]["id"])["id"]
        old=self.add(v1,"old","not_resolved",reviewer="");shared=self.add(v1,"shared","resolved")
        # Human-reviewed examples need an explicit reviewer approval before production approval.
        with self.assertRaisesRegex(ValueError,"reviewer approval"):
            gd.approve_version(v1,"approver")
        gd.update_example(v1,old,input_text="Input old",reference_label={"label":"not_resolved"},evidence="Evidence",explanation="Reason",provenance_type="human_reviewed",provenance_details="ticket-42",actor="curator",reviewer_approved_by="reviewer A")
        gd.update_example(v1,shared,input_text="Input shared",reference_label={"label":"resolved"},evidence="Evidence",explanation="Reason",provenance_type="human_reviewed",provenance_details="ticket-43",actor="curator",reviewer_approved_by="reviewer A")
        self.assertEqual(gd.approve_version(v1,"approver"),"approved")
        v2=gd.create_version(did,"Second","Changed one label, added and removed one example.","Revised guidelines.","curator")
        snapshots=gd.version_detail(v2)["examples"]
        shared2=next(x for x in snapshots if x["example_key"]=="shared");old2=next(x for x in snapshots if x["example_key"]=="old")
        gd.update_example(v2,shared2["id"],input_text="Input shared",reference_label={"label":"not_resolved"},evidence="Updated source",explanation="Updated decision",provenance_type="human_reviewed",provenance_details="ticket-43",actor="curator",reviewer_approved_by="reviewer A")
        gd.remove_example(v2,old2["id"],"curator")
        added=self.add(v2,"new","resolved")
        diff=gd.compare_versions(v1,v2)
        self.assertEqual(diff["added"],["new"]);self.assertEqual(diff["removed"],["old"])
        self.assertEqual(diff["changed"][0]["example_key"],"shared");self.assertTrue(diff["guideline_changed"])
        self.assertEqual(gd.approve_version(v2,"approver"),"approved")
        self.assertEqual(gd.version_detail(v1)["status"],"approved")
        self.assertIn('"version": 2',gd.export_version_jsonl(v2))
        exported=next(csv.DictReader(io.StringIO(gd.export_version_csv(v2))))
        self.assertEqual(exported["dataset_name"],"Support references")
        gd.archive_dataset(did,"admin")
        self.assertEqual(gd.version_detail(v1)["status"],"approved")

    def test_synthetic_portfolio_import_is_demo_approved_only_and_idempotent(self):
        result=gd.import_synthetic_portfolio()
        self.assertEqual(result["examples_added"],28)
        self.assertTrue(all(x["status"]=="approved_demo" for x in result["datasets"]))
        self.assertEqual(gd.import_synthetic_portfolio()["examples_added"],0)
        self.assertEqual(db.rows("SELECT COUNT(*) n FROM golden_version_examples WHERE provenance_type='synthetic_demo'")[0]["n"],28)
        self.assertEqual(db.rows("SELECT COUNT(*) n FROM quality_annotations")[0]["n"],0)
        for dataset in gd.list_datasets():self.assertEqual(dataset["status"],"approved_demo")
        with self.assertRaisesRegex(ValueError,"approved dataset version"):
            calibration.start_attempt("practice reviewer",result["datasets"][0]["version_id"]+1000)

    def test_blinded_calibration_scores_attempts_and_pins_version(self):
        did=gd.create_dataset("Calibration labels","Safety classification","Reviewed policy labels.","curator")
        v1=gd.versions(did)[0]["id"];self.add(v1,"c1","allow");self.add(v1,"c2","block")
        gd.approve_version(v1,"approver")
        evaluator_id=training_ops.register_evaluator("Calibrator")
        aid=calibration.start_attempt("Calibrator",v1)
        pre=calibration.attempt(aid)
        self.assertEqual(pre["status"],"in_progress")
        self.assertTrue(all("reference_label" not in x and "evidence" not in x for x in pre["examples"]))
        with self.assertRaisesRegex(ValueError,"remain hidden"):
            calibration.attempt(aid,show_feedback=True)
        answers={x["response_id"]:{"answer":"allow" if i==0 else "allow","notes":"My rationale"} for i,x in enumerate(pre["examples"])}
        result=calibration.submit(aid,answers)
        self.assertEqual(result["dataset_version"],1);self.assertEqual(result["score"]["correct_count"],1);self.assertEqual(result["score"]["total_count"],2)
        post=calibration.attempt(aid,show_feedback=True,record_review=True)
        self.assertEqual(post["status"],"reviewed");self.assertTrue(any("reference_label" in x for x in post["examples"]))
        report=training_ops.performance_report(evaluator_id)
        self.assertEqual(report["quality"]["reference_accuracy"],0.5)
        self.assertIn("Fewer than 10",report["warnings"][0])
        v2=gd.create_version(did,"Calibration v2","Added one example.","Revised.","curator")
        self.add(v2,"c3","allow");gd.approve_version(v2,"approver")
        self.assertEqual(calibration.history(evaluator_id)[0]["version_id"],v1)
        demo=gd.create_dataset("Demo labels","Sentiment and intent annotation","Synthetic examples.","curator")
        demo_v=gd.versions(demo)[0]["id"];self.add(demo_v,"d1","yes",provenance="synthetic_demo",reviewer="",details="demo source")
        gd.approve_version(demo_v,"approver");demo_attempt=calibration.start_attempt("Calibrator",demo_v)
        state=calibration.attempt(demo_attempt)
        calibration.submit(demo_attempt,{state["examples"][0]["response_id"]:{"answer":"yes"}})
        self.assertTrue(calibration.history(evaluator_id)[0]["score"]["demo_only"])
        self.assertEqual(training_ops.performance_report(evaluator_id)["quality"]["reference_total"],2)

    def test_assignments_complete_from_existing_annotation_save_and_feedback(self):
        example=qs.create_example("A shared real example.","Intent classification","English","author")
        assignment=training_ops.assign("Reviewer X","quality_example",example,"coordinator")
        self.assertEqual(training_ops.assignments()[0]["status"],"pending")
        qs.save_annotation(example,"Reviewer X","Billing",{},"note","Words are evidence.",False,[])
        profile=next(x for x in training_ops.evaluator_list() if x["evaluator_key"]=="reviewer x")
        report=training_ops.performance_report(profile["id"])
        self.assertEqual(report["productivity"]["completed_assignments"],1)
        self.assertEqual(report["productivity"]["total_saved_activity_records"],1)
        self.assertIsNone(report["quality"]["reference_accuracy"])
        self.assertIsNone(report["quality"]["peer_agreement"])
        training_ops.add_feedback("Reviewer X","Good evidence; double-check label boundaries.","lead","coaching",assignment)
        self.assertEqual(len(training_ops.feedback_history(profile["id"])),1)

    def test_qc_queue_correction_approval_audit_and_error_analysis(self):
        example=qs.create_example("A claim needs a better evidence trail.","Text classification","English","author")
        first=qs.save_annotation(example,"Reviewer A","Topic A",{},"","",False,["unsupported factual claim"])
        result=qc.run_checks("qa lead")
        self.assertGreater(result["active_flags"],0)
        flags=qc.queue();missing=next(x for x in flags if x["source_module"]=="quality_annotation" and x["source_record_id"]==first and x["code"]=="missing_evidence")
        qc.take_action(missing["id"],"qa lead","request_correction","Please add evidence.",assign_to="Reviewer A")
        corrected=qs.save_annotation(example,"Reviewer A","Topic A",{},"Corrected note","The example explicitly states the topic.",False,[])
        self.assertNotEqual(first,corrected)
        qc.run_checks("qa lead")
        self.assertEqual(next(x for x in qc.queue() if x["id"]==missing["id"])["status"],"correction_requested")
        qc.take_action(missing["id"],"qa lead","approve_correction","Correction reviewed and accepted.")
        self.assertFalse(any(x["id"]==missing["id"] for x in qc.queue()))
        actions=qc.inspect(missing["id"])["actions"]
        self.assertEqual([x["action"] for x in actions], ["request_correction","approve_correction"])
        errors=error_analysis.report()
        self.assertTrue(any(x["error_category"]=="Unsupported claims" and x["source_record_id"]==first for x in errors["events"]))
        self.assertIn("error_category",next(csv.DictReader(io.StringIO(error_analysis.export_csv()))))

    def test_operations_dashboard_uses_saved_data_and_integrity(self):
        d=gd.create_dataset("Empty draft","Preference evaluation","Draft.","curator")
        summary=operations_dashboard.summary()
        self.assertEqual(summary["golden_datasets"]["total"],1)
        self.assertEqual(summary["golden_datasets"]["approved_production"],0)
        self.assertEqual(summary["annotation_operations"]["real_examples"],0)
        self.assertEqual(summary["quality_control"]["active_flags"],0)
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0],"ok")
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(),[])
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0],11)
        with self.assertRaises(Exception):db.safe_select("SELECT * FROM golden_version_examples")

if __name__=="__main__":unittest.main()
