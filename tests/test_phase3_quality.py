import csv,io,json,tempfile,unittest
from pathlib import Path
from aitel import db,quality_studio as qs,language_studio as ls,support_eval as se

class Phase3Tests(unittest.TestCase):
    def setUp(self):
        self.old=db.DB_PATH; self.tmp=tempfile.TemporaryDirectory(); db.DB_PATH=Path(self.tmp.name)/"phase3.db"; db.init_db()
    def tearDown(self): db.DB_PATH=self.old; self.tmp.cleanup()

    def annotate(self,eid,who,label,guide=None):
        return qs.save_annotation(eid,who,label,{"intent":label},"short note","Words in the example support the label.",False,[],guide)

    def test_phase3_schema_is_additive_and_initialization_is_repeatable(self):
        task=db.execute("INSERT INTO tasks(prompt,task_type,language,annotator,label,status) VALUES(?,?,?,?,?,?)",("legacy sample","Intent","English","old reviewer","billing","Complete"))
        db.init_db(); db.init_db()
        row=db.rows("SELECT prompt,label FROM tasks WHERE id=?",(task,))[0]
        self.assertEqual(row,{"prompt":"legacy sample","label":"billing"})
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0],11)
            tables={x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"quality_examples","annotation_guidelines","annotation_datasets","annotation_qa_reviews","annotation_review_assignments","ai_assistant_suggestions","dataset_imports","dataset_qa_findings","quality_annotations","quality_adjudications","language_reviews","support_evaluations"}.issubset(tables))
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(),[])
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0],"ok")

    def test_demo_portfolio_import_is_idempotent_and_excluded_from_agreement(self):
        first=qs.import_demo_dataset(); second=qs.import_demo_dataset()
        self.assertEqual(first,{"added":32,"total":32}); self.assertEqual(second,{"added":0,"total":32})
        data=json.loads(qs.export_demo_dataset())
        self.assertTrue(data["synthetic"]); self.assertEqual(len(data["examples"]),32)
        self.assertTrue(all(len(x["annotator_decisions"])==2 and "adjudicated_result" in x for x in data["examples"]))
        report=qs.agreement_report()
        self.assertEqual(report["paired_examples"],0); self.assertIsNone(report["exact_agreement"])
        self.assertTrue(report["demo_annotations_excluded"])
        self.assertEqual(len(qs.examples("Response quality classification")),4)
        self.assertEqual(qs.dashboard()["demo_examples"],32)
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(),[])
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0],"ok")

    def test_versioned_guidelines_independent_annotations_correction_and_kappa(self):
        guide1=qs.create_guideline("Intent labels","Intent classification","English","Choose the actionable user goal.",{"Billing":"Payment or invoice","Account":"Account change"},[{"input":"Reset password","label":"Account"}],"trainer")
        guide2=qs.create_guideline("Intent labels","Intent classification","English","Version 2: choose the explicit action.",{"Billing":"Payment","Account":"Account change"},[],"trainer")
        self.assertEqual([x["version"] for x in qs.guideline_history("Intent classification")],[2,1])
        ex1=qs.create_example("Please reset my password.","Intent classification","English","author")
        ex2=qs.create_example("Where is my invoice?","Intent classification","English","author")
        a1=self.annotate(ex1,"reviewer A","Account recovery",guide1); b1=self.annotate(ex1,"reviewer B","Account recovery",guide2)
        a2=self.annotate(ex2,"reviewer A","Billing",guide2); b2=self.annotate(ex2,"reviewer B","Billing",guide2)
        corrected=self.annotate(ex2,"reviewer A","Billing inquiry",guide2)
        history=qs.annotation_history(ex2)
        a_versions=[x for x in history if x["annotator"]=="reviewer A"]
        self.assertEqual([x["version"] for x in a_versions],[2,1])
        self.assertEqual(a_versions[0]["correction_of"],a2)
        report=qs.agreement_report()
        self.assertEqual(report["paired_examples"],1)
        self.assertEqual(report["disagreement_count"],1)
        self.assertEqual(report["exact_agreement"],0.0)
        self.assertIsNone(report["cohen_kappa"])
        self.assertEqual(len(report["disagreements"]),1)
        self.assertEqual(report["category_agreement"]["Intent classification"]["n"],1)
        self.assertEqual(report["mixed_guideline_examples"],1)
        self.assertEqual(report["by_guideline_version"][str(guide2)]["version"],2)
        adjudication=qs.adjudicate(ex2,a_versions[0]["id"],b2,"lead","Billing inquiry",{"intent":"billing"},"The user asks for invoice location.")
        self.assertEqual(qs.adjudication_history()[0]["id"],adjudication)
        self.assertEqual(qs.dashboard()["adjudication_count"],1)
        self.assertEqual(qs.dashboard()["adjudication_outcomes"]["matched_annotator_a"],1)
        self.assertIn('"correction_of"',qs.export_annotations_jsonl())
        csvrows=list(csv.DictReader(io.StringIO(qs.export_annotations_csv())))
        self.assertEqual(len(csvrows),5)

    def test_small_or_degenerate_kappa_and_invalid_annotation_inputs(self):
        ex=qs.create_example("one","Text classification","English","author")
        ex2=qs.create_example("two","Text classification","English","author")
        guide=qs.create_guideline("Text labels","Text classification","English","Use the same labels.",{"same":"Same"},[],"trainer")
        self.annotate(ex,"a","same",guide); self.annotate(ex,"b","same",guide)
        self.annotate(ex2,"a","same",guide); self.annotate(ex2,"b","same",guide)
        report=qs.agreement_report()
        self.assertIsNone(report["cohen_kappa"])
        self.assertIn("expected agreement is 1",report["kappa_unavailable_reason"])
        with self.assertRaises(ValueError): qs.save_annotation(ex,"c","",{},"","",False,[])
        with self.assertRaises(ValueError): qs.create_example(" ","Intent classification","English","author")

    def test_agreement_is_grouped_by_guideline_and_flags_unlinked_reviews(self):
        g1=qs.create_guideline("Versioned labels","Text classification","English","Guide one.",{"A":"A"},[],"trainer")
        g2=qs.create_guideline("Versioned labels","Text classification","English","Guide two.",{"A":"A"},[],"trainer")
        first=qs.create_example("first","Text classification","English","author")
        second=qs.create_example("second","Text classification","English","author")
        unlinked=qs.create_example("unlinked","Text classification","English","author")
        self.annotate(first,"a","A",g1);self.annotate(first,"b","A",g1)
        self.annotate(second,"a","A",g2);self.annotate(second,"b","A",g2)
        self.annotate(unlinked,"a","A");self.annotate(unlinked,"b","A")
        report=qs.agreement_report()
        self.assertEqual(report["guideline_version_count"],2)
        self.assertEqual(report["paired_examples"],2)
        self.assertIsNone(report["exact_agreement"])
        self.assertIn(str(g1),report["by_guideline_version"])
        self.assertIn(str(g2),report["by_guideline_version"])
        self.assertEqual(report["unlinked_guideline_annotations"],2)
        self.assertEqual(report["unlinked_guideline_examples"],1)

    def test_language_review_validation_history_and_csv(self):
        scores={x:4 for x in ls.DIMENSIONS}; evidence={x:"Observed in the candidate wording." for x in ls.DIMENSIONS}
        rid=ls.save("Hindi to English","Formal Hindi","कृपया दस्तावेज़ भेजें।","Please send the document.","Please send the document, please.",scores,["Register/tone shift"],evidence,"The request is clear and polite.","reviewer")
        item=ls.history()[0]
        self.assertEqual(item["id"],rid); self.assertEqual(item["scores"],scores)
        self.assertEqual(ls.summary()["review_count"],1)
        self.assertEqual(ls.summary()["issue_counts"]["Register/tone shift"],1)
        self.assertIn("source_text",next(csv.DictReader(io.StringIO(ls.export_csv()))))
        with self.assertRaisesRegex(ValueError,"ten language criteria"):
            ls.save("Hindi to English","Hinglish","x","y","",{"grammar":3},[],{"grammar":"x"},"rationale","reviewer")

    def test_support_evaluation_requires_demo_case_and_evidence_for_each_score(self):
        qs.import_demo_dataset()
        cases=[x for x in qs.examples("Response quality classification") if json.loads(x["input_text"]).get("ai_response")]
        self.assertEqual(len(cases),4)
        scores={x:4 for x in se.DIMENSIONS}; evidence={x:"Specific response wording." for x in se.DIMENSIONS}
        rid=se.save(cases[0]["id"],scores,evidence,"The steps are clear and no guarantee is invented.","reviewer")
        report=se.report(rid)
        self.assertIn("Synthetic anonymized",report["limitations"])
        self.assertEqual(se.summary()["evaluation_count"],1)
        evidence[se.DIMENSIONS[-1]]=""
        with self.assertRaisesRegex(ValueError,"each of the nine criteria"):
            se.save(cases[0]["id"],scores,evidence,"Rationale","reviewer")
        real=qs.create_example("not a support conversation","Response quality classification","English","author")
        with self.assertRaisesRegex(ValueError,"anonymized support"):
            se.save(real,scores,{x:"e" for x in se.DIMENSIONS},"r","reviewer")
        self.assertIn("example_key",next(csv.DictReader(io.StringIO(se.export_csv()))))

    def test_language_review_extended_metadata_unweighted_score_and_csv_safety(self):
        scores={x:4 for x in ls.DIMENSIONS}
        scores["meaning_preservation"]=5
        scores["grammar"]=3
        meta={
            "task_config":{"task_type":"Translation","intended_audience":"Conversational / peer","domain":"Product / UI"},
            "corrections":{"preferred_translation":"Please upload the file tomorrow.","corrected_transcript":"Kal file upload kar dena.","reviewer_comments":"Valid Hinglish register."},
            "extra_scores":{"terminology":5,"formatting":4},
            "dimension_details":{"meaning_preservation":{"explanation":"Accurate core meaning.","error_category":"None","comment":"Clear."}},
            "severity":"None (style difference only)",
            "quality_controls":[ls.QUALITY_CONTROL_FLAGS[0],ls.QUALITY_CONTROL_FLAGS[2]],
        }
        rid=ls.save("Hindi-English mixed-language","Hinglish","=SUM(A1)","Kal file upload kar dena, please.","",scores,["Dialect/style preference only"],{},"Acceptable Hinglish register; no meaning loss.","reviewer-hi",metadata=meta)
        item=ls.history()[0]
        self.assertEqual(item["id"],rid)
        self.assertEqual(item["corrected_text"],"Please upload the file tomorrow.")
        self.assertEqual(item["overall_score"],4.0)
        self.assertEqual(item["extra_scores"],{"terminology":5,"formatting":4})
        self.assertEqual(item["severity"],"None (style difference only)")
        self.assertEqual(len(item["quality_controls"]),2)
        self.assertEqual(ls.summary()["overall_mean"],4.0)
        csv_text=ls.export_csv()
        first_row=next(csv.DictReader(io.StringIO(csv_text)))
        self.assertTrue(first_row["source_text"].startswith("'"))
        with self.assertRaisesRegex(ValueError,"severity classification"):
            ls.save("Hindi to English","Formal Hindi","a","b","",scores,[],{"grammar":"x"},"r","u",metadata={"severity":"Invalid"})

    def test_reviewer_quality_summary_and_example_workflow_status_exclude_demo(self):
        qs.import_demo_dataset()
        guide=qs.create_guideline("Sentiment Rules","Sentiment annotation","English","Label explicit sentiment.",{"positive":"Good","negative":"Bad"},[],"lead")
        ex=qs.create_example("Fast delivery, clear instructions.","Sentiment annotation","English","author")
        st0=qs.example_workflow_status(ex)
        self.assertEqual(st0["agreement_state"],"insufficient_reviews")
        a1=qs.save_annotation(ex,"rev-one","positive",{},"","Fast delivery",False,[],guide)
        self.assertEqual(qs.example_workflow_status(ex)["distinct_completed_annotators"],1)
        b1=qs.save_annotation(ex,"rev-two","negative",{},"","Ambiguous",False,["label-boundary confusion"],guide)
        st2=qs.example_workflow_status(ex)
        self.assertEqual(st2["agreement_state"],"disagreement")
        self.assertFalse(st2["adjudicated"])
        qs.adjudicate(ex,a1,b1,"lead-adj","positive",{},"Clear favorable phrasing.")
        self.assertTrue(qs.example_workflow_status(ex)["adjudicated"])
        summary={r["reviewer"]:r for r in qs.reviewer_quality_summary()}
        self.assertEqual(set(summary.keys()),{"rev-one","rev-two"})
        self.assertEqual(summary["rev-one"]["agreement_rate"],0.0)
        self.assertEqual(summary["rev-one"]["disagreement_rate"],1.0)
        self.assertEqual(summary["rev-one"]["adjudications"],1)

if __name__=="__main__": unittest.main()
