import csv,io,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aitel import db,golden_datasets,benchmarking,rag_evaluation,evaluation,error_analysis,calibration
from aitel import video_lab
from aitel.providers.base import ProviderFailure
from aitel.providers.benchmark_adapters import ManualImportAdapter,MockProvider,available_benchmark_providers
from aitel.providers import openai_provider


class Phase5Tests(unittest.TestCase):
    def setUp(self):
        self.old=db.DB_PATH;self.tmp=tempfile.TemporaryDirectory();db.DB_PATH=Path(self.tmp.name)/"phase5.db";db.init_db();video_lab.init_video_db()
    def tearDown(self):db.DB_PATH=self.old;self.tmp.cleanup()

    def dataset(self):
        did,_=benchmarking.create_dataset("Instruction benchmark","Curated cases for instruction testing.","Instruction Following","curator",guidelines="Follow the request.")
        version=golden_datasets.versions(did)[0]["id"]
        benchmarking.add_case(version,"CASE-1","Explain photosynthesis in exactly three sentences.",expected_behavior="Exactly three sentences.",difficulty="Easy",tags=["format"],rules=[{"type":"sentence_count_exact","value":3}],provenance="synthetic_demo",provenance_details="Authored synthetic test case.",actor="curator")
        benchmarking.add_case(version,"CASE-2","Name two colors.",expected_behavior="Provide two colors.",difficulty="Easy",tags=["simple"],provenance="synthetic_demo",provenance_details="Authored synthetic test case.",actor="curator")
        golden_datasets.approve_version(version,"curator")
        return did,version

    def test_benchmark_dataset_creation_is_atomic_and_duplicate_is_friendly(self):
        did,pid=benchmarking.create_dataset("Unique benchmark","A focused dataset.","Instruction Following","curator",guidelines="Follow instructions.")
        items=benchmarking.datasets(); created=next(x for x in items if x["dataset_id"]==did)
        self.assertEqual(created["profile_id"],pid)
        self.assertEqual(created["category"],"Instruction Following")
        with db.connection() as c:
            before=(c.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0],
                    c.execute("SELECT COUNT(*) FROM golden_dataset_versions").fetchone()[0],
                    c.execute("SELECT COUNT(*) FROM benchmark_profiles").fetchone()[0])
        with self.assertRaisesRegex(ValueError,'already exists.*Select its existing dataset'):
            benchmarking.create_dataset(" Unique benchmark ","Another dataset.","Instruction Following","curator")
        with db.connection() as c:
            after=(c.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0],
                   c.execute("SELECT COUNT(*) FROM golden_dataset_versions").fetchone()[0],
                   c.execute("SELECT COUNT(*) FROM benchmark_profiles").fetchone()[0])
        self.assertEqual(after,before)
        self.assertTrue(any(x["dataset_id"]==did and x["profile_id"]==pid for x in benchmarking.datasets()))

    def test_benchmark_profile_failure_rolls_back_dataset_version_and_audit(self):
        with db.connection() as c:
            c.execute("CREATE TRIGGER fail_benchmark_profile BEFORE INSERT ON benchmark_profiles BEGIN SELECT RAISE(ABORT,'profile write blocked'); END")
            before={table:c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("golden_datasets","golden_dataset_versions","benchmark_profiles","audit_log")}
        with self.assertRaisesRegex(Exception,"profile write blocked"):
            benchmarking.create_dataset("Must roll back","No partial rows.","Instruction Following","curator")
        with db.connection() as c:
            after={table:c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                   for table in before}
        self.assertEqual(after,before)

    def test_atomic_benchmark_dataset_validates_edges_before_writing(self):
        for args in [(" ","description","Instruction Following","curator"),
                     ("Name"," ","Instruction Following","curator"),
                     ("Name","description","unknown","curator"),
                     ("Name","description","Instruction Following","")]:
            with self.assertRaises(ValueError):benchmarking.create_dataset(*args)
        with self.assertRaisesRegex(ValueError,"provenance"):
            benchmarking.create_dataset("Name","description","Instruction Following","curator",provenance="unknown")
        self.assertEqual(benchmarking.datasets(),[])

    def _regression_runs(self,**run_options):
        _,version=self.dataset()
        baseline=benchmarking.create_run(version,"manual_import","baseline-model","operator",**run_options.get("baseline",{}))
        newer=benchmarking.create_run(version,"manual_import","new-model","operator",**run_options.get("new",{}))
        return baseline,newer

    def _mock_run_scores(self,score_maps,run_ids):
        def fake(run_id,method):
            result=score_maps[run_id]
            data={key:dict(value) for key,value in result.items()}
            for key in list(data):
                if key.startswith("__criterion__"):
                    continue
                for criterion,value in data[key].items():
                    data.setdefault("__criterion__"+criterion,{"n":[]})["n"].append(float(value))
            return data,{"categories":{"CASE-1":"Instruction Following","CASE-2":"Instruction Following"},"failures":[],"run":benchmarking._run(run_id)}
        return patch("aitel.benchmarking._scores_for_run",side_effect=fake)

    def test_regression_partial_and_complete_overlap_use_paired_case_scores(self):
        baseline,newer=self._regression_runs()
        partial={baseline:{"CASE-1":{"accuracy":4}},newer:{"CASE-1":{"accuracy":2},"CASE-2":{"accuracy":1}}}
        with self._mock_run_scores(partial,[baseline,newer]):
            result=benchmarking.regression_report(baseline,newer)
        self.assertEqual(result["classification"],"compared")
        self.assertEqual(result["matched_test_case_count"],1)
        self.assertEqual(result["items"][0]["matched_n"],1)
        self.assertEqual(result["items"][0]["baseline"],4)
        self.assertEqual(result["items"][0]["new"],2)
        self.assertEqual(result["newly_failing_test_ids"],["CASE-1"])
        unknown=next(x for x in result["case_results"] if x["test_id"]=="CASE-2")
        self.assertEqual(unknown["classification"],"unknown")
        self.assertEqual(result["unmatched_new_count"],1)

        complete={baseline:{"CASE-1":{"accuracy":4},"CASE-2":{"accuracy":3}},
                  newer:{"CASE-1":{"accuracy":4},"CASE-2":{"accuracy":4}}}
        with self._mock_run_scores(complete,[baseline,newer]):
            result=benchmarking.regression_report(baseline,newer)
        self.assertEqual(result["classification"],"compared")
        self.assertEqual(result["matched_test_case_count"],2)
        self.assertEqual(result["items"][0]["matched_n"],2)

    def test_regression_no_overlap_and_missing_scores_are_inconclusive(self):
        baseline,newer=self._regression_runs()
        no_overlap={baseline:{"CASE-1":{"accuracy":4}},newer:{"CASE-2":{"accuracy":4}}}
        with self._mock_run_scores(no_overlap,[baseline,newer]):
            result=benchmarking.regression_report(baseline,newer)
        self.assertEqual(result["classification"],"inconclusive")
        self.assertEqual(result["matched_test_case_count"],0)
        self.assertEqual(result["newly_failing_test_ids"],[])
        missing={baseline:{"CASE-1":{"accuracy":4}},newer:{"CASE-1":{}}}
        with self._mock_run_scores(missing,[baseline,newer]):
            result=benchmarking.regression_report(baseline,newer)
        self.assertEqual(result["classification"],"inconclusive")
        self.assertEqual(result["case_results"][0]["classification"],"unknown")
        self.assertEqual(result["newly_failing_test_ids"],[])

    def test_regression_incompatible_scales_prompts_versions_and_configs_stop(self):
        baseline,newer=self._regression_runs(baseline={"configuration":{"score_scale":"1-5_v1"}},new={"configuration":{"score_scale":"0-10_v1"}})
        maps={baseline:{"CASE-1":{"accuracy":4}},newer:{"CASE-1":{"accuracy":8}}}
        with self._mock_run_scores(maps,[baseline,newer]):
            result=benchmarking.regression_report(baseline,newer)
        self.assertEqual(result["classification"],"inconclusive")
        self.assertTrue(any("score scales" in x for x in result["warnings"]))
        self.assertEqual(result["items"],[])

        version=benchmarking._run(baseline)["version_id"]
        old_prompt=benchmarking.create_prompt_version("Regression prompt","Old","Use {prompt}.","curator",version)
        new_prompt=benchmarking.create_prompt_version("Regression prompt","New","Carefully: {prompt}.","curator",version)
        first=benchmarking.create_run(version,"manual_import","same","operator",prompt_version_id=old_prompt)
        second=benchmarking.create_run(version,"manual_import","same","operator",prompt_version_id=new_prompt)
        maps={first:{"CASE-1":{"accuracy":4}},second:{"CASE-1":{"accuracy":4}}}
        with self._mock_run_scores(maps,[first,second]):
            result=benchmarking.regression_report(first,second)
        self.assertEqual(result["classification"],"inconclusive")
        self.assertTrue(any("same prompt version" in x for x in result["warnings"]))

        other=benchmarking.create_run(version,"manual_import","other-model","operator",configuration={"evaluator_version":"changed"})
        same=benchmarking.create_run(version,"manual_import","same-model","operator",configuration={"evaluator_version":"stable"})
        maps={other:{"CASE-1":{"accuracy":4}},same:{"CASE-1":{"accuracy":4}}}
        with self._mock_run_scores(maps,[other,same]):
            result=benchmarking.regression_report(other,same)
        self.assertEqual(result["classification"],"inconclusive")
        self.assertTrue(any("evaluation configuration" in x for x in result["warnings"]))

        dataset_id=golden_datasets.version_detail(version)["dataset_id"]
        next_version=golden_datasets.create_version(dataset_id,"v2","New reference edition","Update examples","curator")
        golden_datasets.approve_version(next_version,"curator")
        old_version_run=benchmarking.create_run(version,"manual_import","model-old","operator")
        new_version_run=benchmarking.create_run(next_version,"manual_import","model-new","operator")
        maps={old_version_run:{"CASE-1":{"accuracy":4}},new_version_run:{"CASE-1":{"accuracy":4}}}
        with self._mock_run_scores(maps,[old_version_run,new_version_run]):
            result=benchmarking.regression_report(old_version_run,new_version_run)
        self.assertEqual(result["classification"],"inconclusive")
        self.assertTrue(any("same immutable dataset version" in x for x in result["warnings"]))

    def test_benchmark_report_uses_newest_valid_automated_evaluation_and_keeps_history(self):
        _,version=self.dataset();run=benchmarking.create_run(version,"manual_import","external-model","operator")
        case=benchmarking.run_cases(run)[0]
        benchmarking.import_manual_response(case["id"],provider_name="External",model="external-model",response="answer")
        def evaluation(score,status="completed"):
            return {"id":score,"status":status,"criteria":{"relevance":{"score":score}},"metrics":{"factual_accuracy_score":score}}
        history=[evaluation(3,"failed"),evaluation(5),evaluation(2)]  # history ordering is newest first
        with patch("aitel.benchmarking.response_evaluations",return_value={"human":[],"automated":history,"rule_based":[]}):
            report=benchmarking.run_report(run)
            scores,_=benchmarking._scores_for_run(run,"automated")
        self.assertEqual(len(report["cases"][0]["evaluations"]["automated"]),3)
        self.assertEqual(report["summary"]["evaluation_results_by_method"]["automated"]["by_criterion"]["accuracy"]["mean"],5)
        self.assertEqual(scores["CASE-1"]["accuracy"],5)
        self.assertIsNone(benchmarking._latest_valid_automated([evaluation(None,"failed")]))

    def test_additive_relationship_triggers_preserve_history_and_check_parents(self):
        _,version=self.dataset();run=benchmarking.create_run(version,"manual_import","model-a","operator")
        case=benchmarking.run_cases(run)[0]
        other_did,_=benchmarking.create_dataset("Other benchmark","Independent version.","Instruction Following","curator")
        other_version=golden_datasets.versions(other_did)[0]["id"]
        benchmarking.add_case(other_version,"OTHER-1","Another prompt.",expected_behavior="Answer.",provenance="synthetic_demo",provenance_details="Test fixture.",actor="curator")
        golden_datasets.approve_version(other_version,"curator")
        other_run=benchmarking.create_run(other_version,"manual_import","model-b","operator")
        other_case=benchmarking.run_cases(other_run)[0]
        with db.connection() as c:
            with self.assertRaisesRegex(Exception,"must belong to the run dataset version"):
                c.execute("INSERT INTO benchmark_run_cases(run_id,version_example_id,example_key,input_text,reference_label_json) VALUES(?,?,?,?,?)",
                    (run,other_case["version_example_id"],"CROSS-VERSION","x","null"))
            with self.assertRaisesRegex(Exception,"profile must belong"):
                c.execute("UPDATE benchmark_runs SET profile_id=? WHERE id=?",(benchmarking._run(other_run)["profile_id"],run))
        values=(case["input_text"],"answer",4,4,4,4,4,4,4,"Observed evidence.","reviewer",case["id"])
        db.execute("INSERT INTO evaluations(prompt,response,accuracy,relevance,completeness,instruction_following,reasoning_quality,language_quality,safety,justification,evaluator,benchmark_run_case_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",values)
        with db.connection() as c:
            with self.assertRaisesRegex(Exception,"case does not exist"):
                c.execute("INSERT INTO evaluations(prompt,response,accuracy,relevance,completeness,instruction_following,reasoning_quality,language_quality,safety,justification,evaluator,benchmark_run_case_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("p","r",3,3,3,3,3,3,3,"j","reviewer",999999))
            with self.assertRaisesRegex(Exception,"historical evaluations"):
                c.execute("DELETE FROM benchmark_run_cases WHERE id=?",(case["id"],))
        self.assertEqual(len(benchmarking.run_cases(run)),2)

    def test_calibration_response_trigger_enforces_attempt_dataset_version(self):
        def labeled_version(name,label):
            did=golden_datasets.create_dataset(name,"General LLM response evaluation","Reference labels.","curator")
            version=golden_datasets.versions(did)[0]["id"]
            golden_datasets.add_example(version,"CASE","Input",label,"Curated reference evidence.","Reference rationale.","human_reviewed","Reviewed fixture.","curator",reviewer_approved_by="reviewer")
            golden_datasets.approve_version(version,"reviewer")
            return version
        version_a=labeled_version("Calibration A","A");version_b=labeled_version("Calibration B","B")
        attempt=calibration.start_attempt("reviewer",version_a)
        example_b=golden_datasets.version_detail(version_b)["examples"][0]["id"]
        with db.connection() as c:
            with self.assertRaisesRegex(Exception,"must belong to the attempt dataset version"):
                c.execute("INSERT INTO calibration_responses(attempt_id,version_example_id) VALUES(?,?)",(attempt,example_b))
            self.assertEqual(c.execute("SELECT COUNT(*) FROM calibration_responses WHERE attempt_id=?",(attempt,)).fetchone()[0],1)

    def test_csv_exports_neutralize_formula_text_without_changing_records_or_jsonl(self):
        # The test creates a separate authored dataset with formula-like prompt/response text.
        did,_=benchmarking.create_dataset("Formula export test","CSV export test.","Instruction Following","curator")
        formula_version=golden_datasets.versions(did)[0]["id"]
        benchmarking.add_case(formula_version,"FORMULA-1","=1+1",expected_behavior="Text only.",provenance="synthetic_demo",provenance_details="Test fixture.",actor="curator")
        golden_datasets.approve_version(formula_version,"curator")
        run=benchmarking.create_run(formula_version,"manual_import","manual-model","operator")
        case=benchmarking.run_cases(run)[0]
        benchmarking.import_manual_response(case["id"],provider_name="Imported",model="manual-model",response="@SUM(A1:A2)")
        csv_row=next(csv.DictReader(io.StringIO(benchmarking.export_csv(run))))
        self.assertEqual(csv_row["prompt"],"'=1+1")
        self.assertEqual(csv_row["response"],"'@SUM(A1:A2)")
        self.assertIn('"=1+1"',benchmarking.export_jsonl(run))
        self.assertIn('"@SUM(A1:A2)"',benchmarking.export_jsonl(run))
        self.assertEqual(golden_datasets.version_detail(formula_version)["examples"][0]["input_text"],"=1+1")

    def run_with_imports(self,version,model,answer1="a. b. c.",answer2="red and blue"):
        rid=benchmarking.create_run(version,"manual_import",model,"operator")
        cases=benchmarking.run_cases(rid)
        for case,answer in zip(cases,(answer1,answer2)):
            benchmarking.import_manual_response(case["id"],provider_name="Imported test model",model=model,response=answer,metadata={"origin":"controlled test fixture"})
        return rid,cases

    def human_review(self,case,response,score,evaluator="reviewer"):
        scores={dim:score for dim in evaluation.DIMENSIONS};evidence={dim:"Observed in the response." for dim in evaluation.DIMENSIONS}
        return evaluation.save(case["input_text"],response,scores,"Compared with the test instruction.",evaluator,
            evaluation_evidence=evidence,benchmark_run_case_id=case["id"],failure_categories=["Instruction failures"] if score<=2 else [])

    def test_provider_contract_manual_mock_and_safe_failures(self):
        manual=ManualImportAdapter().import_response(prompt="p",response="r",provider_name="External vendor",model="vendor-x")
        self.assertEqual(manual["provider_id"],"manual_import");self.assertEqual(manual["status"],"completed");self.assertEqual(manual["metadata"]["source"],"manual_import")
        mock=MockProvider(["first"]);self.assertEqual(mock.complete("hello")["response"],"first")
        with self.assertRaises(ProviderFailure):MockProvider(failure=ProviderFailure("offline","safe offline error")).complete("p")
        self.assertTrue(all(x["provider_id"]!="mock_test" for x in available_benchmark_providers()))

    def test_openai_adapter_requires_optional_key_normalizes_metadata_and_hides_errors(self):
        with self.assertRaisesRegex(ProviderFailure,"OPENAI_API_KEY"):
            openai_provider.OpenAIBenchmarkProvider(environ={})
        class FakeResponses:
            def create(self,**kwargs):
                self.request=kwargs
                return SimpleNamespace(output_text="answer",id="openai-req",model="model-exact",created_at=123,status="completed",usage={"input_tokens":4,"output_tokens":2})
        class FakeClient:
            def __init__(self,**kwargs):self.responses=FakeResponses()
        with patch.object(openai_provider,"OpenAI",FakeClient):
            result=openai_provider.OpenAIBenchmarkProvider(api_key="test-only-key").complete("prompt",model="model-requested")
        self.assertEqual(result["provider_id"],"openai");self.assertEqual(result["model"],"model-exact");self.assertEqual(result["request_id"],"openai-req");self.assertEqual(result["usage"]["input_tokens"],4)
        class FailingResponses:
            def create(self,**kwargs):raise RuntimeError("sensitive provider response should not be exposed")
        class FailingClient:
            def __init__(self,**kwargs):self.responses=FailingResponses()
        with patch.object(openai_provider,"OpenAI",FailingClient):
            with self.assertRaises(ProviderFailure) as caught:openai_provider.OpenAIBenchmarkProvider(api_key="test-only-key").complete("prompt",model="model")
        self.assertNotIn("sensitive",str(caught.exception))

    def test_dataset_cases_version_metadata_optional_reference_and_exports(self):
        _,version=self.dataset();detail=golden_datasets.version_detail(version)
        self.assertEqual(detail["examples"][0]["benchmark_metadata"]["difficulty"],"Easy")
        self.assertIsNone(detail["examples"][0]["reference_label"])
        self.assertIn("benchmark_metadata",golden_datasets.export_version_jsonl(version))
        self.assertIn("benchmark_metadata",next(csv.reader(io.StringIO(golden_datasets.export_version_csv(version)))))
        new=golden_datasets.create_version(detail["dataset_id"],"v2","Metadata edit","Revised guidelines","curator")
        cloned=golden_datasets.version_detail(new)["examples"][0]
        self.assertEqual(cloned["benchmark_metadata"],detail["examples"][0]["benchmark_metadata"])
        self.assertEqual(cloned["reference_label"],None)
        clone=next(x for x in benchmarking.datasets() if x["version_id"]==new)
        self.assertEqual(clone["category"],"Instruction Following");self.assertEqual(clone["provenance_type"],"synthetic_demo")

    def test_manual_collection_snapshot_duplicate_guard_and_reports(self):
        _,version=self.dataset();run_id,cases=self.run_with_imports(version,"external-model")
        report=benchmarking.run_report(run_id)
        self.assertEqual(report["summary"]["completed"],2);self.assertEqual(report["run"]["version_id"],version)
        self.assertTrue(report["cases"][0]["response"]["imported"])
        self.assertEqual(report["summary"]["evaluation_results_by_method"]["human"]["evaluated_cases"],0)
        with self.assertRaisesRegex(ValueError,"will not be overwritten"):
            benchmarking.import_manual_response(cases[0]["id"],provider_name="Other",model="other",response="replacement")
        self.assertEqual(len(benchmarking.runs()),1)
        self.assertEqual(len(benchmarking.export_jsonl(run_id).splitlines()),2)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(benchmarking.export_csv(run_id))))),2)

    def test_prompt_versions_are_immutable_and_run_snapshots_match(self):
        _,version=self.dataset();p1=benchmarking.create_prompt_version("Helpful","First","Use `{prompt}` exactly.","curator",version)
        p2=benchmarking.create_prompt_version("Helpful","Second","Carefully follow: {prompt}","curator",version)
        first=benchmarking.create_run(version,"manual_import","model-a","operator",prompt_version_id=p1)
        second=benchmarking.create_run(version,"manual_import","model-b","operator",prompt_version_id=p1)
        changed=benchmarking.create_run(version,"manual_import","model-a","operator",prompt_version_id=p2)
        self.assertEqual(len(benchmarking.run_cases(first)),len(benchmarking.run_cases(second)))
        self.assertEqual(benchmarking._run(first)["prompt_snapshot"],"Use `{prompt}` exactly.")
        self.assertEqual(len(benchmarking.prompt_history("Helpful")),2)
        self.assertTrue(any("different prompt versions" in x for x in benchmarking.compare_runs([first,changed],"human")["warnings"]))

    def test_human_comparison_regression_rules_and_failure_patterns(self):
        _,version=self.dataset();base,bcases=self.run_with_imports(version,"model-a","one. two. three.","red and blue")
        newer,ncases=self.run_with_imports(version,"model-b","one sentence.","red")
        for case,answer in zip(bcases,("one. two. three.","red and blue")):
            self.human_review(case,answer,4)
        for case,answer in zip(ncases,("one sentence.","red")):
            self.human_review(case,answer,2)
        comparison=benchmarking.compare_runs([base,newer],"human")
        self.assertEqual(comparison["runs"][0]["criterion_scores"]["accuracy"]["mean"],4.0)
        regression=benchmarking.regression_report(base,newer,"human")
        self.assertTrue(all(x["classification"]=="regressed" for x in regression["items"]))
        self.assertEqual(len(regression["newly_failing_test_ids"]),2)
        first=bcases[0];response=benchmarking.run_report(base)["cases"][0]["response"]
        rules=benchmarking.rule_evaluate(first["id"],response["id"],"reviewer")
        self.assertEqual(rules["summary"]["pass_rate"],1.0)
        events=benchmarking.failure_events();self.assertTrue(any(x["confirmed_by_human"] for x in events))
        report=error_analysis.report()
        self.assertIn("by_provider",report);self.assertGreaterEqual(report["human_confirmed"],1)
        run_report=benchmarking.run_report(newer)
        self.assertEqual(run_report["summary"]["evaluation_results_by_method"]["human"]["by_criterion"]["accuracy"]["mean"],2.0)
        self.assertIn("regression_findings",next(csv.DictReader(io.StringIO(benchmarking.export_csv(newer,baseline_id=base)))))
        self.assertIn('"regression"',benchmarking.export_jsonl(newer,baseline_id=base))

    def test_provider_execution_records_errors_and_retries_without_overwrite(self):
        _,version=self.dataset();run=benchmarking.create_run(version,"parallel","parallel","operator")
        cases=benchmarking.run_cases(run)
        class SequenceProvider:
            calls=0
            def complete(self,prompt,*,model=None):
                self.calls+=1
                if self.calls==1:return {"provider_id":"parallel","provider_name":"Parallel test adapter","model":"parallel","prompt":prompt,"response":"successful controlled fixture","status":"completed","request_id":"req-1"}
                raise ProviderFailure("rate_limit","safe rate limit message")
        provider=SequenceProvider();result=benchmarking.execute_run(run,provider=provider)
        self.assertEqual(result["status"],"partial");self.assertEqual(result["completed"],1);self.assertEqual(result["failed"],1)
        successful=next(c for c in cases if benchmarking._latest_response(c["id"]) and benchmarking._latest_response(c["id"])["status"]=="completed")
        with self.assertRaisesRegex(ValueError,"Only failed cases"):
            benchmarking.retry_failed_case(successful["id"],provider=MockProvider(["replacement"]))
        failed=next(c for c in cases if c["id"]!=successful["id"])
        retry=benchmarking.retry_failed_case(failed["id"],provider=MockProvider(["retry answer"]))
        self.assertEqual(benchmarking.runs()[0]["status"],"completed")
        self.assertEqual(benchmarking._latest_response(failed["id"])["attempt_number"],2)
        self.assertEqual(benchmarking._latest_response(failed["id"])["id"],retry)

    def test_rag_retrieval_and_generation_are_separate_and_validated(self):
        scores={**{k:4 for k in rag_evaluation.RETRIEVAL_DIMENSIONS},**{k:4 for k in rag_evaluation.GENERATION_DIMENSIONS}}
        rid=rag_evaluation.save_review("What is policy?","Source passage...","Policy answer",None,"Paragraph 2",[{"doc_id":"doc-1","title":"Policy"}],scores,"The cited context supports most answer details.","reviewer",unsupported_claims=["Unsupported statement"])
        item=rag_evaluation.history()[0]
        self.assertEqual(item["id"],rid);self.assertIn("context_recall",item["retrieval_scores"]);self.assertIn("faithfulness",item["generation_scores"])
        summary=rag_evaluation.summary();self.assertEqual(summary["retrieval"]["context_recall"]["n"],1);self.assertEqual(summary["generation"]["faithfulness"]["n"],1)
        self.assertNotIn("retrieval",summary["generation"])
        self.assertIn('"retrieval_scores"',rag_evaluation.export_jsonl());self.assertIn("generation_scores",rag_evaluation.export_csv())
        with self.assertRaises(ValueError):rag_evaluation.save_review("q","c","a",None,"",[],{"faithfulness":5},"why","reviewer")

    def test_additive_schema_integrity_and_sql_allowlist(self):
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0],11)
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0],"ok")
            self.assertEqual(len(c.execute("PRAGMA foreign_key_check").fetchall()),0)
        with self.assertRaises(Exception):db.safe_select("SELECT * FROM benchmark_run_cases")
        with self.assertRaises(Exception):db.safe_select("SELECT * FROM golden_version_examples")

    def test_phase5_additive_migration_preserves_evaluation_records_and_existing_columns(self):
        db.execute("INSERT INTO evaluations(prompt,response,accuracy,relevance,completeness,instruction_following,reasoning_quality,language_quality,safety,justification) VALUES('p','r',4,4,4,4,4,4,4,'saved')")
        with db.connection() as c:c.execute("ALTER TABLE benchmark_responses RENAME COLUMN response_timestamp TO legacy_timestamp")
        db.init_db()
        with db.connection() as c:
            columns={x["name"] for x in c.execute("PRAGMA table_info(evaluations)")};response_columns={x["name"] for x in c.execute("PRAGMA table_info(benchmark_responses)")}
            self.assertTrue({"evaluation_evidence_json","benchmark_run_case_id","failure_categories_json"}.issubset(columns))
            self.assertIn("response_timestamp",response_columns);self.assertEqual(c.execute("SELECT justification FROM evaluations").fetchone()[0],"saved")
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0],11)


if __name__=="__main__":unittest.main()
