import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from aitel import automated_evaluation as auto, db, evaluation, parallel_lab


class AutomatedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.old_path=db.DB_PATH
        self.tmp=tempfile.TemporaryDirectory()
        db.DB_PATH=Path(self.tmp.name)/"auto.db"
        db.init_db()
        self.response_id=parallel_lab.save("Give two facts about the Moon.","low",{
            "request_id":"resp_auto_test","provider":"parallel.ai","model":"parallel",
            "response_text":"The Moon is Earth's natural satellite. It orbits Earth about every 27.3 days. This is beautiful.",
            "citations":[{"url":"https://nasa.gov/moon","title":"Moon"}],"usage":{"total_tokens":10},"status":"completed"})
    def tearDown(self):
        db.DB_PATH=self.old_path
        self.tmp.cleanup()

    def extraction(self):
        return {"response_text":json.dumps({"claims":[
            {"text":"The Moon is Earth's natural satellite.","category":"Scientific fact","section":"Sentence 1","objectively_verifiable":True},
            {"text":"It orbits Earth about every 27.3 days.","category":"Numerical claim","section":"Sentence 2","objectively_verifiable":True},
            {"text":"This is beautiful.","category":"Opinion","section":"Sentence 3","objectively_verifiable":False}]}),"usage":{"input_tokens":2,"output_tokens":3}}

    @staticmethod
    def verified(verdict="Supported", url="https://nasa.gov/moon"):
        return {"response_text":json.dumps({"verdict":verdict,"explanation":"A consulted source supports this claim.",
            "supporting_evidence":["The cited source identifies the Moon as a natural satellite."],"contradicting_evidence":[],"confidence":0.88,
            "source_assessments":[{"url":url,"relevance":"relevant","authority":"high","source_type":"primary","claim_support":"supports","explanation":"Directly supports the statement."}]}),
            "citations":[{"url":url,"title":"NASA Moon facts"}],"usage":{"input_tokens":4,"output_tokens":4}}

    def quality(self):
        return {"response_text":json.dumps({"criteria":[{"criterion":key,"score":4,"explanation":"Addresses the prompt clearly.","evidence":["The response contains a direct answer."],"confidence":0.75} for key in auto.SCORABLE]}),"usage":{"total_tokens":6}}

    def test_extract_then_user_edits_before_verification_and_persists(self):
        calls=[]
        def runner(prompt,effort,**kwargs):
            calls.append(kwargs["schema_name"])
            if kwargs["schema_name"]=="aitel_claim_extraction": return self.extraction()
            if kwargs["schema_name"]=="aitel_claim_verification": return self.verified()
            return self.quality()
        eid=auto.start_evaluation(self.response_id,3,runner=runner)
        first=auto.get_evaluation(eid)
        self.assertEqual(first["status"],"awaiting_review")
        self.assertEqual(len(first["claims"]),3)
        self.assertEqual(first["claims"][2]["verdict"],"Not Applicable")
        with self.assertRaisesRegex(ValueError,"only be edited before"):
            auto.update_claims(999,[])
        auto.update_claims(eid,[{"Claim":"The Moon is Earth's natural satellite.","Category":"Scientific fact","Section":"Sentence 1","Objectively verifiable":True},
                                {"Claim":"This is beautiful.","Category":"Opinion","Section":"Sentence 3","Objectively verifiable":True}])
        result=auto.verify_evaluation(eid,runner=runner)
        self.assertEqual(result["status"],"completed",(result["error_message"],result["claims"],result["criteria"]))
        self.assertEqual(result["request_count"],3)
        self.assertEqual(len(calls),3)
        self.assertEqual(result["claims"][0]["verdict"],"Supported")
        self.assertEqual(result["claims"][1]["verdict"],"Not Applicable")
        self.assertEqual(result["metrics"]["supported_claim_rate"],1.0)
        self.assertEqual(result["metrics"]["factual_accuracy_score"],5)
        self.assertEqual(result["criteria"]["relevance"]["score"],4)
        with self.assertRaisesRegex(ValueError,"only be edited before"):
            auto.update_claims(eid,[])
        citation=result["claims"][0]["citations"][0]
        self.assertEqual(citation["accessibility"],"not_independently_checked")
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(),[])
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0],"ok")

    def test_metrics_do_not_call_insufficient_evidence_false(self):
        claims=[{"objectively_verifiable":1,"verification_status":"assessed","verdict":"Insufficient Evidence","citations":[]}]
        metric=auto._metrics(claims)
        self.assertEqual(metric["insufficient_evidence_claim_count"],1)
        self.assertEqual(metric["contradicted_claim_count"],0)
        self.assertIsNone(metric["supported_claim_rate"])
        self.assertIsNone(metric["factual_accuracy_score"])
        mix=auto._metrics([
            {"objectively_verifiable":1,"verification_status":"assessed","verdict":"Supported","citations":[{"url":"https://a.test"}]},
            {"objectively_verifiable":1,"verification_status":"assessed","verdict":"Contradicted","citations":[]},
            {"objectively_verifiable":1,"verification_status":"assessed","verdict":"Partially Supported","citations":[]},
        ])
        self.assertEqual(mix["supported_claim_rate"],1/3)
        self.assertEqual(mix["contradicted_claim_rate"],1/3)
        self.assertEqual(mix["partially_supported_claim_count"],1)
        self.assertEqual(mix["factual_accuracy_score"],3)

    def test_invalid_cap_and_claim_edits_are_rejected(self):
        for cap in (0,11,True,1.2):
            with self.subTest(cap=cap),self.assertRaises(ValueError): auto.start_evaluation(self.response_id,cap,runner=lambda *a,**k:self.extraction())
        eid=auto.start_evaluation(self.response_id,2,runner=lambda *a,**k:self.extraction())
        with self.assertRaisesRegex(ValueError,"within the selected maximum"):
            auto.update_claims(eid,[{"Claim":"x","Category":"Opinion","Objectively verifiable":False}]*3)

    def test_provider_calls_are_mocked_exports_and_human_comparison_are_traceable(self):
        def runner(prompt,effort,**kwargs):
            if kwargs["schema_name"]=="aitel_claim_extraction": return self.extraction()
            if kwargs["schema_name"]=="aitel_claim_verification": return self.verified()
            return self.quality()
        eid=auto.start_evaluation(self.response_id,3,runner=runner)
        auto.verify_evaluation(eid,runner=runner)
        human={key:4 for key in evaluation.DIMENSIONS}
        evaluation.save("Give two facts about the Moon.","The Moon is Earth's natural satellite. It orbits Earth about every 27.3 days. This is beautiful.",human,"Reviewed against source.","reviewer",self.response_id)
        row=auto.comparison()[0]
        self.assertEqual(row["response_id"],self.response_id)
        self.assertEqual(row["criterion"],"accuracy")
        self.assertEqual(row["absolute_difference"],1)
        self.assertIn('"method_version": "parallel_assisted_v1"',auto.export_jsonl())
        self.assertIn("claim_text",auto.export_claims_jsonl())
        csv_row=next(csv.DictReader(io.StringIO(auto.export_csv())))
        self.assertEqual(csv_row["request_id"],"resp_auto_test")
        compare=next(csv.DictReader(io.StringIO(auto.export_comparison_csv())))
        self.assertEqual(int(compare["human_score"]),4)

    def test_api_failure_is_recorded_without_silent_fake_scores(self):
        def runner(prompt,effort,**kwargs):
            if kwargs["schema_name"]=="aitel_claim_extraction": return self.extraction()
            if kwargs["schema_name"]=="aitel_claim_verification": raise RuntimeError("network")
            return self.quality()
        eid=auto.start_evaluation(self.response_id,1,runner=runner)
        result=auto.verify_evaluation(eid,runner=runner)
        self.assertEqual(result["status"],"partially_completed")
        self.assertIsNone(result["claims"][0]["verdict"])
        self.assertEqual(result["claims"][0]["verification_status"],"failed")
        self.assertIsNone(result["criteria"]["accuracy"]["score"])
        self.assertTrue(result["error_message"])

    def test_verification_cache_reuses_same_query_and_filters_unannotated_source_urls(self):
        calls=[]
        def runner(prompt,effort,**kwargs):
            name=kwargs["schema_name"]; calls.append(name)
            if name=="aitel_claim_extraction": return {"response_text":json.dumps({"claims":[{"text":"The Moon is Earth's natural satellite.","category":"Scientific fact","section":"A","objectively_verifiable":True}]})}
            if name=="aitel_claim_verification":
                result=self.verified(); payload=json.loads(result["response_text"])
                payload["source_assessments"].append({"url":"https://fabricated.example","relevance":"relevant","authority":"high","source_type":"primary","claim_support":"supports","explanation":"Unannotated URL"})
                result["response_text"]=json.dumps(payload); return result
            return self.quality()
        first=auto.start_evaluation(self.response_id,1,runner=runner)
        one=auto.verify_evaluation(first,runner=runner)
        other_id=parallel_lab.save("Give two facts about the Moon.","low",{
            "request_id":"resp_auto_cache","provider":"parallel.ai","model":"parallel",
            "response_text":"Another response.","citations":[{"url":"https://nasa.gov/moon","title":"Moon"}],"usage":{},"status":"completed"})
        second=auto.start_evaluation(other_id,1,runner=runner)
        two=auto.verify_evaluation(second,runner=runner)
        self.assertEqual(calls.count("aitel_claim_verification"),1)
        self.assertEqual(two["request_count"],2)  # extraction + quality; claim check was cached
        self.assertEqual(len(one["claims"][0]["citations"]),1)
        self.assertNotEqual(one["claims"][0]["citations"][0]["url"],"https://fabricated.example")


if __name__=="__main__": unittest.main()
