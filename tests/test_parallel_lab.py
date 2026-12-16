import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import httpx

from openai import APITimeoutError, AuthenticationError, RateLimitError

from aitel import db, evaluation, parallel_lab
from aitel.providers import parallel_provider as provider


class ProviderTests(unittest.TestCase):
    def test_missing_key_and_client_configuration(self):
        with self.assertRaisesRegex(provider.ProviderError, "PARALLEL_API_KEY"):
            provider.create_client(environ={}, secrets={})
        captured = {}
        class Factory:
            def __init__(self, **kwargs): captured.update(kwargs)
        provider.create_client(secrets={"PARALLEL_API_KEY": "secret"}, environ={}, client_factory=Factory)
        self.assertEqual(captured["api_key"], "secret")
        self.assertEqual(captured["base_url"], provider.BASE_URL)
        self.assertEqual(captured["max_retries"], 0)

    def test_responses_request_text_citations_metadata_and_effort(self):
        response = SimpleNamespace(id="resp_1", status="completed", model="parallel", created_at=12,
            output_text="Answer", usage=SimpleNamespace(input_tokens=4, output_tokens=8, total_tokens=12),
            output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="Answer", annotations=[
                SimpleNamespace(type="url_citation", url="https://example.test", title="Example")])])])
        class Responses:
            def create(self, **kwargs):
                self.kwargs=kwargs
                return response
        class Client: pass
        client=Client(); client.responses=Responses()
        result=provider.run("Research", "high", client=client)
        self.assertEqual(client.responses.kwargs, {"model":"parallel", "input":"Research", "reasoning":{"effort":"high"}})
        self.assertEqual(result["request_id"], "resp_1")
        self.assertEqual(result["citations"], [{"url":"https://example.test", "title":"Example"}])
        self.assertEqual(result["usage"]["total_tokens"], 12)

    def test_responses_structured_json_schema_format(self):
        response=SimpleNamespace(id="resp_schema",status="completed",model="parallel",output_text='{"claims":[]}',usage=None,output=[])
        class Responses:
            def create(self,**kwargs): self.kwargs=kwargs; return response
        class Client: pass
        client=Client(); client.responses=Responses(); schema={"type":"object","properties":{"claims":{"type":"array"}},"required":["claims"],"additionalProperties":False}
        result=provider.run("Extract claims","low",client=client,json_schema=schema,schema_name="claim_schema")
        self.assertEqual(client.responses.kwargs["text"],{"format":{"type":"json_schema","name":"claim_schema","schema":schema}})
        self.assertEqual(result["response_text"],'{"claims":[]}')

    def test_invalid_input_empty_and_unexpected_response(self):
        with self.assertRaises(ValueError): provider.run(" ", "low", client=object())
        with self.assertRaises(ValueError): provider.run("x", "max", client=object())
        class Responses:
            def __init__(self, value): self.value=value
            def create(self, **kwargs): return self.value
        class Client: pass
        for response, kind in [(SimpleNamespace(output_text=" ", id="r", output=[]), "empty_response")]:
            client=Client(); client.responses=Responses(response)
            with self.assertRaises(provider.ProviderError) as caught: provider.run("x", "low", client=client)
            self.assertEqual(caught.exception.kind, kind)
        client=Client(); client.responses=Responses(SimpleNamespace(output_text="answer", id=None, output=[]))
        result=provider.run("x", "low", client=client)
        self.assertEqual(result["response_text"],"answer")
        self.assertIsNone(result["request_id"])
        with self.assertRaisesRegex(ValueError,"request ID"):
            parallel_lab.save("x","low",result)

    def test_api_failures_are_categorized_without_secret_text(self):
        req=httpx.Request("POST","https://api.parallel.ai/v1/responses")
        auth=AuthenticationError("bad",response=httpx.Response(401,request=req),body=None)
        rate=RateLimitError("slow",response=httpx.Response(429,request=req),body=None)
        cases=[(auth, "authentication_error"),(rate, "rate_limit"),(APITimeoutError(request=req), "timeout")]
        for failure, expected in cases:
            class Responses:
                def create(self, **kwargs): raise failure
            class Client: pass
            client=Client(); client.responses=Responses()
            with self.subTest(kind=expected), self.assertRaises(provider.ProviderError) as caught:
                provider.run("x", "medium", client=client)
            self.assertEqual(caught.exception.kind, expected)
            self.assertNotIn("bad", str(caught.exception))


class ParallelPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.old_path=db.DB_PATH
        self.tmp=tempfile.TemporaryDirectory()
        db.DB_PATH=Path(self.tmp.name)/"parallel.db"
        db.init_db()

    def tearDown(self):
        db.DB_PATH=self.old_path
        self.tmp.cleanup()

    def sample(self):
        return {"request_id":"resp_abc", "provider":"parallel.ai", "model":"parallel", "response_text":"Real provider answer",
                "citations":[{"url":"https://example.test","title":"Example"}], "metadata":{"status":"completed"},
                "usage":{"total_tokens":10}, "status":"completed"}

    def test_save_deduplicates_and_history_exports(self):
        first=parallel_lab.save("Research prompt", "low", self.sample())
        second=parallel_lab.save("Research prompt", "low", self.sample())
        self.assertEqual(first,second)
        item=parallel_lab.get(first)
        self.assertEqual(item["citations"][0]["url"],"https://example.test")
        self.assertEqual(item["usage"]["total_tokens"],10)
        self.assertIn('"request_id": "resp_abc"',parallel_lab.export_jsonl())
        self.assertIn("response_text",parallel_lab.export_csv())
        self.assertEqual(db.rows("SELECT COUNT(*) n FROM audit_log WHERE entity='parallel_response'")[0]["n"],1)

    def test_evaluation_links_saved_response_and_preserves_manual_path(self):
        record_id=parallel_lab.save("Research prompt", "low", self.sample())
        scores={key:4 for key in evaluation.DIMENSIONS}
        evaluation_id=evaluation.save("Research prompt","Real provider answer",scores,"Evidence checked.","reviewer",record_id)
        saved=evaluation.history()[0]
        self.assertEqual(saved["id"],evaluation_id)
        self.assertEqual(saved["parallel_response_id"],record_id)
        self.assertEqual(saved["parallel_request_id"],"resp_abc")
        self.assertEqual(saved["parallel_provider"],"parallel.ai")
        self.assertEqual(saved["parallel_model"],"parallel")
        self.assertEqual(saved["prompt"],"Research prompt")
        self.assertEqual(saved["response"],"Real provider answer")
        self.assertEqual(saved["justification"],"Evidence checked.")
        self.assertEqual([saved[key] for key in evaluation.DIMENSIONS],[4]*7)
        self.assertEqual(db.rows("SELECT COUNT(*) n FROM audit_log WHERE entity='parallel_response' AND action='linked'")[0]["n"],1)
        with self.assertRaisesRegex(ValueError,"already has a human evaluation"):
            evaluation.save("Research prompt","Real provider answer",scores,"Duplicate judgement.","reviewer",record_id)
        evaluation.save("Manual prompt","Manually supplied response",scores,"Manual evidence.","reviewer")
        records=evaluation.history()
        self.assertEqual(len(records),2)
        self.assertIsNone(records[0]["parallel_response_id"])
        with self.assertRaises(ValueError): evaluation.save("p","r",scores,"evidence","reviewer",999)

    def test_evaluation_requires_all_seven_scores_and_written_justification(self):
        complete={key:3 for key in evaluation.DIMENSIONS}
        with self.assertRaisesRegex(ValueError,"seven human evaluation criteria"):
            evaluation.save("p","r",{key:3 for key in evaluation.DIMENSIONS[:-1]},"evidence","reviewer")
        for value in (0,6,None,True,3.5):
            with self.subTest(score=value), self.assertRaises(ValueError):
                evaluation.save("p","r",{**complete,"accuracy":value},"evidence","reviewer")
        with self.assertRaisesRegex(ValueError,"justification"):
            evaluation.save("p","r",complete," ","reviewer")

    def test_evaluation_jsonl_csv_include_response_association_scores_and_timestamp(self):
        record_id=parallel_lab.save("Research prompt", "low", self.sample())
        scores={key:5 for key in evaluation.DIMENSIONS}
        evaluation.save("Research prompt","Real provider answer",scores,"All claims verified against sources.","reviewer",record_id)
        import csv, io, json
        jsonl_record=json.loads(evaluation.export_jsonl().splitlines()[0])
        self.assertEqual(jsonl_record["parallel_request_id"],"resp_abc")
        self.assertEqual(jsonl_record["parallel_response_id"],record_id)
        self.assertEqual(jsonl_record["accuracy"],5)
        self.assertEqual(jsonl_record["justification"],"All claims verified against sources.")
        self.assertTrue(jsonl_record["created_at"])
        csv_record=next(csv.DictReader(io.StringIO(evaluation.export_csv())))
        self.assertEqual(csv_record["parallel_request_id"],"resp_abc")
        self.assertEqual(int(csv_record["parallel_response_id"]),record_id)
        self.assertEqual(int(csv_record["safety"]),5)
        self.assertEqual(csv_record["justification"],"All claims verified against sources.")
        self.assertTrue(csv_record["created_at"])

    def test_evaluation_foreign_key_integrity(self):
        record_id=parallel_lab.save("Research prompt", "low", self.sample())
        scores={key:4 for key in evaluation.DIMENSIONS}
        evaluation.save("Research prompt","Real provider answer",scores,"Checked.","reviewer",record_id)
        with db.connection() as connection:
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0],"ok")
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(),[])
        self.assertEqual(db.rows("SELECT COUNT(*) n FROM evaluations WHERE parallel_response_id=?",(record_id,))[0]["n"],1)


if __name__ == "__main__":
    unittest.main()
