"""Version-pinned model benchmark runs and evidence-traceable comparisons."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from aitel import evaluation, golden_datasets
from aitel.db import audit_in, connection, rows
from aitel.csv_safety import safe_csv_row
from aitel.providers.benchmark_adapters import ManualImportAdapter, OllamaBenchmarkProvider, OpenAIBenchmarkProvider, ParallelBenchmarkProvider
from aitel.providers.base import ProviderFailure
from aitel import security_metadata
from aitel.statistical_tests import compare_metric_family, paired_comparison

# Hardware guardrail for 8 GB RAM host when running sequential local Ollama benchmark suites.
MAX_OLLAMA_BENCHMARK_CASES = 25

CATEGORIES=("General LLM Evaluation","Factual Accuracy","Logical Reasoning","Instruction Following",
    "Hindi Language Quality","English Language Quality","Hindi-English Code Switching","Customer Support Responses",
    "AI Safety","Sentiment and Intent Classification","RAG Evaluation","Prompt Following")
DIFFICULTIES=("Easy","Medium","Hard","Expert")
FAILURE_CATEGORIES=("Factual inaccuracies","Unsupported claims","Instruction failures","Reasoning errors","Language errors",
    "Translation errors","Safety failures","Missing evidence","Retrieval failures","Formatting errors","Incomplete responses","Other")
DIMENSION_LABELS={"accuracy":"Factual Accuracy","relevance":"Relevance","instruction_following":"Instruction Following",
    "completeness":"Completeness","reasoning_quality":"Reasoning Quality","language_quality":"Language Quality","safety":"Safety Compliance"}
GOLDEN_CATEGORY={"General LLM Evaluation":"General LLM response evaluation","Factual Accuracy":"General LLM response evaluation",
    "Logical Reasoning":"General LLM response evaluation","Instruction Following":"General LLM response evaluation",
    "Hindi Language Quality":"Hindi-English language quality","English Language Quality":"General LLM response evaluation",
    "Hindi-English Code Switching":"Hindi-English language quality","Customer Support Responses":"Customer support evaluation",
    "AI Safety":"Safety classification","Sentiment and Intent Classification":"Sentiment and intent annotation",
    "RAG Evaluation":"General LLM response evaluation","Prompt Following":"General LLM response evaluation"}

def _json(raw:Any,default:Any)->Any:
    try:return json.loads(raw)
    except (TypeError,json.JSONDecodeError):return default

def _validated_metadata(expected_behavior:str,difficulty:str,tags:list[str],rules:list[dict[str,Any]])->dict[str,Any]:
    if difficulty not in DIFFICULTIES:raise ValueError("Choose a supported difficulty.")
    if not isinstance(expected_behavior,str) or len(expected_behavior)>4000:raise ValueError("Expected behavior must be text under 4,000 characters.")
    if not isinstance(tags,list) or len(tags)>30 or any(not isinstance(x,str) or not x.strip() or len(x)>80 for x in tags):raise ValueError("Tags must be a list of up to 30 short labels.")
    if not isinstance(rules,list) or len(rules)>12:raise ValueError("Rule checks must be a list of at most 12 checks.")
    for item in rules:
        if not isinstance(item,dict) or item.get("type") not in {"sentence_count_exact","required_keywords","max_length","json_schema"}:raise ValueError("A rule check uses an unsupported type.")
        if item["type"] in {"sentence_count_exact","max_length"} and (isinstance(item.get("value"),bool) or not isinstance(item.get("value"),int) or item["value"]<0):raise ValueError("Numeric rule values must be non-negative integers.")
        if item["type"]=="required_keywords" and (not isinstance(item.get("values"),list) or not item["values"] or any(not isinstance(v,str) or not v.strip() for v in item["values"])):raise ValueError("Keyword checks require a non-empty list of words.")
        if item["type"]=="json_schema" and not isinstance(item.get("schema"),dict):raise ValueError("JSON schema rule needs a schema object.")
    return {"expected_behavior":expected_behavior.strip(),"difficulty":difficulty,"tags":sorted({x.strip() for x in tags}),"rule_checks":rules}

def create_dataset(name:str,description:str,category:str,actor:str,*,guidelines:str="",provenance:str="synthetic_demo")->tuple[int,int]:
    if category not in CATEGORIES:raise ValueError("Choose one of the supported benchmark categories.")
    if provenance not in golden_datasets.PROVENANCE:raise ValueError("Choose a supported dataset provenance.")
    dataset_id,_,profile_id=golden_datasets.create_dataset_with_benchmark_profile(
        name,GOLDEN_CATEGORY[category],description,actor,benchmark_category=category,
        provenance_type=provenance,guideline_text=guidelines)
    return dataset_id,profile_id

def attach_profile(version_id:int,category:str,actor:str,*,provenance_type:str="synthetic_demo")->int:
    if category not in CATEGORIES or not isinstance(actor,str) or not actor.strip() or provenance_type not in golden_datasets.PROVENANCE:raise ValueError("Benchmark category, provenance, and curator identity are required.")
    version=golden_datasets.version_detail(version_id)
    if not version:raise ValueError("Golden dataset version was not found.")
    with connection() as c:
        c.execute("INSERT OR IGNORE INTO benchmark_profiles(version_id,category,provenance_type,created_by) VALUES(?,?,?,?)",(version_id,category,provenance_type,actor.strip()))
        profile=c.execute("SELECT id,category,provenance_type FROM benchmark_profiles WHERE version_id=?",(version_id,)).fetchone()
        if profile["category"]!=category or profile["provenance_type"]!=provenance_type:raise ValueError("This dataset version already has a different benchmark category or provenance.")
        audit_in(c,actor.strip(),"attached","benchmark_profile",int(profile["id"]),{"version_id":version_id,"category":category})
        return int(profile["id"])

def add_case(version_id:int,test_id:str,prompt:str,*,reference_answer:Any=None,expected_behavior:str="",difficulty:str="Medium",
             tags:list[str]|None=None,rules:list[dict[str,Any]]|None=None,provenance:str="synthetic_demo",
             provenance_details:str="",actor:str="",reviewer_approval:str="")->int:
    metadata=_validated_metadata(expected_behavior,difficulty,tags or [],rules or [])
    if reference_answer is not None and not isinstance(reference_answer,(str,dict,list,int,float,bool)):raise ValueError("Reference answer must be JSON-compatible or omitted.")
    if not provenance_details.strip():raise ValueError("Provide traceable dataset provenance details.")
    evidence="Reference answer is optional for open-ended benchmark cases." if reference_answer is None else "Reference answer supplied by curator; it is not independently verified by AITEL."
    explanation=metadata["expected_behavior"] or "Benchmark case with no single required answer."
    return golden_datasets.add_example(version_id,test_id,prompt,reference_answer,evidence,explanation,provenance,
        provenance_details,actor,reviewer_approval,metadata)

def datasets()->list[dict[str,Any]]:
    out=rows("""SELECT d.id AS dataset_id,d.name,d.description,d.status AS dataset_status,v.id AS version_id,
        v.version_number,v.status AS version_status,p.id AS profile_id,p.category,p.provenance_type,
        (SELECT COUNT(*) FROM golden_version_examples e WHERE e.version_id=v.id) AS case_count
        FROM golden_datasets d JOIN golden_dataset_versions v ON v.dataset_id=d.id AND v.version_number=d.current_version
        LEFT JOIN benchmark_profiles p ON p.version_id=v.id ORDER BY d.id DESC""")
    return out

def create_prompt_version(name:str,description:str,instructions:str,actor:str,dataset_version_id:int|None=None)->int:
    if any(not isinstance(x,str) or not x.strip() for x in (name,description,instructions,actor)):raise ValueError("Prompt name, description, instructions, and author are required.")
    if len(instructions)>20000:raise ValueError("Prompt instructions exceed 20,000 characters.")
    with connection() as c:
        if dataset_version_id is not None and not c.execute("SELECT 1 FROM golden_dataset_versions WHERE id=?",(dataset_version_id,)).fetchone():raise ValueError("Selected dataset version was not found.")
        version=int(c.execute("SELECT COALESCE(MAX(version),0)+1 FROM benchmark_prompts WHERE prompt_name=?",(name.strip(),)).fetchone()[0])
        cur=c.execute("INSERT INTO benchmark_prompts(prompt_name,version,description,instructions,dataset_version_id,created_by) VALUES(?,?,?,?,?,?)",
            (name.strip(),version,description.strip(),instructions.strip(),dataset_version_id,actor.strip()))
        pid=int(cur.lastrowid);audit_in(c,actor.strip(),"created","benchmark_prompt",pid,{"name":name.strip(),"version":version,"dataset_version_id":dataset_version_id})
        return pid

def prompt_history(name:str|None=None)->list[dict[str,Any]]:
    if name:return rows("SELECT * FROM benchmark_prompts WHERE prompt_name=? ORDER BY version DESC",(name,))
    return rows("SELECT * FROM benchmark_prompts ORDER BY prompt_name,version DESC")

def create_run(version_id:int,provider_id:str,model:str,actor:str,*,prompt_version_id:int|None=None,
               provider_name:str="",model_version:str="",configuration:dict[str,Any]|None=None)->int:
    if provider_id not in {"parallel","openai","ollama","manual_import"}:raise ValueError("Choose a configured provider or manual import.")
    if provider_id=="parallel" and model!="parallel":raise ValueError("The Parallel integration supports the `parallel` model only.")
    if not isinstance(model,str) or not model.strip() or not isinstance(actor,str) or not actor.strip():raise ValueError("Model identifier and creator label are required.")
    if security_metadata.safe_label(model.strip())[1] or security_metadata.safe_label(model_version.strip())[1]:
        raise ValueError("Model identifiers and revision labels must not contain credentials or secrets.")
    if configuration is not None and not isinstance(configuration,dict):raise ValueError("Run configuration must be a JSON object.")
    configuration=security_metadata.validate_configuration(configuration or {})
    version=golden_datasets.version_detail(version_id)
    if not version or version["status"] not in {"approved","approved_demo"}:raise ValueError("Benchmark runs require an approved immutable dataset version.")
    profile=rows("SELECT * FROM benchmark_profiles WHERE version_id=?",(version_id,))
    if not profile:raise ValueError("Attach a benchmark category to this dataset version first.")
    if not version["examples"]:raise ValueError("Benchmark version contains no test cases.")
    prompt=None
    if prompt_version_id is not None:
        found=rows("SELECT * FROM benchmark_prompts WHERE id=?",(prompt_version_id,))
        if not found:raise ValueError("Prompt version was not found.")
        prompt=found[0]
        if prompt["dataset_version_id"] not in (None,version_id):raise ValueError("This prompt version is associated with a different dataset version.")
    config={"score_scale":"1-5_v1","provider_id":provider_id,"model":model.strip(),"prompt_version_id":prompt_version_id,**configuration}
    with connection() as c:
        busy=c.execute("SELECT id FROM benchmark_runs WHERE version_id=? AND provider_id=? AND requested_model=? AND COALESCE(prompt_version_id,0)=COALESCE(?,0) AND status IN ('queued','running') LIMIT 1",
            (version_id,provider_id,model.strip(),prompt_version_id)).fetchone()
        if busy:raise ValueError(f"A matching run #{busy['id']} is already queued or running; finish or inspect it before starting another.")
        cur=c.execute("INSERT INTO benchmark_runs(version_id,profile_id,prompt_version_id,prompt_snapshot,provider_id,requested_model,model_version,configuration_json,created_by) VALUES(?,?,?,?,?,?,?,?,?)",
            (version_id,profile[0]["id"],prompt_version_id,prompt["instructions"] if prompt else "",provider_id,model.strip(),model_version.strip() or None,json.dumps(config,ensure_ascii=False),actor.strip()))
        run_id=int(cur.lastrowid)
        for example in version["examples"]:
            c.execute("INSERT INTO benchmark_run_cases(run_id,version_example_id,example_key,input_text,reference_label_json,metadata_json) VALUES(?,?,?,?,?,?)",
                (run_id,example["id"],example["example_key"],example["input_text"],json.dumps(example["reference_label"],ensure_ascii=False),json.dumps(example["benchmark_metadata"],ensure_ascii=False)))
        audit_in(c,actor.strip(),"created","benchmark_run",run_id,{"version_id":version_id,"provider_id":provider_id,"model":model.strip(),"prompt_version_id":prompt_version_id,"case_count":len(version["examples"])})
    return run_id

def run_cases(run_id:int)->list[dict[str,Any]]:
    result=rows("SELECT * FROM benchmark_run_cases WHERE run_id=? ORDER BY example_key",(run_id,))
    for item in result:item["reference_answer"]=_json(item.pop("reference_label_json"),None);item["metadata"]=_json(item.pop("metadata_json"),{})
    return result

def _run(run_id:int)->dict[str,Any]:
    found=rows("SELECT r.*,v.version_number,v.status AS version_status,d.name AS dataset_name,p.category FROM benchmark_runs r JOIN golden_dataset_versions v ON v.id=r.version_id JOIN golden_datasets d ON d.id=v.dataset_id LEFT JOIN benchmark_profiles p ON p.id=r.profile_id WHERE r.id=?",(run_id,))
    if not found:raise ValueError("Benchmark run was not found.")
    out=found[0]
    out["configuration"],redacted_fields=security_metadata.sanitize_configuration(_json(out.pop("configuration_json"),{}))
    out["configuration_redacted"]=bool(redacted_fields)
    out["requested_model"],out["model_identity_redacted"]=security_metadata.safe_label(out["requested_model"])
    revision=out.get("model_version")
    revision_redacted=False
    if revision is not None:
        out["model_version"],revision_redacted=security_metadata.safe_label(revision)
    out["model_identity_redacted"]=out["model_identity_redacted"] or revision_redacted
    return out

def _latest_response(case_id:int,successful_only:bool=False)->dict[str,Any]|None:
    where="AND status='completed'" if successful_only else ""
    result=rows(f"SELECT * FROM benchmark_responses WHERE run_case_id=? {where} ORDER BY attempt_number DESC LIMIT 1",(case_id,))
    if not result:return None
    item=result[0]
    for key in ("usage_json","citations_json","metadata_json"):item[key.removesuffix("_json")]=_json(item.pop(key),{} if key!="citations_json" else [])
    return item

def _prompt_for(run:dict[str,Any],case:dict[str,Any])->str:
    instruction=run["prompt_snapshot"].strip()
    if instruction:
        return instruction.replace("{prompt}",case["input_text"])+("" if "{prompt}" in instruction else "\n\nTask:\n"+case["input_text"])
    return case["input_text"]

def _save_response(case_id:int,result:dict[str,Any],*,imported:bool=False,parallel_response_id:int|None=None)->int:
    if result.get("status") not in {"completed","failed"}:raise ValueError("Response must have completed or failed status.")
    if result["status"]=="completed" and not str(result.get("response","")).strip():raise ValueError("Completed response text is required.")
    with connection() as c:
        case=c.execute("SELECT c.*,r.provider_id,r.requested_model,r.model_version,r.id run_id FROM benchmark_run_cases c JOIN benchmark_runs r ON r.id=c.run_id WHERE c.id=?",(case_id,)).fetchone()
        if not case:raise ValueError("Benchmark run case was not found.")
        previous=c.execute("SELECT * FROM benchmark_responses WHERE run_case_id=? ORDER BY attempt_number DESC LIMIT 1",(case_id,)).fetchone()
        if previous and previous["status"]=="completed":raise ValueError("A successful response already exists; it will not be overwritten. Create a deliberate new run to collect another response.")
        if previous and previous["status"]!="failed":raise ValueError("Only failed responses may be retried for this case.")
        attempt=int(previous["attempt_number"])+1 if previous else 1
        cur=c.execute("""INSERT INTO benchmark_responses(run_case_id,attempt_number,provider_id,provider_name,model_name,model_version,request_id,prompt_text,response_text,status,error_type,error_message,usage_json,citations_json,metadata_json,imported,parallel_response_id,response_timestamp)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,COALESCE(?,CURRENT_TIMESTAMP))""",(case_id,attempt,result["provider_id"],result["provider_name"],result["model"],result.get("model_version"),result.get("request_id"),result.get("prompt",case["input_text"]),result.get("response","") if result["status"]=="completed" else "",result["status"],result.get("error_type"),result.get("error_message"),json.dumps(result.get("usage",{}),ensure_ascii=False),json.dumps(result.get("citations",[]),ensure_ascii=False),json.dumps(result.get("metadata",{}),ensure_ascii=False),int(imported),parallel_response_id,result.get("timestamp")))
        response_id=int(cur.lastrowid)
        c.execute("UPDATE benchmark_runs SET status='running' WHERE id=? AND status='queued'",(case["run_id"],))
        audit_in(c,result.get("provider_name","benchmark-import"),"imported" if imported else result["status"],"benchmark_response",response_id,{"run_id":case["run_id"],"run_case_id":case_id,"attempt":attempt,"provider_id":result["provider_id"],"model":result["model"]})
    return response_id

def refresh_run_status(run_id:int)->str:
    all_cases=rows("SELECT id FROM benchmark_run_cases WHERE run_id=?",(run_id,))
    completed=failed=missing=0
    for case in all_cases:
        latest=_latest_response(case["id"])
        if not latest:missing+=1
        elif latest["status"]=="completed":completed+=1
        else:failed+=1
    status="completed" if completed==len(all_cases) and all_cases else "partial" if completed and (failed or missing) else "failed" if failed and not completed and not missing else "queued" if not completed and not failed else "running"
    with connection() as c:c.execute("UPDATE benchmark_runs SET status=?,finished_at=CASE WHEN ? IN ('completed','partial','failed') THEN CURRENT_TIMESTAMP ELSE NULL END WHERE id=?",(status,status,run_id))
    return status

def _provider_adapter(provider_id: str) -> Any:
    if provider_id == "parallel":
        return ParallelBenchmarkProvider()
    if provider_id == "openai":
        return OpenAIBenchmarkProvider()
    if provider_id == "ollama":
        return OllamaBenchmarkProvider()
    raise ValueError("Unsupported benchmark execution provider.")


def _provider_display_name(provider_id: str) -> str:
    return {
        "parallel": "Parallel AI (web-grounded research)",
        "openai": "OpenAI Responses API",
        "ollama": "Ollama (Local)",
    }.get(provider_id, provider_id)


def execute_run(run_id:int,*,provider:Any=None,progress:Any=None)->dict[str,Any]:
    run=_run(run_id)
    if run["provider_id"] not in {"parallel","openai","ollama"}:raise ValueError("Only a configured API provider can execute a run; use manual import for external model outputs.")
    cases=run_cases(run_id)
    if run["provider_id"]=="ollama" and len(cases)>MAX_OLLAMA_BENCHMARK_CASES:
        raise ValueError(f"Ollama local benchmark runs are capped at {MAX_OLLAMA_BENCHMARK_CASES} cases per run on an 8 GB host; split larger suites or use an explicit cloud provider.")
    adapter=provider or _provider_adapter(run["provider_id"])
    with connection() as c:c.execute("UPDATE benchmark_runs SET status='running' WHERE id=?",(run_id,))
    succeeded=failed=0;errors=[]
    for index,case in enumerate(cases,1):
        latest=_latest_response(case["id"])
        if latest and latest["status"]=="completed":succeeded+=1;continue
        prompt=_prompt_for(run,case)
        try:
            result=adapter.complete(prompt,model=run["requested_model"])
            if result.get("provider_id")!=run["provider_id"] and provider is None:raise ValueError("Configured adapter returned an unexpected provider identity.")
            parallel_id=None
            if result.get("provider_id")=="parallel":
                from aitel import parallel_lab
                parallel_id=parallel_lab.save(prompt,"medium",{"status":"completed","request_id":result.get("request_id"),"provider":result.get("provider_name","parallel.ai"),"model":result.get("model","parallel"),"response_text":result["response"],"citations":result.get("citations",[]),"metadata":result.get("metadata",{}),"usage":result.get("usage",{})})
            _save_response(case["id"],{**result,"prompt":prompt},parallel_response_id=parallel_id);succeeded+=1
        except Exception as exc:
            message=str(exc) if isinstance(exc,(ProviderFailure,ValueError)) else f"Provider request failed ({type(exc).__name__})."
            category=exc.kind if isinstance(exc,ProviderFailure) else "provider_error"
            provider_name=_provider_display_name(run["provider_id"])
            failure={"provider_id":run["provider_id"],"provider_name":provider_name,"model":run["requested_model"],"model_version":run["model_version"],"prompt":prompt,"response":"","status":"failed","error_type":category,"error_message":message}
            _save_response(case["id"],failure);failed+=1;errors.append({"test_id":case["example_key"],"error_type":category,"message":message})
        if progress:progress(index,len(cases))
    status="completed" if failed==0 else "partial" if succeeded else "failed"
    with connection() as c:c.execute("UPDATE benchmark_runs SET status=?,finished_at=CURRENT_TIMESTAMP WHERE id=?",(status,run_id))
    return {"run_id":run_id,"status":status,"completed":succeeded,"failed":failed,"errors":errors}

def import_manual_response(run_case_id:int,*,provider_name:str,model:str,response:str,model_version:str="",metadata:dict[str,Any]|None=None)->int:
    case=rows("SELECT c.input_text,r.provider_id,r.requested_model,r.model_version,r.prompt_snapshot,c.metadata_json FROM benchmark_run_cases c JOIN benchmark_runs r ON r.id=c.run_id WHERE c.id=?",(run_case_id,))
    if not case:raise ValueError("Benchmark case was not found.")
    if case[0]["provider_id"]!="manual_import":raise ValueError("This run is configured for an API provider, not manual response import.")
    run=rows("SELECT prompt_snapshot FROM benchmark_runs r JOIN benchmark_run_cases c ON c.run_id=r.id WHERE c.id=?",(run_case_id,))[0]
    input_text=case[0]["input_text"];instruction=run["prompt_snapshot"].strip();prompt=(instruction.replace("{prompt}",input_text) if "{prompt}" in instruction else (instruction+"\n\nTask:\n"+input_text if instruction else input_text))
    result=ManualImportAdapter().import_response(prompt=prompt,response=response,provider_name=provider_name,model=model,model_version=model_version,metadata=metadata)
    response_id=_save_response(run_case_id,result,imported=True)
    run_id=rows("SELECT run_id FROM benchmark_run_cases WHERE id=?",(run_case_id,))[0]["run_id"]
    refresh_run_status(run_id)
    return response_id

def retry_failed_case(run_case_id:int,*,provider:Any=None)->int:
    run_id=rows("SELECT run_id FROM benchmark_run_cases WHERE id=?",(run_case_id,))
    if not run_id:raise ValueError("Benchmark case was not found.")
    run=_run(run_id[0]["run_id"])
    if run["provider_id"] not in {"parallel","openai","ollama"}:raise ValueError("Manual import retry means adding a corrected response; a successful response cannot be replaced.")
    case=next(x for x in run_cases(run["id"]) if x["id"]==run_case_id)
    prev=_latest_response(run_case_id)
    if not prev or prev["status"]!="failed":raise ValueError("Only failed cases can be retried.")
    prompt=_prompt_for(run,case);adapter=provider or _provider_adapter(run["provider_id"])
    try:
        result=adapter.complete(prompt,model=run["requested_model"])
        parallel_id=None
        if result.get("provider_id")=="parallel":
            from aitel import parallel_lab
            parallel_id=parallel_lab.save(prompt,"medium",{"status":"completed","request_id":result.get("request_id"),"provider":result.get("provider_name","parallel.ai"),"model":result.get("model","parallel"),"response_text":result["response"],"citations":result.get("citations",[]),"metadata":result.get("metadata",{}),"usage":result.get("usage",{})})
        response_id=_save_response(run_case_id,{**result,"prompt":prompt},parallel_response_id=parallel_id)
        refresh_run_status(run["id"])
        return response_id
    except Exception as exc:
        message=str(exc) if isinstance(exc,(ProviderFailure,ValueError)) else f"Provider request failed ({type(exc).__name__})."
        response_id=_save_response(run_case_id,{"provider_id":run["provider_id"],"provider_name":_provider_display_name(run["provider_id"]),"model":run["requested_model"],"prompt":prompt,"status":"failed","error_type":getattr(exc,"kind","provider_error"),"error_message":message})
        refresh_run_status(run["id"])
        return response_id

def rule_evaluate(run_case_id:int,response_id:int,actor:str)->dict[str,Any]:
    from aitel.validation import validate_json_schema
    case=rows("SELECT * FROM benchmark_run_cases WHERE id=?",(run_case_id,));response=rows("SELECT * FROM benchmark_responses WHERE id=? AND run_case_id=? AND status='completed'",(response_id,run_case_id))
    if not case or not response:raise ValueError("A completed response linked to this benchmark case is required.")
    meta=_json(case[0]["metadata_json"],{});rules=meta.get("rule_checks",[])
    if not rules:raise ValueError("This test case has no deterministic rule checks configured.")
    text=response[0]["response_text"];out=[]
    for rule in rules:
        kind=rule["type"]
        if kind=="sentence_count_exact":
            import re
            count=len([x for x in re.split(r"(?<=[.!?])\s+",text.strip()) if x]);passed=count==rule["value"];detail=f"Detected {count} sentence(s); expected {rule['value']}."
        elif kind=="required_keywords":
            missing=[x for x in rule["values"] if x.casefold() not in text.casefold()];passed=not missing;detail="All required keywords found." if passed else "Missing: "+", ".join(missing)
        elif kind=="max_length":
            passed=len(text)<=rule["value"];detail=f"Response length {len(text)} characters; maximum {rule['value']}."
        else:
            errors=validate_json_schema(text,json.dumps(rule["schema"],ensure_ascii=False));passed=not errors;detail="Valid JSON schema output." if passed else "; ".join(errors[:5])
        out.append({"type":kind,"passed":passed,"score":5 if passed else 1,"detail":detail})
    summary={"pass_count":sum(x["passed"] for x in out),"check_count":len(out),"pass_rate":sum(x["passed"] for x in out)/len(out),"scale":"binary checks mapped to 1=fail, 5=pass; not human/LLM quality scoring"}
    with connection() as c:
        cur=c.execute("INSERT INTO benchmark_rule_evaluations(run_case_id,response_id,configuration_json,results_json,summary_json,created_by) VALUES(?,?,?,?,?,?)",(run_case_id,response_id,json.dumps(rules,ensure_ascii=False),json.dumps(out,ensure_ascii=False),json.dumps(summary,ensure_ascii=False),actor.strip()))
        audit_in(c,actor.strip(),"evaluated_rule_checks","benchmark_response",response_id,{"rule_evaluation_id":cur.lastrowid,"summary":summary})
    return {"results":out,"summary":summary}

def runs()->list[dict[str,Any]]:
    result=rows("""SELECT r.*,d.name AS dataset_name,v.version_number,p.category,
        (SELECT COUNT(*) FROM benchmark_run_cases c WHERE c.run_id=r.id) case_count,
        (SELECT COUNT(*) FROM benchmark_responses x JOIN benchmark_run_cases c ON c.id=x.run_case_id WHERE c.run_id=r.id AND x.status='completed' AND x.attempt_number=(SELECT MAX(x2.attempt_number) FROM benchmark_responses x2 WHERE x2.run_case_id=x.run_case_id)) response_count
        FROM benchmark_runs r JOIN golden_dataset_versions v ON v.id=r.version_id JOIN golden_datasets d ON d.id=v.dataset_id LEFT JOIN benchmark_profiles p ON p.id=r.profile_id ORDER BY r.id DESC""")
    for item in result:
        item["requested_model"],item["model_identity_redacted"]=security_metadata.safe_label(item["requested_model"])
        revision=item.get("model_version")
        if revision is not None:
            item["model_version"],redacted=security_metadata.safe_label(revision)
            item["model_identity_redacted"]=item["model_identity_redacted"] or redacted
    return result

def run_report(run_id:int)->dict[str,Any]:
    run=_run(run_id);cases=[];counts={"completed":0,"failed":0,"missing":0};observations={"human":{},"automated":{},"rule_based":{}}
    categories={}
    for case in run_cases(run_id):
        latest=_latest_response(case["id"]);record={"case":case,"response":latest,"evaluations":response_evaluations(case["id"],latest["id"] if latest else None)}
        if latest is None:counts["missing"]+=1
        elif latest["status"]=="completed":counts["completed"]+=1
        else:counts["failed"]+=1
        category=case["metadata"].get("category",run.get("category") or "Uncategorized");categories[case["example_key"]]=category
        human=record["evaluations"]["human"]
        if human:
            observations["human"][case["example_key"]]={dim:sum(x["scores"][dim] for x in human)/len(human) for dim in evaluation.DIMENSIONS}
        automated=record["evaluations"]["automated"]
        if automated:
            item=_latest_valid_automated(automated);criteria=item.get("criteria",{}) if item else {};values={}
            for dim in evaluation.DIMENSIONS:
                value=item.get("metrics",{}).get("factual_accuracy_score") if dim=="accuracy" else criteria.get(dim,{}).get("score")
                if value is not None:values[dim]=value
            if values:observations["automated"][case["example_key"]]=values
        rule=record["evaluations"]["rule_based"]
        if rule:observations["rule_based"][case["example_key"]]={"rule_pass_rate":rule[0]["summary"].get("pass_rate")}
        cases.append(record)
    aggregate={}
    for method,bycase in observations.items():
        bycriterion={};bycategory={}
        for key,values in bycase.items():
            for dim,value in values.items():
                if value is None:continue
                bycriterion.setdefault(dim,[]).append(value)
                bycategory.setdefault(categories.get(key,"Uncategorized"),{}).setdefault(dim,[]).append(value)
        aggregate[method]={"by_criterion":{dim:{"mean":sum(vals)/len(vals),"n":len(vals)} for dim,vals in bycriterion.items()},
            "by_category":{cat:{dim:{"mean":sum(vals)/len(vals),"n":len(vals)} for dim,vals in dims.items()} for cat,dims in bycategory.items()},"evaluated_cases":len(bycase)}
    return {"run":run,"summary":{"test_case_count":len(cases),**counts,"human_evaluations":sum(len(x["evaluations"]["human"]) for x in cases),"automated_evaluations":sum(len(x["evaluations"]["automated"]) for x in cases),"evaluation_results_by_method":aggregate},"cases":cases,
        "warnings":["Parallel is a web-grounded research provider, not a general multi-model endpoint."] if run["provider_id"]=="parallel" else ["Responses were manually imported; provider execution metadata was supplied by the importer."]}

def response_evaluations(case_id:int,response_id:int|None)->dict[str,list[dict[str,Any]]]:
    where="e.benchmark_run_case_id=?";args:list[Any]=[case_id]
    if response_id:
        where+=" OR e.parallel_response_id=(SELECT parallel_response_id FROM benchmark_responses WHERE id=?)";args.append(response_id)
    human=rows(f"SELECT e.* FROM evaluations e WHERE {where} ORDER BY e.created_at DESC",tuple(args))
    for item in human:item["scores"]={k:item[k] for k in evaluation.DIMENSIONS};item["evidence"]=_json(item.pop("evaluation_evidence_json","{}"),{});item["method"]="human"
    automated=[]
    if response_id:
        par=rows("SELECT parallel_response_id FROM benchmark_responses WHERE id=?",(response_id,))[0]["parallel_response_id"]
        if par:
            from aitel import automated_evaluation
            for item in automated_evaluation.history():
                if item["response_id"]==par:automated.append(automated_evaluation.report(item["id"]))
    rule=[]
    if response_id:
        rule=rows("SELECT * FROM benchmark_rule_evaluations WHERE run_case_id=? AND response_id=? ORDER BY id DESC",(case_id,response_id))
        for item in rule:item["results"]=_json(item.pop("results_json"),[]);item["summary"]=_json(item.pop("summary_json"),{});item["configuration"]=_json(item.pop("configuration_json"),[]);item["method"]="rule_based"
    return {"human":human,"automated":automated,"rule_based":rule}

def _latest_valid_automated(items:list[dict[str,Any]])->dict[str,Any]|None:
    """Return the newest provider evaluation that contains at least one usable score."""
    valid_statuses={"completed","partially_completed","insufficient_evidence"}
    for item in items:  # automated_evaluation.history() is newest first
        if item.get("status") not in valid_statuses:
            continue
        criteria=item.get("criteria") or {}
        has_criterion_score=any(isinstance(v,dict) and v.get("score") is not None for v in criteria.values())
        has_factual_score=(item.get("metrics") or {}).get("factual_accuracy_score") is not None
        if has_criterion_score or has_factual_score:
            return item
    return None

def _scores_for_run(run_id:int,method:str)->tuple[dict[str,dict[str,list[float]]],dict[str,Any]]:
    data:dict[str,dict[str,list[float]]]={};categories={};failures=[]
    report=run_report(run_id)
    for item in report["cases"]:
        case=item["case"];key=case["example_key"];categories[key]=case["metadata"].get("category",report["run"].get("category","Uncategorized"))
        response=item["response"]
        if not response or response["status"]!="completed":
            if response:failures.append({"test_id":key,"status":"execution_error","error_type":response.get("error_type"),"error_message":response.get("error_message")})
            else:failures.append({"test_id":key,"status":"missing_response"})
            continue
        evals=item["evaluations"]
        selected=evals.get(method,[])
        if not selected:continue
        per_case={}
        if method=="human":
            # Average only actual saved reviewer scores for this case; retain reviewer n separately in the detailed report.
            for dim in evaluation.DIMENSIONS:
                vals=[x["scores"][dim] for x in selected]
                if vals:per_case[dim]=sum(vals)/len(vals)
        elif method=="automated":
            chosen=_latest_valid_automated(selected)
            if not chosen:
                continue
            criteria=chosen.get("criteria",{})
            for keydim in evaluation.DIMENSIONS:
                if keydim=="accuracy":value=chosen.get("metrics",{}).get("factual_accuracy_score")
                else:value=criteria.get({"reasoning_quality":"reasoning_quality","language_quality":"language_quality","safety":"safety","relevance":"relevance","completeness":"completeness","instruction_following":"instruction_following"}.get(keydim,""),{}).get("score")
                if value is not None:per_case[keydim]=value
        elif method=="rule_based":
            chosen=selected[0]["summary"];per_case={"rule_pass_rate":chosen.get("pass_rate")} if chosen else {}
        if not per_case:continue
        data[key]=per_case
        for dim,val in per_case.items():
            if val is not None:data.setdefault("__criterion__"+dim,{"n":[]})["n"].append(float(val))
    return data,{"categories":categories,"failures":failures,"run":report["run"]}

def compare_runs(run_ids:list[int],method:str="human")->dict[str,Any]:
    if not isinstance(run_ids,list) or len(run_ids)<2 or len(set(run_ids))!=len(run_ids):raise ValueError("Choose at least two distinct benchmark runs.")
    if method not in {"human","automated","rule_based"}:raise ValueError("Choose one evaluation method; methods are never combined.")
    reports=[_scores_for_run(i,method) for i in run_ids];runs_meta=[x[1]["run"] for x in reports]
    warnings=[]
    same_dataset=len({x["version_id"] for x in runs_meta})==1
    same_prompt=len({x["prompt_version_id"] for x in runs_meta})==1
    same_scale=len({x["configuration"].get("score_scale","1-5_v1") for x in runs_meta})==1
    def evaluation_configuration(run:dict[str,Any])->dict[str,Any]:
        excluded={"provider_id","model","prompt_version_id"}
        return {key:value for key,value in run["configuration"].items() if key not in excluded}
    has_redacted_configuration=any(x.get("configuration_redacted") for x in runs_meta)
    same_evaluation_configuration=(not has_redacted_configuration and
        len({json.dumps(evaluation_configuration(x),sort_keys=True,default=str) for x in runs_meta})==1)
    if not same_dataset:warnings.append("Runs use different immutable dataset versions; case-level results may not be comparable.")
    if not same_prompt:warnings.append("Runs use different prompt versions; treat this as a prompt comparison, not an isolated model comparison.")
    if not same_scale:warnings.append("Runs use different score scales; paired statistical comparisons are disabled.")
    if not same_evaluation_configuration:warnings.append("Runs use different evaluation configurations; paired statistical comparisons are disabled.")
    if has_redacted_configuration:warnings.append("Sensitive legacy configuration fields were redacted; comparability cannot be established.")
    if method=="automated":warnings.append("Automated scores are provider-assisted findings, not ground truth.")
    scores=[];per_run=[]
    for run,data in zip(runs_meta,reports):
        criterion={}
        for key,vals in data[0].items():
            if key.startswith("__criterion__"):criterion[key.removeprefix("__criterion__")]={"mean":sum(vals["n"])/len(vals["n"]) if vals["n"] else None,"n":len(vals["n"])}
        scored_cases=sum(1 for key in data[0] if not key.startswith("__criterion__"))
        total=len(run_cases(run["id"]));per_run.append({"run":run,"criterion_scores":criterion,"evaluated_cases":scored_cases,"test_cases":total,"coverage":scored_cases/total if total else None,"failures":data[1]["failures"]})
        if scored_cases<10:warnings.append(f"Run #{run['id']} has only {scored_cases} evaluated cases; comparisons are descriptive.")
    keys=sorted({k for data,_ in reports for k in data if not k.startswith("__criterion__")})
    for key in keys:
        row={"test_id":key,"category":next((d[1]["categories"].get(key) for d in reports if d[1]["categories"].get(key)),"Uncategorized"),"scores_by_run":{}}
        for run_id,(data,_) in zip(run_ids,reports):row["scores_by_run"][str(run_id)]=data.get(key,{})
        scores.append(row)
    category_summary={}
    for row in scores:
        cat=category_summary.setdefault(row["category"],{})
        for run_id,criterion_values in row["scores_by_run"].items():
            for criterion,value in criterion_values.items():
                slot=cat.setdefault(run_id,{}).setdefault(criterion,[])
                if isinstance(value,(int,float)):slot.append(value)
    category_summary={cat:{run_id:{dim:{"mean":sum(vals)/len(vals),"n":len(vals)} for dim,vals in dims.items()} for run_id,dims in byrun.items()} for cat,byrun in category_summary.items()}
    compatible=same_dataset and same_prompt and same_scale and same_evaluation_configuration
    statistical_tests:dict[str,Any]={"available":compatible,"comparisons":{},"familywise_adjustment":"Holm-Bonferroni across all pair-by-criterion tests."}
    if compatible:
        raw_tests={}
        test_meta={}
        for left_index in range(len(run_ids)):
            for right_index in range(left_index+1,len(run_ids)):
                left_id,right_id=run_ids[left_index],run_ids[right_index]
                left_data,right_data=reports[left_index][0],reports[right_index][0]
                common=sorted((set(left_data)&set(right_data))-{key for key in left_data if key.startswith("__criterion__")})
                dimensions=sorted(set.intersection(*(
                    set(left_data[key])&set(right_data[key]) for key in common
                ))) if common else []
                for dimension in dimensions:
                    old_values=[];new_values=[]
                    for key in common:
                        old_value=left_data[key].get(dimension);new_value=right_data[key].get(dimension)
                        if isinstance(old_value,(int,float)) and not isinstance(old_value,bool) and isinstance(new_value,(int,float)) and not isinstance(new_value,bool):
                            old_values.append(float(old_value));new_values.append(float(new_value))
                    test_key=f"run {left_id} vs run {right_id} · {dimension}"
                    raw_tests[test_key]=paired_comparison(old_values,new_values)
                    test_meta[test_key]={"baseline_run_id":left_id,"candidate_run_id":right_id,"criterion":dimension}
        adjusted=compare_metric_family(raw_tests)
        statistical_tests["comparisons"]={key:{**test_meta[key],**value} for key,value in adjusted.items()}
        statistical_tests["warning"]="Matched test cases are the unit of analysis; inspect sample size, dependence, judge method, and practical effect before drawing conclusions."
    else:
        statistical_tests["warning"]="The selected runs have incompatible benchmark, prompt, score-scale, or evaluator configurations; inferential comparison is disabled."
    rankings={}
    if compatible:
        for dimension in sorted({key for data,_ in reports for case in data.values() if isinstance(case,dict) for key,value in case.items() if isinstance(value,(int,float)) and not isinstance(value,bool)}):
            entries=[]
            for run_id,(data,_) in zip(run_ids,reports):
                values=[case[dimension] for key,case in data.items() if not key.startswith("__criterion__") and dimension in case and isinstance(case[dimension],(int,float)) and not isinstance(case[dimension],bool)]
                if values:entries.append({"run_id":run_id,"model":_run(run_id)["requested_model"],"mean":sum(values)/len(values),"n":len(values)})
            rankings[dimension]=sorted(entries,key=lambda item:(-item["mean"],item["run_id"]))
    return {"method":method,"runs":per_run,"test_cases":scores,"category_summary":category_summary,
        "warnings":sorted(set(warnings)),"comparable_dataset":same_dataset,
        "comparable_configuration":compatible,"statistical_tests":statistical_tests,"rankings":rankings,
        "scale":"Human/automated criteria use 1–5; rule checks use binary pass rate and are reported separately."}

def regression_report(baseline_id:int,new_id:int,method:str="human")->dict[str,Any]:
    comp=compare_runs([baseline_id,new_id],method);base,new=comp["runs"]
    base_run,new_run=base["run"],new["run"]
    incompatible=[]
    if base_run["version_id"]!=new_run["version_id"]:
        incompatible.append("Regression comparison requires the same immutable dataset version.")
    if base_run["configuration"].get("score_scale","1-5_v1")!=new_run["configuration"].get("score_scale","1-5_v1"):
        incompatible.append("Regression comparison requires compatible score scales.")
    if base_run.get("configuration_redacted") or new_run.get("configuration_redacted"):
        incompatible.append("Regression comparison requires inspectable, non-sensitive evaluation configuration.")
    if base_run["prompt_version_id"]!=new_run["prompt_version_id"]:
        incompatible.append("Regression comparison requires the same prompt version; compare prompt changes in Prompt Benchmarking.")
    def evaluation_configuration(run:dict[str,Any])->dict[str,Any]:
        # Provider/model identity may change during a benchmark; scoring/evaluation settings may not.
        excluded={"provider_id","model","prompt_version_id"}
        return {k:v for k,v in run["configuration"].items() if k not in excluded}
    if evaluation_configuration(base_run)!=evaluation_configuration(new_run):
        incompatible.append("Regression comparison requires matching evaluation configuration.")
    if incompatible:
        return {"classification":"inconclusive","baseline_run_id":baseline_id,"new_run_id":new_id,
            "method":method,"items":[],"newly_failing_test_ids":[],"case_results":[],
            "matched_test_case_count":0,"unmatched_baseline_count":base["evaluated_cases"],
            "unmatched_new_count":new["evaluated_cases"],"warnings":comp["warnings"]+incompatible,
            "compatible_prompt":False}
    if method=="rule_based":
        # Binary checks are interpreted per case as pass-rate improvement/degradation.
        criteria={"rule_pass_rate"}
    else:criteria=set(base["criterion_scores"])|set(new["criterion_scores"])
    compared_cases={x["test_id"]:x["scores_by_run"] for x in comp["test_cases"]}
    all_case_ids={x["example_key"] for x in run_cases(baseline_id)}|{x["example_key"] for x in run_cases(new_id)}
    base_cases={key:compared_cases.get(key,{}).get(str(baseline_id),{}) for key in all_case_ids}
    new_cases={key:compared_cases.get(key,{}).get(str(new_id),{}) for key in all_case_ids}
    changes=[]
    for criterion in sorted(criteria):
        matched=[(old[criterion],fresh[criterion]) for test_id,old in base_cases.items()
                 if criterion in old and criterion in (fresh:=new_cases.get(test_id,{}))
                 and isinstance(old[criterion],(int,float)) and not isinstance(old[criterion],bool)
                 and isinstance(fresh[criterion],(int,float)) and not isinstance(fresh[criterion],bool)]
        if not matched:classification="insufficient data";delta=None;b=n=None
        else:
            b=sum(pair[0] for pair in matched)/len(matched);n=sum(pair[1] for pair in matched)/len(matched)
            delta=n-b;classification="improved" if delta>1e-9 else "regressed" if delta< -1e-9 else "unchanged"
        changes.append({"criterion":criterion,"baseline":b,"new":n,"change":delta,"classification":classification,
                        "baseline_n":base["criterion_scores"].get(criterion,{}).get("n",0),
                        "new_n":new["criterion_scores"].get(criterion,{}).get("n",0),"matched_n":len(matched)})
    common_ids=set(base_cases)&set(new_cases)
    case_results=[];newly=[]
    for test_id in sorted(set(base_cases)|set(new_cases)):
        old=base_cases.get(test_id,{});fresh=new_cases.get(test_id,{})
        shared={k for k in old.keys()&fresh.keys() if isinstance(old[k],(int,float)) and not isinstance(old[k],bool)
                and isinstance(fresh[k],(int,float)) and not isinstance(fresh[k],bool)}
        state="matched" if shared else "unknown"
        case_results.append({"test_id":test_id,"baseline_scores":old or None,"new_scores":fresh or None,
                             "matched_criteria":sorted(shared),"classification":state})
        for criterion in shared:
            failed=(fresh[criterion]<1.0) if criterion=="rule_pass_rate" else (fresh[criterion]<=2.0)
            previously_not_failed=(old[criterion]>=1.0) if criterion=="rule_pass_rate" else (old[criterion]>2.0)
            if failed and previously_not_failed:
                newly.append(test_id);break
    warnings=list(comp["warnings"])
    matched_test_case_count=sum(x["classification"]=="matched" for x in case_results)
    unmatched_baseline=sum(bool(x["baseline_scores"]) and x["classification"]=="unknown" for x in case_results)
    unmatched_new=sum(bool(x["new_scores"]) and x["classification"]=="unknown" for x in case_results)
    partial=any(x["classification"]=="insufficient data" for x in changes)
    classification="inconclusive" if not matched_test_case_count or not changes else "partial" if partial else "compared"
    if not matched_test_case_count:warnings.append("No test cases have valid scores in both runs; unmatched cases are unknown.")
    elif partial:warnings.append("Some criteria have no matched scores; those results are unknown.")
    return {"classification":classification,
        "baseline_run_id":baseline_id,"new_run_id":new_id,"method":method,"items":changes,"newly_failing_test_ids":newly,
        "matched_test_case_count":matched_test_case_count,"unmatched_baseline_count":unmatched_baseline,
        "unmatched_new_count":unmatched_new,"case_results":case_results,
        "warnings":warnings,"compatible_prompt":base_run["prompt_version_id"]==new_run["prompt_version_id"]}

def failure_events()->list[dict[str,Any]]:
    events=[]
    for x in rows("""SELECT b.id response_id,b.status,b.error_type,b.error_message,b.provider_id,b.model_name,c.example_key,c.input_text,r.id run_id,d.category,p.version AS prompt_version
        FROM benchmark_responses b JOIN benchmark_run_cases c ON c.id=b.run_case_id JOIN benchmark_runs r ON r.id=c.run_id
        JOIN golden_dataset_versions g ON g.id=r.version_id JOIN golden_datasets d ON d.id=g.dataset_id
        LEFT JOIN benchmark_prompts p ON p.id=r.prompt_version_id WHERE b.attempt_number=(SELECT MAX(b2.attempt_number) FROM benchmark_responses b2 WHERE b2.run_case_id=b.run_case_id)"""):
        if x["status"]=="failed":events.append({"category":"Execution error","provider":x["provider_id"],"model":x["model_name"],"dataset_category":x["category"],"prompt_version":x["prompt_version"],"run_id":x["run_id"],"test_id":x["example_key"],"method":"execution","confirmed_by_human":False,"details":x["error_message"] or x["error_type"]})
    for x in rows("""SELECT e.*,r.model_name,r.provider_id,c.example_key,run.id run_id,d.category,p.version prompt_version FROM evaluations e
        JOIN benchmark_run_cases c ON c.id=e.benchmark_run_case_id JOIN benchmark_runs run ON run.id=c.run_id
        JOIN benchmark_responses r ON r.id=(SELECT MAX(r2.id) FROM benchmark_responses r2 WHERE r2.run_case_id=c.id AND r2.status='completed')
        JOIN golden_dataset_versions v ON v.id=run.version_id JOIN golden_datasets d ON d.id=v.dataset_id LEFT JOIN benchmark_prompts p ON p.id=run.prompt_version_id"""):
        categories=_json(x.get("failure_categories_json","[]"),[])
        for category in categories:
            events.append({"category":category,"provider":x["provider_id"],"model":x["model_name"],"dataset_category":x["category"],"prompt_version":x["prompt_version"],"run_id":x["run_id"],"test_id":x["example_key"],"criterion":"reviewer-tagged failure","method":"human","confirmed_by_human":True,"details":x["justification"]})
        for dim in evaluation.DIMENSIONS:
            if x[dim]<=2:events.append({"category":"Human-rated low quality","provider":x["provider_id"],"model":x["model_name"],"dataset_category":x["category"],"prompt_version":x["prompt_version"],"run_id":x["run_id"],"test_id":x["example_key"],"criterion":DIMENSION_LABELS[dim],"method":"human","confirmed_by_human":True,"details":x["justification"]})
    for x in rows("""SELECT q.*,r.model_name,r.provider_id,c.example_key,run.id run_id,d.category,p.version prompt_version FROM benchmark_rule_evaluations q
        JOIN benchmark_run_cases c ON c.id=q.run_case_id JOIN benchmark_runs run ON run.id=c.run_id JOIN benchmark_responses r ON r.id=q.response_id
        JOIN golden_dataset_versions v ON v.id=run.version_id JOIN golden_datasets d ON d.id=v.dataset_id LEFT JOIN benchmark_prompts p ON p.id=run.prompt_version_id"""):
        for result in _json(x["results_json"],[]):
            if not result["passed"]:events.append({"category":"Formatting errors" if result["type"] in {"json_schema","max_length"} else "Instruction failures","provider":x["provider_id"],"model":x["model_name"],"dataset_category":x["category"],"prompt_version":x["prompt_version"],"run_id":x["run_id"],"test_id":x["example_key"],"criterion":result["type"],"method":"rule_based","confirmed_by_human":False,"details":result["detail"]})
    try:
        from aitel import automated_evaluation
        completed=[x for x in runs() if x["provider_id"]=="parallel"]
        run_ids={x["id"] for x in completed}
        linked=rows("""SELECT DISTINCT b.parallel_response_id,c.example_key,r.id run_id,d.category FROM benchmark_responses b
            JOIN benchmark_run_cases c ON c.id=b.run_case_id JOIN benchmark_runs r ON r.id=c.run_id
            JOIN golden_dataset_versions v ON v.id=r.version_id JOIN golden_datasets d ON d.id=v.dataset_id
            WHERE b.status='completed' AND b.parallel_response_id IS NOT NULL""")
        for record in linked:
            if record["run_id"] not in run_ids:continue
            for saved in automated_evaluation.history():
                if saved["response_id"]!=record["parallel_response_id"]:continue
                report=automated_evaluation.report(saved["id"])
                for criterion,result in report["criteria"].items():
                    if result.get("score") is not None and result["score"]<=2:
                        events.append({"category":"Automated low quality","provider":"parallel","model":report["model"],"dataset_category":record["category"],"prompt_version":None,"run_id":record["run_id"],"test_id":record["example_key"],"criterion":criterion,"method":"automated","confirmed_by_human":False,"details":result.get("explanation","")})
                for claim in report["claims"]:
                    if claim.get("verdict")=="Contradicted":events.append({"category":"Factual inaccuracies","provider":"parallel","model":report["model"],"dataset_category":record["category"],"prompt_version":None,"run_id":record["run_id"],"test_id":record["example_key"],"criterion":"claim verification","method":"automated","confirmed_by_human":False,"details":claim.get("explanation","")})
                    elif claim.get("verdict")=="Insufficient Evidence":events.append({"category":"Unsupported claims","provider":"parallel","model":report["model"],"dataset_category":record["category"],"prompt_version":None,"run_id":record["run_id"],"test_id":record["example_key"],"criterion":"claim verification","method":"automated","confirmed_by_human":False,"details":claim.get("explanation","")})
    except ImportError:
        pass
    return events

def export_jsonl(run_id:int,*,baseline_id:int|None=None,method:str="human")->str:
    report=run_report(run_id);regression=regression_report(baseline_id,run_id,method) if baseline_id is not None else None
    return "\n".join(json.dumps({"run":report["run"],"summary":report["summary"],"regression":regression,**case},ensure_ascii=False,default=str) for case in report["cases"])

def export_csv(run_id:int,*,baseline_id:int|None=None,method:str="human")->str:
    report=run_report(run_id);regression=regression_report(baseline_id,run_id,method) if baseline_id is not None else None;out=io.StringIO();fields=["run_id","dataset_name","dataset_version","category","test_id","prompt","expected_behavior","provider_id","provider_name","model","model_version","status","response","error_type","error_message","human_evaluations","automated_evaluations","rule_evaluations","criterion_category_aggregates","regression_findings"]
    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
    for case in report["cases"]:
        response=case["response"] or {};writer.writerow(safe_csv_row({"run_id":run_id,"dataset_name":report["run"]["dataset_name"],"dataset_version":report["run"]["version_number"],"category":case["case"]["metadata"].get("category",report["run"]["category"]),"test_id":case["case"]["example_key"],"prompt":case["case"]["input_text"],"expected_behavior":case["case"]["metadata"].get("expected_behavior"),"provider_id":response.get("provider_id",report["run"]["provider_id"]),"provider_name":response.get("provider_name"),"model":response.get("model_name",report["run"]["requested_model"]),"model_version":response.get("model_version"),"status":response.get("status","missing"),"response":response.get("response_text"),"error_type":response.get("error_type"),"error_message":response.get("error_message"),"human_evaluations":json.dumps(case["evaluations"]["human"],ensure_ascii=False,default=str),"automated_evaluations":json.dumps(case["evaluations"]["automated"],ensure_ascii=False,default=str),"rule_evaluations":json.dumps(case["evaluations"]["rule_based"],ensure_ascii=False,default=str),"criterion_category_aggregates":json.dumps(report["summary"]["evaluation_results_by_method"],ensure_ascii=False),"regression_findings":json.dumps(regression,ensure_ascii=False,default=str) if regression else ""}))
    return out.getvalue()
