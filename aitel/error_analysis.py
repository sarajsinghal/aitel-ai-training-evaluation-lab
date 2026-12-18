"""Evidence-derived error events from stored ratings, tags, verification, and QC."""
from __future__ import annotations
import json
import csv,io
from collections import Counter
from typing import Any
from aitel.db import rows
from aitel.csv_safety import safe_csv_rows
from aitel import quality_studio, language_studio, taxonomy

ERROR_TYPES=("Factual inaccuracies","Unsupported claims","Instruction-following failures","Language errors","Translation errors",
             "Incorrect sentiment","Incorrect intent","Entity recognition errors","Safety classification errors",
             "Inconsistent annotation","Missing evidence","Poor justification","Calibration reference mismatch",
             "Incorrect label","Missing label","Incorrect language identification","Code-switching errors",
             "Meaning distortion","Grammar errors","Spelling errors","Formatting inconsistency","Guideline violation","Other")

def _event(category:str,module:str,record_id:int,task_type:str,evaluator:str,dataset:str|None,severity:str,status:str,details:str,canonical_code:str|None=None)->dict[str,Any]:
    return {"error_category":category,"canonical_error_code":canonical_code or "","source_module":module,"source_record_id":record_id,"task_type":task_type or "Unspecified",
        "evaluator":evaluator or "Unspecified","dataset":dataset or "Unlinked","severity":severity,"correction_status":status,"details":details}

def collect()->list[dict[str,Any]]:
    events=[]
    dataset_names={int(d["id"]):d["name"] for d in rows("SELECT id,name FROM annotation_datasets")}
    for a in quality_studio.annotation_history():
        ds_name=dataset_names.get(int(a["dataset_id"])) if a.get("dataset_id") is not None else None
        for tag in a["error_categories"]:
            category=taxonomy.map_to_error_analysis_type(tag,task_type=a["task_type"])
            code=taxonomy.normalize_error_category(tag) if taxonomy.is_supported_error_category(tag) else ""
            events.append(_event(category,"quality_annotation",a["id"],a["task_type"],a["annotator"],ds_name,"medium","recorded_by_annotator",tag,code))
        if not a["evidence"].strip():events.append(_event("Missing evidence","quality_annotation",a["id"],a["task_type"],a["annotator"],ds_name,"medium","open","No evidence text was supplied.","guideline_violation"))
    for review in language_studio.history():
        ds_name=review.get("dataset_name") or (dataset_names.get(int(review["dataset_id"])) if review.get("dataset_id") is not None else None)
        sev=taxonomy.map_language_severity(review.get("severity"))
        for tag in review["issue_categories"]:
            category=taxonomy.map_to_error_analysis_type(tag,task_type=review["direction"])
            code=taxonomy.normalize_error_category(tag) if taxonomy.is_supported_error_category(tag) else ""
            events.append(_event(category,"language_review",review["id"],review["direction"],review["evaluator"],ds_name,sev,"recorded_by_reviewer",tag,code))
        for dim,det in review.get("dimension_details",{}).items():
            err_cat=str(det.get("error_category") or "").strip()
            if not err_cat:
                continue
            category=taxonomy.map_to_error_analysis_type(err_cat,task_type=review["direction"])
            code=taxonomy.normalize_error_category(err_cat) if taxonomy.is_supported_error_category(err_cat) else ""
            events.append(_event(category,"language_review",review["id"],review["direction"],review["evaluator"],ds_name,sev,"dimension_detail",f"{dim}: {err_cat}",code))
    for qr in quality_studio.qa_review_history():
        if qr["decision"] not in {"rejected","correction_required"}:
            continue
        tags=qr["error_categories"] or ["guideline_violation"]
        for tag in tags:
            category=taxonomy.map_to_error_analysis_type(tag)
            code=taxonomy.normalize_error_category(tag) if taxonomy.is_supported_error_category(tag) else ""
            events.append(_event(category,qr["target_type"],qr["target_id"],"QA review",qr["qa_reviewer"],None,qr.get("severity") or "major",qr["decision"],qr["reviewer_comments"] or tag,code))
    for claim in rows("""SELECT c.*,p.prompt,e.id AS evaluation_id,e.status AS run_status FROM automated_claims c
        JOIN automated_evaluations e ON e.id=c.evaluation_id JOIN parallel_responses p ON p.id=e.response_id"""):
        if claim["verdict"]=="Contradicted":events.append(_event("Factual inaccuracies","automated_claim",claim["id"],"Automated factuality check","Parallel-assisted evaluator",None,"high","automated_finding",claim["claim_text"]))
        elif claim["verdict"]=="Insufficient Evidence":events.append(_event("Unsupported claims","automated_claim",claim["id"],"Automated factuality check","Parallel-assisted evaluator",None,"medium","automated_finding",claim["claim_text"]))
    score_map={"accuracy":"Factual inaccuracies","relevance":"Instruction-following failures","completeness":"Instruction-following failures","instruction_following":"Instruction-following failures","reasoning_quality":"Unsupported claims","language_quality":"Language errors","safety":"Safety classification errors"}
    for record in rows("SELECT id,criteria_json FROM automated_evaluations WHERE status IN ('completed','partially_completed','insufficient_evidence')"):
        try:criteria=json.loads(record["criteria_json"])
        except Exception:criteria={}
        for key,value in criteria.items():
            if key in score_map and value.get("score") in {1,2}:
                events.append(_event(score_map[key],"automated_evaluation",record["id"],key,"Parallel-assisted evaluator",None,"high" if value["score"]==1 else "medium","automated_low_score",value.get("explanation","")))
    for d in quality_studio.agreement_report()["disagreements"]:
        events.append(_event("Inconsistent annotation","quality_example",d["example"]["id"],d["example"]["task_type"],"Multiple annotators",None,"medium","awaiting_adjudication",f"{d['annotator_a']['primary_label']} vs {d['annotator_b']['primary_label']}"))
    for v in rows("SELECT p.*,t.description FROM physical_error_records p JOIN video_tasks t ON t.id=p.task_id"):
        events.append(_event("Inconsistent annotation","video_error",v["id"],v["category"],v["annotator"],None,v["severity"].casefold(),"recorded_video_finding",v["reason"]))
    for v in rows("SELECT r.*,e.evaluator,e.task_id FROM video_review_records r JOIN video_evaluations e ON e.id=r.evaluation_id WHERE r.disagreement=1"):
        events.append(_event("Inconsistent annotation","video_review",v["id"],"Video evaluation",v["reviewer"],None,"medium","review_disagreement",v["correction"] or v["notes"]))
    for flag in rows("SELECT * FROM quality_flags WHERE flagged_by<>'quality-control-engine'"):
        cat="Missing evidence" if "evidence" in flag["code"] else "Inconsistent annotation" if "disagreement" in flag["code"] or "duplicate" in flag["code"] else "Poor justification" if "justification" in flag["code"] else "Other"
        events.append(_event(cat,flag["source_module"],flag["source_record_id"],flag["source_module"],flag["flagged_by"],None,flag["severity"],flag["status"],flag["description"]))
    # Wrong calibration decisions are tied to the immutable dataset version that supplied the reference.
    for x in rows("""SELECT a.id AS attempt_id,a.evaluator_id,a.version_id,e.example_key,r.answer_json,e.reference_label_json,d.name,d.category,p.display_name
        FROM calibration_attempts a JOIN evaluator_profiles p ON p.id=a.evaluator_id JOIN golden_dataset_versions v ON v.id=a.version_id
        JOIN golden_datasets d ON d.id=v.dataset_id JOIN calibration_responses r ON r.attempt_id=a.id JOIN golden_version_examples e ON e.id=r.version_example_id
        WHERE a.status IN ('submitted','reviewed') AND e.reference_label_json<>COALESCE(r.answer_json,'')"""):
        # Canonical comparison uses the saved score report rather than comparing serialized JSON text.
        try:
            score=json.loads(rows("SELECT score_json FROM calibration_attempts WHERE id=?",(x["attempt_id"],))[0]["score_json"])
            if score.get("confusion_matrix"):
                # Report the mismatch only when this prediction differs after JSON normalization.
                from aitel.calibration import _canonical
                if _canonical(json.loads(x["answer_json"]))==_canonical(json.loads(x["reference_label_json"])):continue
        except Exception:pass
        events.append(_event("Calibration reference mismatch","calibration_attempt",x["attempt_id"],x["category"],x["display_name"],x["name"],"medium","feedback_available",x["example_key"]))
    from aitel import benchmarking
    for failure in benchmarking.failure_events():
        events.append({**_event(failure["category"],"benchmark_response",failure["run_id"],failure["dataset_category"],failure["provider"]+" / "+failure["model"],None,"high" if failure["method"]=="execution" else "medium", "human_confirmed" if failure["confirmed_by_human"] else "automated_or_rule_finding", failure["details"]),
            "provider":failure["provider"],"model":failure["model"],"prompt_version":failure["prompt_version"],"criterion":failure.get("criterion"),"benchmark_run_id":failure["run_id"],"method":failure["method"],"confirmed_by_human":failure["confirmed_by_human"],"test_id":failure["test_id"]})
    return events

def report(*,category:str|None=None,task_type:str|None=None,evaluator:str|None=None,dataset:str|None=None,severity:str|None=None,status:str|None=None)->dict[str,Any]:
    data=collect()
    filters={"error_category":category,"task_type":task_type,"evaluator":evaluator,"dataset":dataset,"severity":severity,"correction_status":status}
    for key,value in filters.items():
        if value and value!="All":data=[x for x in data if x[key]==value]
    count=Counter(x["error_category"] for x in data);bytask=Counter(x["task_type"] for x in data);byevaluator=Counter(x["evaluator"] for x in data);bydataset=Counter(x["dataset"] for x in data);byseverity=Counter(x["severity"] for x in data);bycorrection=Counter(x["correction_status"] for x in data)
    return {"event_count":len(data),"events":data,"by_category":dict(count),"by_canonical_code":dict(Counter(x["canonical_error_code"] for x in data if x.get("canonical_error_code"))),"by_task_type":dict(bytask),"by_evaluator":dict(byevaluator),"by_dataset":dict(bydataset),"by_severity":dict(byseverity),"by_correction_status":dict(bycorrection),
        "by_provider":dict(Counter(x.get("provider","Unspecified") for x in data if x.get("provider"))),"by_model":dict(Counter(x.get("model","Unspecified") for x in data if x.get("model"))),
        "by_prompt_version":dict(Counter(str(x.get("prompt_version") or "Unversioned") for x in data if x.get("source_module")=="benchmark_response")),
        "by_criterion":dict(Counter(x.get("criterion","Unspecified") for x in data if x.get("criterion"))),"by_benchmark_run":dict(Counter(str(x.get("benchmark_run_id")) for x in data if x.get("benchmark_run_id"))),
        "human_confirmed":sum(bool(x.get("confirmed_by_human")) for x in data),"automated_or_rule_findings":sum(x.get("source_module")=="benchmark_response" and not x.get("confirmed_by_human",False) for x in data)}

def export_jsonl(**filters)->str:return "\n".join(json.dumps(x,ensure_ascii=False) for x in report(**filters)["events"])
def export_csv(**filters)->str:
    data=report(**filters)["events"];out=io.StringIO();fields=list(data[0]) if data else ["error_category","canonical_error_code","source_module","source_record_id","task_type","evaluator","dataset","severity","correction_status","details"]
    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader();writer.writerows(safe_csv_rows(data));return out.getvalue()
