"""Blinded calibration attempts bound to an immutable approved dataset version."""
from __future__ import annotations
import json
from collections import Counter,defaultdict
from typing import Any
from aitel.db import audit_in,connection,rows
from aitel import training_ops

def _canonical(value:Any)->str:
    if isinstance(value,dict) and set(value)=={"label"}:value=value["label"]
    if isinstance(value,str):return value.strip().casefold()
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def start_attempt(evaluator_name:str,version_id:int,identity_type:str="named_label")->int:
    with connection() as c:
        version=c.execute("SELECT * FROM golden_dataset_versions WHERE id=?",(version_id,)).fetchone()
        if not version or version["status"] not in {"approved","approved_demo"}: raise ValueError("Calibration requires an approved dataset version.")
        examples=c.execute("SELECT id FROM golden_version_examples WHERE version_id=? ORDER BY example_key",(version_id,)).fetchall()
        if not examples:raise ValueError("Calibration version contains no examples.")
        unlabeled=c.execute("SELECT COUNT(*) FROM golden_version_examples WHERE version_id=? AND json_type(reference_label_json)='null'",(version_id,)).fetchone()[0]
        if unlabeled:raise ValueError("Calibration requires reference labels for every example; benchmark cases may have optional references.")
        evaluator_id=training_ops._ensure(c,evaluator_name,identity_type)
        number=int(c.execute("SELECT COALESCE(MAX(attempt_number),0)+1 FROM calibration_attempts WHERE evaluator_id=? AND version_id=?",(evaluator_id,version_id)).fetchone()[0])
        cur=c.execute("INSERT INTO calibration_attempts(evaluator_id,version_id,attempt_number) VALUES(?,?,?)",(evaluator_id,version_id,number)); aid=int(cur.lastrowid)
        for example in examples:c.execute("INSERT INTO calibration_responses(attempt_id,version_example_id) VALUES(?,?)",(aid,int(example["id"])))
        audit_in(c,evaluator_name.strip(),"started","calibration_attempt",aid,{"version_id":version_id,"attempt_number":number})
    return aid

def _base(attempt_id:int)->dict[str,Any]|None:
    data=rows("""SELECT a.*,e.display_name AS evaluator_name,e.evaluator_key,v.version_number,v.status AS version_status,v.guideline_text,v.label_schema_json,
        d.name AS dataset_name,d.category,d.id AS dataset_id FROM calibration_attempts a JOIN evaluator_profiles e ON e.id=a.evaluator_id
        JOIN golden_dataset_versions v ON v.id=a.version_id JOIN golden_datasets d ON d.id=v.dataset_id WHERE a.id=?""",(attempt_id,))
    if not data:return None
    x=data[0];x["score"]=_load(x.pop("score_json"),{});x["label_schema"]=_load(x.pop("label_schema_json"),{});return x

def _load(raw:str,default:Any)->Any:
    try:return json.loads(raw)
    except (TypeError,json.JSONDecodeError):return default

def attempt(attempt_id:int,*,show_feedback:bool=False,record_review:bool=False)->dict[str,Any]|None:
    base=_base(attempt_id)
    if not base:return None
    if show_feedback and base["status"]=="in_progress":raise ValueError("Reference labels remain hidden until all answers are submitted.")
    if show_feedback and record_review and base["status"]=="submitted":
        with connection() as c:
            c.execute("UPDATE calibration_attempts SET status='reviewed' WHERE id=? AND status='submitted'",(attempt_id,))
            audit_in(c,base["evaluator_name"],"reviewed_feedback","calibration_attempt",attempt_id,{"version_id":base["version_id"]})
        base=_base(attempt_id)
    data=rows("""SELECT r.id AS response_id,r.answer_json,r.notes,r.submitted_at,e.id AS version_example_id,e.example_key,e.input_text,e.reference_label_json,e.evidence,e.explanation,e.provenance_type,e.provenance_details
        FROM calibration_responses r JOIN golden_version_examples e ON e.id=r.version_example_id WHERE r.attempt_id=? ORDER BY e.example_key""",(attempt_id,))
    examples=[]
    for x in data:
        row={k:x[k] for k in ("response_id","answer_json","notes","submitted_at","version_example_id","example_key","input_text")}
        row["answer"]=_load(row.pop("answer_json"),None)
        if show_feedback:
            row.update({"reference_label":_load(x["reference_label_json"],None),"evidence":x["evidence"],"reference_explanation":x["explanation"],"provenance_type":x["provenance_type"],"provenance_details":x["provenance_details"],"correct":_canonical(row["answer"])==_canonical(_load(x["reference_label_json"],None)) if row["answer"] is not None else False})

        examples.append(row)
    base["examples"]=examples;return base

def submit(attempt_id:int,answers:dict[int,dict[str,str]])->dict[str,Any]:
    base=_base(attempt_id)
    if not base or base["status"]!="in_progress":raise ValueError("Calibration attempt is not accepting answers.")
    required={x["response_id"] for x in attempt(attempt_id)["examples"]}
    if not isinstance(answers,dict) or set(answers)!=required:raise ValueError("Submit exactly one answer for every calibration example.")
    normalized={}
    for rid,payload in answers.items():
        answer=payload.get("answer") if isinstance(payload,dict) else None; note=payload.get("notes","") if isinstance(payload,dict) else ""
        if not isinstance(answer,str) or not answer.strip() or len(answer)>10000:raise ValueError("Each calibration label is required and must be under 10,000 characters.")
        try:value=json.loads(answer)
        except json.JSONDecodeError:value=answer.strip()
        normalized[rid]=(json.dumps(value,ensure_ascii=False,sort_keys=True),str(note or "").strip()[:5000])
    with connection() as c:
        for rid,(answer,note) in normalized.items():c.execute("UPDATE calibration_responses SET answer_json=?,notes=?,submitted_at=CURRENT_TIMESTAMP WHERE id=? AND attempt_id=?",(answer,note,rid,attempt_id))
        # Compute only after all responses are committed; reference labels are never part of the pre-submit view.
        targets=c.execute("SELECT r.answer_json,e.reference_label_json FROM calibration_responses r JOIN golden_version_examples e ON e.id=r.version_example_id WHERE r.attempt_id=?",(attempt_id,)).fetchall()
        correct=sum(_canonical(_load(x["answer_json"],None))==_canonical(_load(x["reference_label_json"],None)) for x in targets)
        total=len(targets); by_label=defaultdict(lambda:[0,0]); confusion=defaultdict(Counter)
        for x in targets:
            expected=_canonical(_load(x["reference_label_json"],None));predicted=_canonical(_load(x["answer_json"],None));by_label[expected][1]+=1;by_label[expected][0]+=int(expected==predicted);confusion[expected][predicted]+=1
        result={"correct_count":correct,"total_count":total,"accuracy":correct/total if total else None,
            "per_reference_label":{k:{"correct":v[0],"total":v[1],"accuracy":v[0]/v[1] if v[1] else None} for k,v in by_label.items()},
            "confusion_matrix":{k:dict(v) for k,v in confusion.items()},"demo_only":base["version_status"]=="approved_demo"}
        c.execute("UPDATE calibration_attempts SET status='submitted',score_json=?,submitted_at=CURRENT_TIMESTAMP WHERE id=? AND status='in_progress'",(json.dumps(result,ensure_ascii=False),attempt_id))
        audit_in(c,base["evaluator_name"],"submitted","calibration_attempt",attempt_id,{"version_id":base["version_id"],"correct_count":correct,"total_count":total,"demo_only":result["demo_only"]})
    return {"attempt_id":attempt_id,"score":result,"dataset_version":base["version_number"],"dataset_name":base["dataset_name"],"dataset_status":base["version_status"]}

def history(evaluator_id:int|None=None)->list[dict[str,Any]]:
    q="""SELECT a.*,e.display_name,e.evaluator_key,v.version_number,v.status AS version_status,d.name AS dataset_name,d.category
        FROM calibration_attempts a JOIN evaluator_profiles e ON e.id=a.evaluator_id JOIN golden_dataset_versions v ON v.id=a.version_id JOIN golden_datasets d ON d.id=v.dataset_id""";args=()
    if evaluator_id is not None:q+=" WHERE evaluator_id=?";args=(evaluator_id,)
    data=rows(q+" ORDER BY a.id DESC",args)
    for x in data:x["score"]=_load(x.pop("score_json"),{})
    return data

def report(attempt_id:int,*,reveal:bool=True)->dict[str,Any]:
    item=attempt(attempt_id,show_feedback=reveal)
    if not item:raise ValueError("Calibration attempt not found.")
    return item
