"""Deterministic quality checks and an auditable review queue over saved records."""
from __future__ import annotations
import json
from collections import defaultdict
from typing import Any
from aitel.db import audit_in,connection,rows
from aitel import quality_studio,automated_evaluation,language_studio,taxonomy
from aitel.training_ops import _ensure

def _valid_json(value:str)->bool:
    try:json.loads(value);return True
    except (TypeError,json.JSONDecodeError):return False

def run_checks(actor:str)->dict[str,int]:
    if not actor.strip():raise ValueError("Quality-check operator label is required.")
    flags=[]
    for x in rows("SELECT id,status,label,notes FROM tasks"):
        if x["status"]!="Complete":flags.append(("legacy_task",x["id"],"missing_annotation","Legacy task is not complete.","medium"))
        elif not (x["label"] or "").strip():flags.append(("legacy_task",x["id"],"invalid_label","Completed task has no label.","high"))
        if x["status"]=="Complete" and not (x["notes"] or "").strip():flags.append(("legacy_task",x["id"],"incomplete_justification","Completed task has no annotation notes or justification.","low"))
    dups=rows("SELECT lower(trim(prompt)) AS content,task_type,language,GROUP_CONCAT(id) AS ids,COUNT(*) n FROM tasks GROUP BY lower(trim(prompt)),task_type,language HAVING COUNT(*)>1")
    for group in dups:
        for rid in map(int,group["ids"].split(",")):flags.append(("legacy_task",rid,"duplicate_record","Duplicate task text/type/language group detected.","medium"))
    real_examples=rows("SELECT id,expected_annotators FROM quality_examples WHERE is_demo=0")
    for ex in real_examples:
        complete=rows("SELECT COUNT(DISTINCT lower(trim(annotator))) n FROM quality_annotations WHERE example_id=? AND status='complete'",(ex["id"],))[0]["n"]
        if complete==0:flags.append(("quality_example",ex["id"],"missing_annotation","No completed human annotation exists for this real example.","medium"))
        elif complete<ex["expected_annotators"]:flags.append(("quality_example",ex["id"],"pending_review","Fewer distinct completed reviews than requested.","low"))
    anns=rows("""SELECT a.* FROM quality_annotations a WHERE a.status='complete'
        AND a.version=(SELECT MAX(a2.version) FROM quality_annotations a2 WHERE a2.example_id=a.example_id AND lower(trim(a2.annotator))=lower(trim(a.annotator)) AND a2.status='complete')""")
    guidelines_by_id={int(g["id"]):g for g in rows("SELECT * FROM annotation_guidelines")}
    for a in anns:
        if not a["primary_label"].strip():flags.append(("quality_annotation",a["id"],"invalid_label","Completed annotation has an empty primary label.","high"))
        if not _valid_json(a["labels_json"]):flags.append(("quality_annotation",a["id"],"invalid_label_json","Structured annotation labels are not valid JSON.","high"))
        if not a["evidence"].strip():flags.append(("quality_annotation",a["id"],"missing_evidence","Completed annotation has no evidence text.","medium"))
        if not a["guideline_id"]:flags.append(("quality_annotation",a["id"],"missing_guideline","Annotation was not linked to a saved guideline version.","low"))
        elif int(a["guideline_id"]) in guidelines_by_id:
            try:parsed_labels=json.loads(a["labels_json"])
            except Exception:parsed_labels={}
            if isinstance(parsed_labels,dict):
                check=quality_studio.validate_annotation_against_guideline(a["primary_label"],parsed_labels,guidelines_by_id[int(a["guideline_id"])])
                if not check["label_in_definitions"]:
                    flags.append(("quality_annotation",a["id"],"guideline_label_mismatch","Primary label is not defined in the linked guideline version.","medium"))
                if check["schema_errors"]:
                    flags.append(("quality_annotation",a["id"],"guideline_schema_mismatch","Structured labels do not satisfy the linked guideline JSON Schema.","high"))
    for lr in language_studio.history():
        if lr.get("status","complete")!="complete":continue
        sev=str(lr.get("severity") or "")
        if sev in {"Major","Critical (meaning change)"} and not (lr.get("corrected_text") or "").strip():
            flags.append(("language_review",lr["id"],"missing_correction","Major or critical language issue has no human correction supplied.","medium"))
        min_score=min(lr["scores"].values()) if lr.get("scores") else 5
        if min_score<=2 and not lr.get("issue_categories") and sev=="None (style difference only)":
            flags.append(("language_review",lr["id"],"score_issue_contradiction","Low dimension score (<=2) recorded without tagged issue categories or non-none severity.","medium"))
    dup_lang=rows("SELECT direction,style,lower(trim(source_text)) src,lower(trim(candidate_text)) cand,GROUP_CONCAT(id) ids FROM language_reviews WHERE correction_of IS NULL GROUP BY direction,style,lower(trim(source_text)),lower(trim(candidate_text)) HAVING COUNT(*)>1")
    for group in dup_lang:
        for rid in map(int,group["ids"].split(",")):flags.append(("language_review",rid,"duplicate_record","Duplicate Hindi-English source/candidate review pair detected.","low"))
    duplicate_examples=rows("SELECT lower(trim(input_text)) text,task_type,lower(trim(language)) lang,GROUP_CONCAT(id) ids FROM quality_examples WHERE is_demo=0 GROUP BY lower(trim(input_text)),task_type,lower(trim(language)) HAVING COUNT(*)>1")
    for group in duplicate_examples:
        for rid in map(int,group["ids"].split(",")):flags.append(("quality_example",rid,"duplicate_record","Duplicate example text/type/language group detected.","medium"))
    agreement=quality_studio.agreement_report()
    for disagreement in agreement["disagreements"]:
        eid=disagreement["example"]["id"]
        if not rows("SELECT 1 FROM quality_adjudications WHERE example_id=? LIMIT 1",(eid,)):
            flags.append(("quality_example",eid,"unresolved_disagreement","Two completed reviewers gave different labels and no adjudication is saved.","high"))
    for run in automated_evaluation.history():
        if run["status"] in {"failed","partially_completed"}:flags.append(("automated_evaluation",run["id"],"evaluation_failure",f"Automated evaluation has status {run['status']}.","medium"))
    for ev in rows("SELECT id,justification FROM evaluations"):
        if not ev["justification"].strip():flags.append(("human_evaluation",ev["id"],"incomplete_justification","Human evaluation justification is empty.","medium"))
    for pref in rows("SELECT id,prompt,response_a,response_b,rationale FROM preferences"):
        if not all((pref[k] or "").strip() for k in ("prompt","response_a","response_b")):
            flags.append(("preference",pref["id"],"missing_preference_content","Preference record is missing a prompt or response.","high"))
        if not (pref["rationale"] or "").strip():flags.append(("preference",pref["id"],"incomplete_justification","Preference record has no rationale.","medium"))
    duplicate_preferences=rows("SELECT lower(trim(prompt)) prompt,lower(trim(response_a)) ra,lower(trim(response_b)) rb,GROUP_CONCAT(id) ids FROM preferences GROUP BY lower(trim(prompt)),lower(trim(response_a)),lower(trim(response_b)) HAVING COUNT(*)>1")
    for group in duplicate_preferences:
        for rid in map(int,group["ids"].split(",")):flags.append(("preference",rid,"duplicate_record","Repeated prompt and ordered response pair detected.","low"))
    for ev in rows("SELECT id,review_status,justification FROM video_evaluations"):
        if ev["review_status"] in {"Pending","In review"}:flags.append(("video_evaluation",ev["id"],"pending_review",f"Video evaluation review status is {ev['review_status']}.","low"))
        if not ev["justification"].strip():flags.append(("video_evaluation",ev["id"],"incomplete_justification","Video evaluation has no justification.","medium"))
    # Deterministic content checks only; unsupportedness is a human flag, not an inferred fact.
    active={(m,int(r),code) for m,r,code,_,_ in flags}
    opened=0; resolved=0
    with connection() as c:
        for module,rid,code,desc,severity in flags:
            c.execute("INSERT INTO quality_flags(source_module,source_record_id,code,description,severity,flagged_by) VALUES(?,?,?,?,?,'quality-control-engine') ON CONFLICT(source_module,source_record_id,code) DO UPDATE SET description=excluded.description,severity=excluded.severity,status=CASE WHEN quality_flags.flagged_by='quality-control-engine' AND quality_flags.status='resolved' THEN 'open' ELSE quality_flags.status END,updated_at=CURRENT_TIMESTAMP",(module,rid,code,desc,severity))
            if c.execute("SELECT changes()").fetchone()[0]:opened+=1
        stale=c.execute("SELECT id,source_module,source_record_id,code FROM quality_flags WHERE flagged_by='quality-control-engine' AND status='open'").fetchall()
        for item in stale:
            if (item["source_module"],item["source_record_id"],item["code"]) not in active:
                c.execute("UPDATE quality_flags SET status='resolved',updated_at=CURRENT_TIMESTAMP WHERE id=?",(item["id"],))
                c.execute("INSERT INTO quality_control_actions(flag_id,actor,action,comment) VALUES(?,?,?,?)",(item["id"],actor.strip(),"resolve","Automatically cleared because the configured check no longer detects the issue."))
                audit_in(c,actor.strip(),"auto_resolved","quality_flag",int(item["id"]),{"code":item["code"]});resolved+=1
        if flags:audit_in(c,actor.strip(),"ran_checks","quality_control",None,{"flag_count":len(flags),"active_flag_count":len(active)})
    return {"active_flags":len(active),"created_or_updated":opened,"auto_resolved":resolved}

def manual_flag(source_module:str,source_record_id:int,code:str,description:str,severity:str,actor:str)->int:
    allowed={"legacy_task","quality_example","quality_annotation","automated_evaluation","human_evaluation","video_evaluation","preference","language_review","support_evaluation"}
    if source_module not in allowed or not code.strip() or not description.strip() or severity not in {"low","medium","high"} or not actor.strip():raise ValueError("Provide a supported record, issue code, description, severity, and reviewer.")
    source_queries={"legacy_task":"SELECT id FROM tasks WHERE id=?","quality_example":"SELECT id FROM quality_examples WHERE id=?","quality_annotation":"SELECT id FROM quality_annotations WHERE id=?","automated_evaluation":"SELECT id FROM automated_evaluations WHERE id=?","human_evaluation":"SELECT id FROM evaluations WHERE id=?","video_evaluation":"SELECT id FROM video_evaluations WHERE id=?","preference":"SELECT id FROM preferences WHERE id=?","language_review":"SELECT id FROM language_reviews WHERE id=?","support_evaluation":"SELECT id FROM support_evaluations WHERE id=?"}
    with connection() as c:
        if isinstance(source_record_id,bool) or not isinstance(source_record_id,int) or not c.execute(source_queries[source_module],(source_record_id,)).fetchone():raise ValueError("Selected record does not exist.")
        cur=c.execute("INSERT INTO quality_flags(source_module,source_record_id,code,description,severity,flagged_by) VALUES(?,?,?,?,?,?) ON CONFLICT(source_module,source_record_id,code) DO NOTHING",(source_module,source_record_id,code.strip(),description.strip(),severity,actor.strip()))
        row=c.execute("SELECT id FROM quality_flags WHERE source_module=? AND source_record_id=? AND code=?",(source_module,source_record_id,code.strip())).fetchone(); fid=int(row["id"])
        if cur.rowcount:audit_in(c,actor.strip(),"flagged","quality_flag",fid,{"source_module":source_module,"source_record_id":source_record_id,"code":code.strip()})
    return fid

def queue(statuses:tuple[str,...]=( "open","correction_requested","escalated"))->list[dict[str,Any]]:
    if not statuses:return []
    marks=",".join("?" for _ in statuses)
    return rows(f"""SELECT f.*,e.display_name AS assigned_evaluator FROM quality_flags f LEFT JOIN evaluator_profiles e ON e.id=f.assigned_to
        WHERE f.status IN ({marks}) ORDER BY CASE f.severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END,f.created_at""",statuses)

def actions(flag_id:int)->list[dict[str,Any]]:return rows("SELECT * FROM quality_control_actions WHERE flag_id=? ORDER BY id",(flag_id,))

def inspect(flag_id:int)->dict[str,Any]:
    flag=next((x for x in queue(("open","correction_requested","escalated","resolved")) if x["id"]==flag_id),None)
    if not flag:raise ValueError("Quality flag not found.")
    m,rid=flag["source_module"],flag["source_record_id"]
    queries={"legacy_task":"SELECT * FROM tasks WHERE id=?","quality_example":"SELECT * FROM quality_examples WHERE id=?",
        "quality_annotation":"SELECT * FROM quality_annotations WHERE id=?","human_evaluation":"SELECT * FROM evaluations WHERE id=?",
        "automated_evaluation":"SELECT * FROM automated_evaluations WHERE id=?","video_evaluation":"SELECT * FROM video_evaluations WHERE id=?",
        "preference":"SELECT * FROM preferences WHERE id=?","language_review":"SELECT * FROM language_reviews WHERE id=?","support_evaluation":"SELECT * FROM support_evaluations WHERE id=?"}
    if m not in queries:raise ValueError("Unsupported quality-flag source type.")
    record=rows(queries[m],(rid,))
    if not record:raise ValueError("Flagged source record no longer exists.")
    if m=="quality_example":
        record[0]["annotations"]=quality_studio.annotation_history(rid)
        record[0]["adjudications"]=rows("SELECT * FROM quality_adjudications WHERE example_id=? ORDER BY id DESC",(rid,))
        record[0]["guidelines"]=quality_studio.guideline_history(record[0]["task_type"])
    elif m=="quality_annotation":
        record[0]["example"]=rows("SELECT * FROM quality_examples WHERE id=?",(record[0]["example_id"],))[0]
    elif m=="automated_evaluation":
        record[0]["report"]=automated_evaluation.report(rid)
    return {"flag":flag,"record":record[0],"actions":actions(flag_id)}

def _correction_exists(c,flag)->bool:
    m=flag["source_module"]; rid=flag["source_record_id"]
    if m=="quality_annotation":return bool(c.execute("SELECT 1 FROM quality_annotations WHERE correction_of=? AND status='complete' LIMIT 1",(rid,)).fetchone() or c.execute("SELECT 1 FROM annotation_qa_reviews WHERE target_type='quality_annotation' AND target_id=? AND decision='approved' LIMIT 1",(rid,)).fetchone())
    if m=="language_review":return bool(c.execute("SELECT 1 FROM language_reviews WHERE correction_of=? AND status='complete' LIMIT 1",(rid,)).fetchone() or c.execute("SELECT 1 FROM annotation_qa_reviews WHERE target_type='language_review' AND target_id=? AND decision='approved' LIMIT 1",(rid,)).fetchone())
    if m=="quality_example":return bool(c.execute("SELECT 1 FROM quality_adjudications WHERE example_id=? LIMIT 1",(rid,)).fetchone())
    if m=="legacy_task":return bool(c.execute("SELECT 1 FROM tasks WHERE id=? AND status='Complete' AND TRIM(COALESCE(label,''))<>''",(rid,)).fetchone())
    if m=="automated_evaluation":return bool(c.execute("SELECT 1 FROM automated_evaluations WHERE id=? AND status IN ('completed','insufficient_evidence')",(rid,)).fetchone())
    if m=="video_evaluation":return bool(c.execute("SELECT 1 FROM video_evaluations WHERE id=? AND review_status='Reviewed'",(rid,)).fetchone())
    return False

def take_action(flag_id:int,actor:str,action:str,comment:str="",assign_to:str|None=None)->None:
    mapping={"comment":None,"request_correction":"correction_requested","approve_correction":"resolved","resolve":"resolved","escalate":"escalated"}
    if action not in mapping or not actor.strip():raise ValueError("Choose a supported review action and actor.")
    if action in {"request_correction","approve_correction","resolve","escalate"} and not comment.strip():raise ValueError("Add a comment explaining this quality-control action.")
    with connection() as c:
        flag=c.execute("SELECT * FROM quality_flags WHERE id=?",(flag_id,)).fetchone()
        if not flag:raise ValueError("Quality flag not found.")
        if action=="approve_correction":
            author=None
            if flag["source_module"]=="quality_annotation":
                row=c.execute("SELECT annotator FROM quality_annotations WHERE id=?",(flag["source_record_id"],)).fetchone()
                author=row["annotator"] if row else None
            elif flag["source_module"]=="language_review":
                row=c.execute("SELECT evaluator FROM language_reviews WHERE id=?",(flag["source_record_id"],)).fetchone()
                author=row["evaluator"] if row else None
            if author and taxonomy.normalize_identity(actor)==taxonomy.normalize_identity(author):
                raise ValueError("Self-review is not allowed: reviewer approving a correction must differ from the original author.")
            if not _correction_exists(c,flag):raise ValueError("No completed correction, adjudication, or review outcome is linked to this flagged record yet.")
        assigned_id=None
        if assign_to:assigned_id=_ensure(c,assign_to)
        c.execute("INSERT INTO quality_control_actions(flag_id,actor,action,comment) VALUES(?,?,?,?)",(flag_id,actor.strip(),action,comment.strip()))
        if mapping[action] is not None or assigned_id is not None:
            c.execute("UPDATE quality_flags SET status=COALESCE(?,status),assigned_to=COALESCE(?,assigned_to),updated_at=CURRENT_TIMESTAMP WHERE id=?",(mapping[action],assigned_id,flag_id))
        audit_in(c,actor.strip(),action,"quality_flag",flag_id,{"source_module":flag["source_module"],"source_record_id":flag["source_record_id"],"comment":comment.strip()})
