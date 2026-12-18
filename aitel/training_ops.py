"""Evaluator labels, work assignments, activity, and evidence-based feedback.

Evaluator identifiers are self-reported record labels, never authenticated users.
"""
from __future__ import annotations
import csv,io,json
from collections import defaultdict
from typing import Any
from aitel import taxonomy
from aitel.csv_safety import safe_csv_rows
from aitel.db import audit_in,connection,rows

TARGETS={
    "quality_example":("SELECT id,task_type AS category FROM quality_examples WHERE id=?","quality_example"),
    "legacy_task":("SELECT id,task_type AS category FROM tasks WHERE id=?","legacy_task"),
    "human_evaluation":("SELECT id,'Human response evaluation' AS category FROM evaluations WHERE id=?","human_evaluation"),
    "parallel_response":("SELECT id,'Parallel response' AS category FROM parallel_responses WHERE id=? AND status='completed'","parallel_response"),
    "language_review":("SELECT id,'Hindi-English language quality' AS category FROM language_reviews WHERE id=?","language_review"),
    "support_evaluation":("SELECT id,'Customer support evaluation' AS category FROM support_evaluations WHERE id=?","support_evaluation"),
    "support_case":("SELECT id,'Customer support case' AS category FROM quality_examples WHERE id=? AND is_demo=1 AND task_type='Response quality classification'","support_case"),
    "video_task":("SELECT id,'Video annotation' AS category FROM video_tasks WHERE id=?","video_task"),
    "preference":("SELECT id,'Preference evaluation' AS category FROM preferences WHERE id=?","preference"),
}

def _key(name:str)->str:
    return " ".join(name.strip().casefold().split())

def _ensure(c,name:str,identity_type:str="named_label")->int:
    if not isinstance(name,str) or not name.strip() or len(name.strip())>120: raise ValueError("Evaluator identity label is required (maximum 120 characters).")
    if identity_type not in {"named_label","demo_label"}: raise ValueError("Choose a supported evaluator label type.")
    key=_key(name)
    c.execute("INSERT OR IGNORE INTO evaluator_profiles(evaluator_key,display_name,identity_type) VALUES(?,?,?)",(key,name.strip(),identity_type))
    return int(c.execute("SELECT id FROM evaluator_profiles WHERE evaluator_key=?",(key,)).fetchone()[0])

def complete_assignment_in(c,name:str,target_type:str,target_id:int)->int:
    """Complete an existing assignment when the linked module records its work."""
    if target_type not in TARGETS:return 0
    profile=c.execute("SELECT id FROM evaluator_profiles WHERE evaluator_key=?",(_key(name),)).fetchone()
    if not profile:return 0
    cur=c.execute("UPDATE evaluator_assignments SET status='completed',completed_at=CURRENT_TIMESTAMP WHERE evaluator_id=? AND target_type=? AND target_id=? AND status IN ('pending','in_progress')",(profile["id"],target_type,target_id))
    if cur.rowcount:audit_in(c,name.strip(),"completed","evaluator_assignment",None,{"target_type":target_type,"target_id":target_id})
    return int(cur.rowcount)

def register_evaluator(name:str,identity_type:str="named_label")->int:
    with connection() as c:return _ensure(c,name,identity_type)

def evaluator_list()->list[dict[str,Any]]:
    return rows("SELECT * FROM evaluator_profiles ORDER BY display_name COLLATE NOCASE")

def assign(evaluator_name:str,target_type:str,target_id:int,assigned_by:str,identity_type:str="named_label")->int:
    if target_type not in TARGETS: raise ValueError("Choose a supported assignable record type.")
    query,_=TARGETS[target_type]
    if not assigned_by.strip(): raise ValueError("Assignment creator is required.")
    with connection() as c:
        target=c.execute(query,(target_id,)).fetchone()
        if not target: raise ValueError("Selected record does not exist.")
        evaluator_id=_ensure(c,evaluator_name,identity_type)
        c.execute("INSERT OR IGNORE INTO evaluator_assignments(evaluator_id,target_type,target_id,task_category,assigned_by) VALUES(?,?,?,?,?)",(evaluator_id,target_type,target_id,target["category"],assigned_by.strip()))
        assignment=c.execute("SELECT id FROM evaluator_assignments WHERE evaluator_id=? AND target_type=? AND target_id=?",(evaluator_id,target_type,target_id)).fetchone()
        aid=int(assignment["id"]); audit_in(c,assigned_by.strip(),"assigned","evaluator_assignment",aid,{"evaluator_id":evaluator_id,"target_type":target_type,"target_id":target_id})
    return aid

def set_assignment_status(assignment_id:int,status:str,actor:str)->None:
    if status not in {"pending","in_progress","completed","cancelled"} or not actor.strip(): raise ValueError("Choose a valid assignment status and actor.")
    with connection() as c:
        cur=c.execute("UPDATE evaluator_assignments SET status=?,completed_at=CASE WHEN ?='completed' THEN CURRENT_TIMESTAMP ELSE NULL END WHERE id=?",(status,status,assignment_id))
        if cur.rowcount!=1: raise ValueError("Assignment not found.")
        audit_in(c,actor.strip(),"updated","evaluator_assignment",assignment_id,{"status":status})

def add_feedback(evaluator_name:str,message:str,author:str,feedback_type:str="general",assignment_id:int|None=None)->int:
    if feedback_type not in {"strength","coaching","correction_request","general"} or not message.strip() or not author.strip(): raise ValueError("Choose a feedback type and enter feedback and author.")
    with connection() as c:
        eid=_ensure(c,evaluator_name)
        if assignment_id is not None and not c.execute("SELECT 1 FROM evaluator_assignments WHERE id=? AND evaluator_id=?",(assignment_id,eid)).fetchone(): raise ValueError("Assignment does not belong to this evaluator.")
        cur=c.execute("INSERT INTO evaluator_feedback(evaluator_id,assignment_id,feedback_type,message,author) VALUES(?,?,?,?,?)",(eid,assignment_id,feedback_type,message.strip(),author.strip()))
        fid=int(cur.lastrowid); audit_in(c,author.strip(),"created","evaluator_feedback",fid,{"evaluator_id":eid,"feedback_type":feedback_type})
    return fid

def feedback_history(evaluator_id:int|None=None)->list[dict[str,Any]]:
    q="SELECT f.*,e.display_name,e.evaluator_key FROM evaluator_feedback f JOIN evaluator_profiles e ON e.id=f.evaluator_id"; args=()
    if evaluator_id is not None:q+=" WHERE f.evaluator_id=?";args=(evaluator_id,)
    return rows(q+" ORDER BY f.id DESC",args)

def assignments(evaluator_id:int|None=None)->list[dict[str,Any]]:
    q="SELECT a.*,e.display_name,e.evaluator_key FROM evaluator_assignments a JOIN evaluator_profiles e ON e.id=a.evaluator_id";args=()
    if evaluator_id is not None:q+=" WHERE a.evaluator_id=?";args=(evaluator_id,)
    return rows(q+" ORDER BY a.id DESC",args)

def _identities()->set[str]:
    queries=[
        "SELECT annotator AS n FROM tasks",
        "SELECT evaluator AS n FROM evaluations",
        "SELECT annotator AS n FROM quality_annotations WHERE source_origin='human'",
        "SELECT adjudicator AS n FROM quality_adjudications",
        "SELECT evaluator AS n FROM language_reviews WHERE source_origin='human'",
        "SELECT evaluator AS n FROM support_evaluations",
        "SELECT reviewer AS n FROM preferences",
        "SELECT evaluator AS n FROM video_evaluations",
        "SELECT annotator AS n FROM video_events",
        "SELECT annotator AS n FROM physical_error_records",
        "SELECT reviewer AS n FROM video_review_records",
    ]
    return {" ".join(str(x["n"]).strip().split()) for q in queries for x in rows(q) if x.get("n") and str(x["n"]).strip()}

def discover_evaluators()->list[dict[str,Any]]:
    """Register existing reviewer labels for aggregate reporting; this is not account creation."""
    for name in _identities():
        kind="demo_label" if name.casefold().startswith("demo") else "named_label"
        register_evaluator(name,kind)
    return evaluator_list()

def performance_report(evaluator_id:int)->dict[str,Any]:
    evaluator=next((x for x in evaluator_list() if x["id"]==evaluator_id),None)
    if not evaluator: raise ValueError("Evaluator label not found.")
    key=evaluator["evaluator_key"]
    assigned=assignments(evaluator_id); done=sum(x["status"]=="completed" for x in assigned); pending=sum(x["status"] in {"pending","in_progress"} for x in assigned)
    def _matches(val:str|None)->bool:
        return bool(val and taxonomy.normalize_identity(val)==key)

    real_ann_rows=[
        r for r in rows(
            """SELECT a.* FROM quality_annotations a
               JOIN quality_examples x ON x.id=a.example_id
               WHERE x.is_demo=0 AND a.source_origin='human' AND a.status='complete'
               ORDER BY a.example_id,a.version DESC,a.id DESC"""
        )
        if _matches(r.get("annotator"))
    ]
    real_lang_rows=[
        r for r in rows(
            """SELECT l.id,l.evaluator FROM language_reviews l
               LEFT JOIN annotation_datasets d ON d.id=l.dataset_id
               LEFT JOIN quality_examples x ON x.id=l.example_id
               WHERE COALESCE(d.is_demo,0)=0 AND COALESCE(x.is_demo,0)=0
                 AND l.source_origin='human' AND l.status='complete'"""
        )
        if _matches(r.get("evaluator"))
    ]
    activity={}
    count_queries={
        "legacy annotation tasks":"SELECT COUNT(*) n FROM tasks WHERE lower(trim(annotator))=?",
        "human response evaluations":"SELECT COUNT(*) n FROM evaluations WHERE lower(trim(evaluator))=?",
        "support evaluations":"SELECT COUNT(*) n FROM support_evaluations WHERE lower(trim(evaluator))=?",
        "preferences":"SELECT COUNT(*) n FROM preferences WHERE lower(trim(reviewer))=?",
        "video evaluations":"SELECT COUNT(*) n FROM video_evaluations WHERE lower(trim(evaluator))=?",
        "video event annotations":"SELECT COUNT(*) n FROM video_events WHERE lower(trim(annotator))=?",
        "video physical error records":"SELECT COUNT(*) n FROM physical_error_records WHERE lower(trim(annotator))=?",
        "video reviews":"SELECT COUNT(*) n FROM video_review_records WHERE lower(trim(reviewer))=?",
    }
    for label,q in count_queries.items():activity[label]=rows(q,(key,))[0]["n"]
    activity["quality annotation versions"]=len(real_ann_rows)
    activity["Hindi-English reviews"]=len(real_lang_rows)
    total_activity=sum(activity.values())
    corrections=sum(1 for r in real_ann_rows if r.get("correction_of") is not None)
    requested=rows("SELECT COUNT(*) n FROM quality_flags WHERE assigned_to=? AND status='correction_requested'",(evaluator_id,))[0]["n"]
    feedback_requests=rows("SELECT COUNT(*) n FROM evaluator_feedback WHERE evaluator_id=? AND feedback_type='correction_request'",(evaluator_id,))[0]["n"]
    # Accuracy uses only approved, non-demo reference datasets and final non-rejected/non-escalated adjudications.
    cal=rows("""SELECT ca.score_json FROM calibration_attempts ca JOIN golden_dataset_versions v ON v.id=ca.version_id
        WHERE ca.evaluator_id=? AND ca.status IN ('submitted','reviewed') AND v.status='approved'""",(evaluator_id,))
    correct=sum(int(json.loads(x["score_json"]).get("correct_count",0)) for x in cal)
    total=sum(int(json.loads(x["score_json"]).get("total_count",0)) for x in cal)
    adj_candidates=rows(
        """SELECT a.example_id,a.annotator,a.primary_label,a.version,a.id,
                  d.final_label,d.adjudicator,d.adjudication_status,d.outcome
           FROM quality_annotations a
           JOIN quality_examples x ON x.id=a.example_id
           JOIN quality_adjudications d ON d.example_id=x.id
             AND d.id=(SELECT MAX(d2.id) FROM quality_adjudications d2 WHERE d2.example_id=x.id)
           WHERE x.is_demo=0 AND a.status='complete' AND a.source_origin='human'
             AND d.adjudication_status='final'
             AND d.outcome IN ('accepted_a','accepted_b','new_adjudicated_annotation')
           ORDER BY a.example_id,a.version DESC,a.id DESC"""
    )
    latest_for_adj:dict[tuple[int,str],dict[str,Any]]={}
    for r in adj_candidates:
        latest_for_adj.setdefault((int(r["example_id"]),taxonomy.normalize_identity(r["annotator"])),r)
    reviewed=[
        r for (_,ann_key),r in latest_for_adj.items()
        if ann_key==key and taxonomy.normalize_identity(r["adjudicator"])!=key
    ]
    correct+=sum(taxonomy.normalize_identity(x["primary_label"])==taxonomy.normalize_identity(x["final_label"]) for x in reviewed)
    total+=len(reviewed)
    accuracy=correct/total if total else None
    # Pair agreement requires real, complete human annotations on the same example and matched guideline_id.
    latest_rows=rows(
        """SELECT a.example_id,a.annotator,a.primary_label,a.guideline_id,a.version,a.id
           FROM quality_annotations a
           JOIN quality_examples x ON x.id=a.example_id
           WHERE x.is_demo=0 AND a.status='complete' AND a.source_origin='human'
           ORDER BY a.example_id,a.version DESC,a.id DESC"""
    )
    dedup_latest:dict[tuple[int,str],dict[str,Any]]={}
    for x in latest_rows:
        dedup_latest.setdefault((int(x["example_id"]),taxonomy.normalize_identity(x["annotator"])),x)
    byex=defaultdict(list)
    for x in dedup_latest.values():byex[x["example_id"]].append(x)
    pair=[]
    for values in byex.values():
        mine=[x for x in values if taxonomy.normalize_identity(x["annotator"])==key]
        peers=[x for x in values if taxonomy.normalize_identity(x["annotator"])!=key]
        if (len(values)==2 and len(mine)==1 and len(peers)==1
                and mine[0]["guideline_id"] is not None
                and mine[0]["guideline_id"]==peers[0]["guideline_id"]):
            pair.append(taxonomy.normalize_identity(mine[0]["primary_label"])==taxonomy.normalize_identity(peers[0]["primary_label"]))
    # Intra-reviewer consistency across saved human real correction versions is descriptive only.
    revisions=sorted(real_ann_rows,key=lambda r:(int(r["example_id"]),int(r["version"]),int(r["id"])))
    groups=defaultdict(list)
    for x in revisions:groups[x["example_id"]].append(x)
    transitions=[taxonomy.normalize_identity(xs[i]["primary_label"])==taxonomy.normalize_identity(xs[i+1]["primary_label"]) for xs in groups.values() for i in range(len(xs)-1)]
    adjudications=[r for r in rows("SELECT id,adjudicator,final_label FROM quality_adjudications") if _matches(r.get("adjudicator"))]
    outcomes=defaultdict(int)
    for d in adjudications:
        labels=rows("SELECT primary_label FROM quality_annotations WHERE source_origin='human' AND id IN (SELECT annotation_a_id FROM quality_adjudications WHERE id=? UNION SELECT annotation_b_id FROM quality_adjudications WHERE id=?)",(d["id"],d["id"]))
        matches=sum(taxonomy.normalize_identity(x["primary_label"])==taxonomy.normalize_identity(d["final_label"]) for x in labels)
        outcomes["matched_both" if matches==2 else "matched_one" if matches==1 else "new_label"]+=1
    feedback=feedback_history(evaluator_id)
    qa_by_status:dict[str,int]=defaultdict(int)
    for r in real_ann_rows: qa_by_status[r["qa_status"]]+=1
    qa_by_status=dict(qa_by_status)
    qa_reviews_done=sum(1 for r in rows("SELECT qa_reviewer FROM annotation_qa_reviews") if _matches(r.get("qa_reviewer")))
    warnings=[]
    if total<10:warnings.append("Fewer than 10 verified reference decisions; accuracy is unavailable or descriptive only.")
    if pair and len(pair)<10:warnings.append("Fewer than 10 peer-paired examples; agreement is descriptive only.")
    if not total:warnings.append("No approved production reference labels or real adjudicated labels are available for accuracy.")
    return {"evaluator":evaluator,"productivity":{"total_saved_activity_records":total_activity,"by_workflow":activity,"assigned":len(assigned),"completed_assignments":done,"pending_assignments":pending,"assignment_completion_rate":done/len(assigned) if assigned else None},
        "quality":{"reference_correct":correct,"reference_total":total,"reference_accuracy":accuracy,"peer_agreement_n":len(pair),"peer_agreement":sum(pair)/len(pair) if pair else None,
        "correction_versions":corrections,"correction_requests_received":requested,"correction_request_feedback":feedback_requests,"correction_rate":corrections/activity["quality annotation versions"] if activity["quality annotation versions"] else None,
        "review_consistency_n":len(transitions),"review_consistency":sum(transitions)/len(transitions) if transitions else None,
        "adjudications_performed":len(adjudications),"adjudication_outcomes":dict(outcomes),
        "qa_status_counts":qa_by_status,"qa_reviews_performed":qa_reviews_done},"warnings":warnings,"quality_feedback":feedback,"assignments":assigned}

def performance_summary()->list[dict[str,Any]]:
    result=[]
    for e in discover_evaluators():
        report=performance_report(e["id"])
        result.append({"evaluator":e["display_name"],"identity_type":e["identity_type"],"activity_records":report["productivity"]["total_saved_activity_records"],
            "assigned":report["productivity"]["assigned"],"completed_assignments":report["productivity"]["completed_assignments"],"pending_assignments":report["productivity"]["pending_assignments"],
            "reference_accuracy":report["quality"]["reference_accuracy"],"reference_n":report["quality"]["reference_total"],"peer_agreement":report["quality"]["peer_agreement"],"peer_n":report["quality"]["peer_agreement_n"],"correction_rate":report["quality"]["correction_rate"],"adjudications":report["quality"]["adjudications_performed"]})
    return result

def export_performance_csv()->str:
    items=performance_summary()
    out=io.StringIO()
    fields=["evaluator","identity_type","activity_records","assigned","completed_assignments","pending_assignments","reference_accuracy","reference_n","peer_agreement","peer_n","correction_rate","adjudications"]
    w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(safe_csv_rows(items))
    return out.getvalue()

def export_performance_json()->str:
    return json.dumps({"self_reported_identity_notice":"Evaluator identifiers are self-reported workspace labels, not authenticated accounts.","evaluators":performance_summary()},ensure_ascii=False,indent=2)
