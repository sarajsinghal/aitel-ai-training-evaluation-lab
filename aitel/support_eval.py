"""Evidence-based human scoring for anonymized synthetic support cases."""
from __future__ import annotations
import csv,io,json
from typing import Any
from aitel.db import audit_in,connection,rows
from aitel.csv_safety import safe_csv_row
from aitel.training_ops import complete_assignment_in

DIMENSIONS=("intent_understanding","resolution_accuracy","empathy","professional_tone","policy_adherence","escalation_decision","completeness","commitment_accuracy","next_step_clarity")
LABELS={"intent_understanding":"Understanding customer intent","resolution_accuracy":"Resolution accuracy","empathy":"Empathy","professional_tone":"Professional tone","policy_adherence":"Policy adherence","escalation_decision":"Escalation decision","completeness":"Completeness","commitment_accuracy":"Hallucinated commitments (5 = none)","next_step_clarity":"Next-step clarity"}

def save(example_id:int,scores:dict[str,int],evidence:dict[str,str],rationale:str,evaluator:str)->int:
    example=rows("SELECT id,is_demo,task_type,input_text FROM quality_examples WHERE id=?",(example_id,))
    try: conversation=json.loads(example[0]["input_text"]) if example else {}
    except (TypeError,json.JSONDecodeError): conversation={}
    if not example or not example[0]["is_demo"] or example[0]["task_type"]!="Response quality classification" or not isinstance(conversation,dict) or not conversation.get("ai_response"):
        raise ValueError("Choose a bundled anonymized support demonstration case.")
    if not set(scores)==set(DIMENSIONS) or any(isinstance(x,bool) or not isinstance(x,int) or not 1<=x<=5 for x in scores.values()): raise ValueError("Choose a 1–5 score for all nine support criteria.")
    if not isinstance(evidence,dict) or any(not isinstance(evidence.get(k),str) or not evidence[k].strip() for k in DIMENSIONS): raise ValueError("Record concrete evidence for each of the nine criteria.")
    if not isinstance(rationale,str) or not rationale.strip() or not isinstance(evaluator,str) or not evaluator.strip(): raise ValueError("Rationale and evaluator are required.")
    with connection() as c:
        cur=c.execute("INSERT INTO support_evaluations(example_id,scores_json,evidence_json,rationale,evaluator) VALUES(?,?,?,?,?)",(example_id,json.dumps(scores),json.dumps(evidence,ensure_ascii=False),rationale.strip(),evaluator.strip()))
        rid=int(cur.lastrowid); audit_in(c,evaluator.strip(),"created","support_evaluation",rid,{"example_id":example_id,"is_synthetic_case":bool(example[0]["is_demo"])})
        complete_assignment_in(c,evaluator.strip(),"support_case",example_id)
        complete_assignment_in(c,evaluator.strip(),"support_evaluation",rid)
    return rid

def history() -> list[dict[str,Any]]:
    data=rows("""SELECT s.*,x.example_key,x.input_text,x.is_demo FROM support_evaluations s JOIN quality_examples x ON x.id=s.example_id ORDER BY s.id DESC""")
    for x in data: x["scores"]=json.loads(x.pop("scores_json")); x["evidence"]=json.loads(x.pop("evidence_json"))
    return data

def summary() -> dict[str,Any]:
    data=history(); return {"evaluation_count":len(data),"synthetic_case_count":sum(bool(x["is_demo"]) for x in data),"mean_scores":{k:sum(x["scores"][k] for x in data)/len(data) if data else None for k in DIMENSIONS}}

def report(evaluation_id:int)->dict[str,Any]:
    item=next((x for x in history() if x["id"]==evaluation_id),None)
    if not item: raise ValueError("Support evaluation not found.")
    return {"method":"human evidence-based rubric","limitations":"Synthetic anonymized demonstration case; scores are one reviewer’s judgments, not customer or production data.",**item}

def export_jsonl()->str: return "\n".join(json.dumps(x,ensure_ascii=False) for x in history())
def export_csv()->str:
    out=io.StringIO(); data=history(); fields=list(data[0]) if data else ["id","example_id","example_key","input_text","is_demo","scores","evidence","rationale","evaluator","created_at"]
    w=csv.DictWriter(out,fieldnames=fields); w.writeheader()
    for x in data: w.writerow(safe_csv_row({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in x.items()}))
    return out.getvalue()
