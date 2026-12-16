"""Persisted human review for Hindi-English and translation quality."""
from __future__ import annotations
import csv,io,json
from typing import Any
from aitel.db import audit_in,connection,rows
from aitel.csv_safety import safe_csv_row
from aitel.training_ops import complete_assignment_in

DIRECTIONS=("Hindi to English","English to Hindi","Hindi-English mixed-language")
STYLES=("Formal Hindi","Conversational Hindi","Hinglish","Mixed-language","Other / annotator specified")
DIMENSIONS=("grammar","spelling","meaning_preservation","naturalness","fluency","translation_accuracy","register_tone","hinglish_usage","code_switching","cultural_context")
LABELS={"grammar":"Grammar","spelling":"Spelling","meaning_preservation":"Meaning preservation","naturalness":"Naturalness","fluency":"Fluency","translation_accuracy":"Translation accuracy","register_tone":"Register and tone","hinglish_usage":"Hinglish usage","code_switching":"Code-switching","cultural_context":"Cultural and contextual appropriateness"}
ISSUES=("Grammar","Spelling/transliteration","Meaning omission/addition","Incorrect translation","Awkward phrasing","Register/tone shift","Code-switching mismatch","Cultural/context mismatch","Dialect/style preference only","Other")

def save(direction: str,style: str,source_text: str,candidate_text: str,corrected_text: str,
         scores: dict[str,int],issues: list[str],evidence: dict[str,str],rationale: str,evaluator: str) -> int:
    if direction not in DIRECTIONS or style not in STYLES: raise ValueError("Choose a supported language direction and style.")
    for name,value in (("source",source_text),("candidate",candidate_text)):
        if not isinstance(value,str) or not value.strip() or len(value)>20000: raise ValueError(f"{name.title()} text is required (maximum 20,000 characters).")
    if set(scores)!=set(DIMENSIONS) or any(isinstance(x,bool) or not isinstance(x,int) or not 1<=x<=5 for x in scores.values()): raise ValueError("Choose a 1–5 rating for all ten language criteria.")
    if not isinstance(issues,list) or any(x not in ISSUES for x in issues): raise ValueError("Choose supported issue categories.")
    if not isinstance(evidence,dict) or not isinstance(rationale,str) or not rationale.strip() or not evaluator.strip(): raise ValueError("Add evaluation evidence, rationale, and evaluator.")
    if not any(isinstance(v,str) and v.strip() for v in evidence.values()): raise ValueError("Add at least one concrete observation in the evidence fields.")
    with connection() as c:
        cur=c.execute("INSERT INTO language_reviews(direction,style,source_text,candidate_text,corrected_text,scores_json,issue_categories_json,evidence_json,rationale,evaluator) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (direction,style,source_text.strip(),candidate_text.strip(),(corrected_text or "").strip(),json.dumps(scores),json.dumps(issues,ensure_ascii=False),json.dumps(evidence,ensure_ascii=False),rationale.strip(),evaluator.strip()))
        rid=int(cur.lastrowid); audit_in(c,evaluator.strip(),"created","language_review",rid,{"direction":direction,"style":style,"issue_count":len(issues)})
        complete_assignment_in(c,evaluator.strip(),"language_review",rid)
    return rid

def history() -> list[dict[str,Any]]:
    data=rows("SELECT * FROM language_reviews ORDER BY id DESC")
    for x in data:
        x["scores"]=json.loads(x.pop("scores_json")); x["issue_categories"]=json.loads(x.pop("issue_categories_json")); x["evidence"]=json.loads(x.pop("evidence_json"))
    return data

def summary() -> dict[str,Any]:
    data=history(); return {"review_count":len(data),"mean_scores":{k:sum(x["scores"][k] for x in data)/len(data) if data else None for k in DIMENSIONS},"issue_counts":{issue:sum(issue in x["issue_categories"] for x in data) for issue in ISSUES},"by_direction":{d:sum(x["direction"]==d for x in data) for d in DIRECTIONS}}

def export_jsonl() -> str: return "\n".join(json.dumps(x,ensure_ascii=False) for x in history())
def export_csv() -> str:
    out=io.StringIO(); data=history(); fields=list(data[0]) if data else ["id","direction","style","source_text","candidate_text","corrected_text","scores","issue_categories","evidence","rationale","evaluator","created_at"]
    w=csv.DictWriter(out,fieldnames=fields); w.writeheader()
    for x in data: w.writerow(safe_csv_row({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in x.items()}))
    return out.getvalue()
