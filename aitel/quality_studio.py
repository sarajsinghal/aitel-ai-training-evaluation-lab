"""Versioned human annotation, calibration, agreement, and adjudication services."""
from __future__ import annotations

import csv
import io
import json
import math
import uuid
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any

from aitel.db import audit_in, connection, rows
from aitel.csv_safety import safe_csv_row
from aitel.training_ops import complete_assignment_in

TASK_TYPES=("Text classification","Sentiment annotation","Intent classification","Named entity recognition",
            "Hindi-English code-switching","Translation quality","Response quality classification","Safety classification",
            "Customer support response quality")
ERROR_CATEGORIES=("label-boundary confusion","unsupported inference","missed detail","scope mismatch",
                   "language comprehension","code-switch nuance","meaning change","register shift",
                   "unsupported factual claim","completeness omission","safety intent missed","other")
DEMO_DATASET=Path(__file__).resolve().parent.parent/"data"/"portfolio_demo_dataset.json"

def _json(value: Any, default: Any) -> Any:
    try: return json.loads(value) if isinstance(value,str) else default
    except (ValueError,TypeError): return default

def create_guideline(name: str, task_type: str, language: str, instructions: str,
                     label_definitions: dict[str,str], examples: list[dict[str,str]], creator: str) -> int:
    name=name.strip() if isinstance(name,str) else ""
    instructions=instructions.strip() if isinstance(instructions,str) else ""
    creator=creator.strip() if isinstance(creator,str) else ""
    if not name or len(name)>120 or not instructions or len(instructions)>20000 or not creator:
        raise ValueError("Guideline name, instructions, and creator are required; instructions must be at most 20,000 characters.")
    if task_type not in TASK_TYPES or not language.strip(): raise ValueError("Choose a supported annotation type and language.")
    if not isinstance(label_definitions,dict) or not label_definitions or any(not str(k).strip() or not str(v).strip() for k,v in label_definitions.items()):
        raise ValueError("Provide at least one label definition with a non-empty explanation.")
    if len(label_definitions)>100: raise ValueError("A guideline can define at most 100 labels.")
    if not isinstance(examples,list) or any(not isinstance(x,dict) or not str(x.get("input","")).strip() or not str(x.get("label","")).strip() for x in examples):
        raise ValueError("Each guideline example needs input and label text.")
    with connection() as c:
        version=int(c.execute("SELECT COALESCE(MAX(version),0)+1 FROM annotation_guidelines WHERE name=?",(name,)).fetchone()[0])
        cur=c.execute("INSERT INTO annotation_guidelines(name,version,task_type,language,instructions,label_definitions_json,examples_json,created_by) VALUES(?,?,?,?,?,?,?,?)",
            (name,version,task_type,language.strip(),instructions,json.dumps(label_definitions,ensure_ascii=False),json.dumps(examples,ensure_ascii=False),creator))
        gid=int(cur.lastrowid); audit_in(c,creator,"created","annotation_guideline",gid,{"name":name,"version":version,"task_type":task_type})
    return gid

def guideline_history(task_type: str|None=None) -> list[dict[str,Any]]:
    q="SELECT * FROM annotation_guidelines"; args=()
    if task_type: q+=" WHERE task_type=?"; args=(task_type,)
    out=rows(q+" ORDER BY name,version DESC",args)
    for item in out:
        item["label_definitions"]=_json(item.pop("label_definitions_json"),{})
        item["examples"]=_json(item.pop("examples_json"),[])
    return out

def create_example(input_text: str, task_type: str, language: str, creator: str, expected_annotators: int=2) -> int:
    input_text=input_text.strip() if isinstance(input_text,str) else ""
    creator=creator.strip() if isinstance(creator,str) else ""
    if not input_text or len(input_text)>30000 or not creator: raise ValueError("Example text and creator are required (maximum 30,000 characters).")
    if task_type not in TASK_TYPES or not isinstance(language,str) or not language.strip(): raise ValueError("Choose a supported task type and language.")
    if isinstance(expected_annotators,bool) or not isinstance(expected_annotators,int) or not 1<=expected_annotators<=10: raise ValueError("Expected annotators must be from 1 to 10.")
    key="usr-"+uuid.uuid4().hex
    with connection() as c:
        cur=c.execute("INSERT INTO quality_examples(example_key,input_text,task_type,language,expected_annotators,created_by) VALUES(?,?,?,?,?,?)",
            (key,input_text,task_type,language.strip(),expected_annotators,creator))
        eid=int(cur.lastrowid); audit_in(c,creator,"created","quality_example",eid,{"task_type":task_type,"expected_annotators":expected_annotators})
    return eid

def import_demo_dataset() -> dict[str,int]:
    payload=json.loads(DEMO_DATASET.read_text(encoding="utf-8"))
    if payload.get("synthetic") is not True or not 30<=len(payload.get("examples",[]))<=50:
        raise ValueError("Portfolio file must contain 30–50 explicitly synthetic examples.")
    added=0
    with connection() as c:
        for example in payload["examples"]:
            if c.execute("SELECT 1 FROM quality_examples WHERE example_key=?",(example["id"],)).fetchone(): continue
            support=example.get("support_case")
            text=json.dumps(support,ensure_ascii=False) if support else example["input"]
            c.execute("INSERT INTO quality_examples(example_key,input_text,task_type,language,is_demo,expected_annotators,reference_labels_json,demo_decisions_json,adjudicated_label,disagreement_example,created_by) VALUES(?,?,?,?,1,2,?,?,?,?,?)",
                (example["id"],text,example["task_type"],example["language"],json.dumps(example.get("reference_labels",{}),ensure_ascii=False),json.dumps(example.get("annotator_decisions",[]),ensure_ascii=False),example.get("adjudicated_result"),int(bool(example.get("disagreement"))),"synthetic-demo-import"))
            added+=1
        if added: audit_in(c,"synthetic-demo-import","imported","portfolio_dataset",None,{"added":added,"total":len(payload["examples"]),"source":DEMO_DATASET.name})
    return {"added":added,"total":len(payload["examples"])}

def examples(task_type: str|None=None, include_demo: bool=True) -> list[dict[str,Any]]:
    q="SELECT * FROM quality_examples"; clauses=[]; args=[]
    if task_type: clauses.append("task_type=?"); args.append(task_type)
    if not include_demo: clauses.append("is_demo=0")
    if clauses: q+=" WHERE "+" AND ".join(clauses)
    out=rows(q+" ORDER BY is_demo,id DESC",tuple(args))
    for item in out:
        item["reference_labels"]=_json(item.pop("reference_labels_json"),{})
        item["demo_decisions"]=_json(item.pop("demo_decisions_json"),[])
    return out

def save_annotation(example_id: int, annotator: str, primary_label: str, labels: dict[str,Any],
                    notes: str, evidence: str, ambiguous: bool, error_categories: list[str],
                    guideline_id: int|None=None, status: str="complete") -> int:
    annotator=annotator.strip() if isinstance(annotator,str) else ""
    primary_label=primary_label.strip() if isinstance(primary_label,str) else ""
    if not annotator or len(annotator)>120 or not primary_label or len(primary_label)>2000: raise ValueError("Annotator and primary label are required (label maximum 2,000 characters).")
    if not isinstance(labels,dict) or len(labels)>100: raise ValueError("Structured labels must be a JSON object with at most 100 fields.")
    if any(not isinstance(x,str) or x not in ERROR_CATEGORIES for x in error_categories): raise ValueError("Choose supported error categories.")
    if status not in {"draft","complete"}: raise ValueError("Choose draft or complete status.")
    found=rows("SELECT * FROM quality_examples WHERE id=?",(example_id,))
    if not found: raise ValueError("Example not found.")
    if guideline_id is not None:
        gids=rows("SELECT task_type FROM annotation_guidelines WHERE id=?",(guideline_id,))
        if not gids or gids[0]["task_type"]!=found[0]["task_type"]: raise ValueError("Guideline version does not match this example type.")
    with connection() as c:
        prior=c.execute("SELECT id,version FROM quality_annotations WHERE example_id=? AND lower(trim(annotator))=lower(trim(?)) ORDER BY version DESC LIMIT 1",(example_id,annotator)).fetchone()
        version=(int(prior["version"])+1) if prior else 1
        correction_of=int(prior["id"]) if prior else None
        cur=c.execute("INSERT INTO quality_annotations(example_id,annotator,version,primary_label,labels_json,notes,evidence,is_ambiguous,error_categories_json,guideline_id,status,correction_of) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (example_id,annotator,version,primary_label,json.dumps(labels,ensure_ascii=False),str(notes or "").strip()[:10000],str(evidence or "").strip()[:10000],int(bool(ambiguous)),json.dumps(error_categories,ensure_ascii=False),guideline_id,status,correction_of))
        aid=int(cur.lastrowid); audit_in(c,annotator,"created" if prior is None else "corrected","quality_annotation",aid,{"example_id":example_id,"version":version,"correction_of":correction_of,"status":status})
        if status=="complete":complete_assignment_in(c,annotator,"quality_example",example_id)
    return aid

def annotation_history(example_id: int|None=None) -> list[dict[str,Any]]:
    q="""SELECT a.*,x.example_key,x.input_text,x.task_type,x.language,x.is_demo,g.name AS guideline_name,g.version AS guideline_version
        FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id LEFT JOIN annotation_guidelines g ON g.id=a.guideline_id"""
    args=()
    if example_id is not None: q+=" WHERE a.example_id=?"; args=(example_id,)
    out=rows(q+" ORDER BY a.example_id,a.annotator,a.version DESC",args)
    for x in out:
        x["labels"]=_json(x.pop("labels_json"),{}); x["error_categories"]=_json(x.pop("error_categories_json"),[])
    return out

def _latest_real_completed() -> list[dict[str,Any]]:
    records=rows("""SELECT a.*,x.task_type,x.is_demo,g.name AS guideline_name,g.version AS guideline_version
        FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id
        LEFT JOIN annotation_guidelines g ON g.id=a.guideline_id
        WHERE a.status='complete' AND x.is_demo=0 ORDER BY a.example_id,a.annotator,a.version DESC""")
    latest={}
    for r in records: latest.setdefault((r["example_id"],r["annotator"].strip().casefold()),r)
    return list(latest.values())

def _agreement_stats(paired:list[tuple[int,dict[str,Any],dict[str,Any]]])->dict[str,Any]:
    n=len(paired); agree=sum(a["primary_label"].strip().casefold()==b["primary_label"].strip().casefold() for _,a,b in paired)
    exact=agree/n if n else None
    labels={x["primary_label"].strip().casefold() for _,a,b in paired for x in (a,b)}
    kappa=None;reason=None
    if n<2:reason="Cohen's kappa is unavailable with fewer than two paired examples."
    elif not labels:reason="No valid paired labels are available."
    else:
        p_a={label:sum(a["primary_label"].strip().casefold()==label for _,a,_ in paired)/n for label in labels}
        p_b={label:sum(b["primary_label"].strip().casefold()==label for _,_,b in paired)/n for label in labels}
        expected=sum(p_a[label]*p_b[label] for label in labels)
        if math.isclose(1-expected,0,abs_tol=1e-12):reason="Cohen's kappa is undefined because expected agreement is 1 (degenerate class distribution)."
        else:kappa=(exact-expected)/(1-expected)
    category=defaultdict(lambda:[0,0])
    for _,a,b in paired:
        values=category[a["task_type"]];values[1]+=1
        values[0]+=int(a["primary_label"].strip().casefold()==b["primary_label"].strip().casefold())
    return {"paired_examples":n,"agreement_count":agree,"disagreement_count":n-agree,"exact_agreement":exact,
        "cohen_kappa":kappa,"kappa_unavailable_reason":reason,
        "category_agreement":{k:{"n":v[1],"exact_agreement":v[0]/v[1]} for k,v in category.items()}}

def agreement_report() -> dict[str,Any]:
    ann=_latest_real_completed(); by_example=defaultdict(list)
    for a in ann: by_example[a["example_id"]].append(a)
    by_guideline=defaultdict(list);over_annotated=0;mixed_guidelines=0;unlinked_examples=0
    for example_id,items in by_example.items():
        if len(items)>2:over_annotated+=1;continue
        if len(items)!=2:continue
        if items[0]["guideline_id"] is None or items[1]["guideline_id"] is None:
            unlinked_examples+=1;continue
        if items[0]["guideline_id"]!=items[1]["guideline_id"]:
            mixed_guidelines+=1;continue
        by_guideline[items[0]["guideline_id"]].append((example_id,*items))
    groups={}
    for guideline_id,pairs in by_guideline.items():
        first=pairs[0][1]
        groups[str(guideline_id)]={"guideline_id":guideline_id,"name":first.get("guideline_name"),
            "version":first.get("guideline_version"),**_agreement_stats(pairs)}
    paired=[pair for pairs in by_guideline.values() for pair in pairs]
    if len(groups)==1:
        overall=_agreement_stats(paired)
    else:
        overall=_agreement_stats([])
        if len(groups)>1:
            overall.update({"paired_examples":len(paired),"agreement_count":sum(x["agreement_count"] for x in groups.values()),
                "disagreement_count":sum(x["disagreement_count"] for x in groups.values()),
                "kappa_unavailable_reason":"Agreement spans multiple guideline versions; inspect the separate per-version results."})
        elif unlinked_examples or not groups:overall["kappa_unavailable_reason"]="Agreement requires two annotations linked to the same guideline version."
    disagreements=[]
    for example_id,a,b in paired:
        if a["primary_label"].strip().casefold()==b["primary_label"].strip().casefold():continue
        example=rows("SELECT id,example_key,input_text,task_type,language FROM quality_examples WHERE id=?",(example_id,))[0]
        disagreements.append({"example":example,"annotator_a":a,"annotator_b":b,"guideline_id":a["guideline_id"]})
    error_counts=Counter(cat for x in ann for cat in _json(x.get("error_categories_json"),[]))
    labels=[x["primary_label"].strip().casefold() for _,a,b in paired for x in (a,b)]
    max_share=(max(Counter(labels).values())/(2*len(paired))) if len(groups)==1 and paired and labels else 0
    warnings=[]
    if 0<len(paired)<10:warnings.append("Fewer than 10 paired examples: agreement and kappa are unstable and descriptive only.")
    if not paired:warnings.append("No real examples have two completed annotations linked to the same guideline version; demo samples are excluded.")
    if len(groups)>1:warnings.append("Multiple guideline versions are present; only separate per-version metrics are reported.")
    if unlinked_examples:warnings.append(f"{unlinked_examples} example(s) have unlinked guideline annotations and are excluded from agreement metrics.")
    if mixed_guidelines:warnings.append(f"{mixed_guidelines} example(s) have annotations from different guideline versions and are excluded from agreement metrics.")
    if max_share>=0.8:warnings.append("One label accounts for at least 80% of paired decisions; prevalence can make kappa misleading.")
    if over_annotated:warnings.append(f"{over_annotated} real example(s) have more than two distinct completed annotators and are omitted from the two-annotator pair metric.")
    overall.update({"real_examples_with_annotations":len(by_example),"unlinked_guideline_annotations":sum(x["guideline_id"] is None for x in ann),
        "unlinked_guideline_examples":unlinked_examples,"mixed_guideline_examples":mixed_guidelines,
        "guideline_version_count":len(groups),"by_guideline_version":groups,
        "common_error_categories":[{"category":k,"count":v} for k,v in error_counts.most_common()],
        "disagreements":disagreements,"warnings":warnings,"demo_annotations_excluded":True})
    return overall

def adjudicate(example_id: int, annotation_a_id: int, annotation_b_id: int, adjudicator: str,
               final_label: str, final_labels: dict[str,Any], rationale: str) -> int:
    adjudicator=adjudicator.strip() if isinstance(adjudicator,str) else ""
    final_label=final_label.strip() if isinstance(final_label,str) else ""
    rationale=rationale.strip() if isinstance(rationale,str) else ""
    if not adjudicator or not final_label or not rationale: raise ValueError("Adjudicator, final label, and rationale are required.")
    with connection() as c:
        records=c.execute("SELECT id,example_id,annotator,status FROM quality_annotations WHERE id IN (?,?)",(annotation_a_id,annotation_b_id)).fetchall()
        if len(records)!=2 or any(int(x["example_id"])!=example_id or x["status"]!="complete" for x in records): raise ValueError("Choose two completed annotations from the selected example.")
        if records[0]["annotator"].strip().casefold()==records[1]["annotator"].strip().casefold(): raise ValueError("Adjudication requires two distinct annotators.")
        cur=c.execute("INSERT INTO quality_adjudications(example_id,annotation_a_id,annotation_b_id,adjudicator,final_label,final_labels_json,rationale) VALUES(?,?,?,?,?,?,?)",
            (example_id,annotation_a_id,annotation_b_id,adjudicator,final_label,json.dumps(final_labels,ensure_ascii=False),rationale))
        jid=int(cur.lastrowid); audit_in(c,adjudicator,"adjudicated","quality_example",example_id,{"adjudication_id":jid,"final_label":final_label})
    return jid

def adjudication_history() -> list[dict[str,Any]]:
    out=rows("""SELECT d.*,x.example_key,x.input_text,x.task_type FROM quality_adjudications d JOIN quality_examples x ON x.id=d.example_id ORDER BY d.id DESC""")
    for x in out: x["final_labels"]=_json(x.pop("final_labels_json"),{})
    return out

def export_annotations_jsonl() -> str:
    return "\n".join(json.dumps(item,ensure_ascii=False) for item in annotation_history())

def export_annotations_csv() -> str:
    out=io.StringIO(); data=annotation_history(); fields=list(data[0]) if data else ["id","example_id","example_key","input_text","task_type","language","annotator","version","primary_label","labels","notes","evidence","is_ambiguous","error_categories","guideline_name","guideline_version","status","correction_of","created_at"]
    writer=csv.DictWriter(out,fieldnames=fields); writer.writeheader()
    for row in data: writer.writerow(safe_csv_row({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()}))
    return out.getvalue()

def export_demo_dataset() -> str:
    return DEMO_DATASET.read_text(encoding="utf-8")

def export_demo_csv() -> str:
    payload=json.loads(export_demo_dataset()); out=io.StringIO()
    fields=["id","synthetic","task_type","language","input","guidelines_json","reference_labels_json","annotator_decisions_json","ambiguous","error_categories_json","disagreement","adjudicated_result","adjudication_rationale","support_case_json"]
    writer=csv.DictWriter(out,fieldnames=fields); writer.writeheader()
    for item in payload["examples"]:
        writer.writerow(safe_csv_row({"id":item["id"],"synthetic":True,"task_type":item["task_type"],"language":item["language"],"input":item["input"],
            "guidelines_json":json.dumps(payload["guidelines"],ensure_ascii=False),"reference_labels_json":json.dumps(item.get("reference_labels",{}),ensure_ascii=False),
            "annotator_decisions_json":json.dumps(item.get("annotator_decisions",[]),ensure_ascii=False),"ambiguous":item.get("ambiguous",False),
            "error_categories_json":json.dumps(item.get("error_categories",[]),ensure_ascii=False),"disagreement":item.get("disagreement",False),
            "adjudicated_result":item.get("adjudicated_result",""),"adjudication_rationale":item.get("adjudication_rationale",""),
            "support_case_json":json.dumps(item.get("support_case",{}),ensure_ascii=False)}))
    return out.getvalue()

def dashboard() -> dict[str,Any]:
    examples_all=rows("SELECT id,expected_annotators FROM quality_examples WHERE is_demo=0")
    completed=0; pending=0; annotated=0
    for ex in examples_all:
        count=rows("SELECT COUNT(DISTINCT lower(trim(annotator))) AS n FROM quality_annotations WHERE example_id=? AND status='complete'",(ex["id"],))[0]["n"]
        if count: annotated+=1
        if count>=ex["expected_annotators"]: completed+=1
        else: pending+=1
    adjudications=adjudication_history(); outcomes=Counter()
    for x in adjudications:
        a=rows("SELECT primary_label FROM quality_annotations WHERE id=?",(x["annotation_a_id"],))
        b=rows("SELECT primary_label FROM quality_annotations WHERE id=?",(x["annotation_b_id"],))
        if a and b:
            same_a=x["final_label"].strip().casefold()==a[0]["primary_label"].strip().casefold()
            same_b=x["final_label"].strip().casefold()==b[0]["primary_label"].strip().casefold()
            outcomes["matched_both"]+=int(same_a and same_b)
            outcomes["matched_annotator_a"]+=int(same_a and not same_b)
            outcomes["matched_annotator_b"]+=int(same_b and not same_a)
            outcomes["new_or_other_label"]+=int(not same_a and not same_b)
    return {"example_count":len(examples_all),"annotated_examples":annotated,"completed_reviews":completed,"pending_reviews":pending,
            "demo_examples":rows("SELECT COUNT(*) AS n FROM quality_examples WHERE is_demo=1")[0]["n"],
            "agreement":agreement_report(),"adjudication_count":len(adjudications),"adjudication_outcomes":dict(outcomes)}


def reviewer_quality_summary() -> list[dict[str, Any]]:
    """Compute per-reviewer metrics over real (non-demo) records only."""
    ann_rows = rows(
        """SELECT a.example_id, a.annotator, a.status, a.version, a.guideline_id, a.primary_label
           FROM quality_annotations a
           JOIN quality_examples x ON x.id = a.example_id
           WHERE x.is_demo = 0
           ORDER BY a.example_id, a.annotator, a.version DESC"""
    )
    report = agreement_report()
    by_example = defaultdict(list)
    latest_completed = _latest_real_completed()
    for r in latest_completed:
        by_example[r["example_id"]].append(r)

    stats: dict[str, dict[str, Any]] = {}
    for row in ann_rows:
        key = row["annotator"].strip().casefold()
        slot = stats.setdefault(
            key,
            {
                "reviewer": row["annotator"].strip(),
                "completed_reviews": 0,
                "draft_reviews": 0,
                "correction_versions": 0,
                "paired_examples": 0,
                "agreements": 0,
                "disagreements": 0,
                "adjudications": 0,
            },
        )
        if row["status"] == "complete":
            slot["completed_reviews"] += 1
        else:
            slot["draft_reviews"] += 1
        if int(row["version"]) > 1:
            slot["correction_versions"] += 1

    # Count paired agreements & disagreements strictly under matched guideline versions on real examples.
    for _, items in by_example.items():
        if len(items) != 2:
            continue
        a, b = items[0], items[1]
        if a["guideline_id"] is None or b["guideline_id"] is None or a["guideline_id"] != b["guideline_id"]:
            continue
        agreed = a["primary_label"].strip().casefold() == b["primary_label"].strip().casefold()
        for ann in (a, b):
            key = ann["annotator"].strip().casefold()
            if key in stats:
                stats[key]["paired_examples"] += 1
                if agreed:
                    stats[key]["agreements"] += 1
                else:
                    stats[key]["disagreements"] += 1

    for adj in adjudication_history():
        for ann_id in (adj["annotation_a_id"], adj["annotation_b_id"]):
            match = rows("SELECT annotator FROM quality_annotations WHERE id=?", (ann_id,))
            if match:
                key = match[0]["annotator"].strip().casefold()
                if key in stats:
                    stats[key]["adjudications"] += 1

    out: list[dict[str, Any]] = []
    for item in sorted(stats.values(), key=lambda x: (-x["completed_reviews"], x["reviewer"])):
        paired = item["paired_examples"]
        out.append(
            {
                **item,
                "agreement_rate": round(item["agreements"] / paired, 3) if paired else None,
                "disagreement_rate": round(item["disagreements"] / paired, 3) if paired else None,
                "real_records_only": True,
                "global_warnings": len(report["warnings"]),
            }
        )
    return out


def example_workflow_status(example_id: int) -> dict[str, Any]:
    """Summarize progress through the 7-stage independent review & adjudication workflow."""
    ex = rows("SELECT * FROM quality_examples WHERE id=?", (example_id,))
    if not ex:
        raise ValueError("Example not found.")
    example = ex[0]
    history = annotation_history(example_id)
    latest_by_annotator: dict[str, dict[str, Any]] = {}
    draft_count = 0
    for item in history:
        if item["status"] == "complete":
            latest_by_annotator.setdefault(item["annotator"].strip().casefold(), item)
        else:
            draft_count += 1
    completed = list(latest_by_annotator.values())
    guideline_ids = {c["guideline_id"] for c in completed}
    adjudications = rows("SELECT * FROM quality_adjudications WHERE example_id=? ORDER BY id DESC", (example_id,))
    agreement_state = "insufficient_reviews"
    if example["is_demo"]:
        agreement_state = "synthetic_demo_excluded"
    elif len(completed) >= 2:
        first_two = completed[:2]
        if any(c["guideline_id"] is None for c in first_two):
            agreement_state = "unlinked_guideline"
        elif first_two[0]["guideline_id"] != first_two[1]["guideline_id"]:
            agreement_state = "guideline_mismatch"
        elif first_two[0]["primary_label"].strip().casefold() == first_two[1]["primary_label"].strip().casefold():
            agreement_state = "exact_agreement"
        else:
            agreement_state = "disagreement"

    return {
        "example_id": example_id,
        "is_demo": bool(example["is_demo"]),
        "expected_annotators": int(example["expected_annotators"]),
        "distinct_completed_annotators": len(completed),
        "draft_count": draft_count,
        "total_versions": len(history),
        "guideline_ids": sorted(g for g in guideline_ids if g is not None),
        "agreement_state": agreement_state,
        "adjudicated": bool(adjudications),
        "latest_adjudication": adjudications[0] if adjudications else None,
        "completed_reviews": completed,
    }
