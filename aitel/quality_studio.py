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

from aitel import taxonomy
from aitel.db import audit_in, connection, rows
from aitel.csv_safety import safe_csv_row
from aitel.training_ops import complete_assignment_in
from aitel.validation import validate_json_schema

TASK_TYPES=("Text classification","Sentiment annotation","Intent classification","Named entity recognition",
            "Hindi-English code-switching","Translation quality","Response quality classification","Safety classification",
            "Customer support response quality")
ERROR_CATEGORIES=("label-boundary confusion","unsupported inference","missed detail","scope mismatch",
                   "language comprehension","code-switch nuance","meaning change","register shift",
                   "unsupported factual claim","completeness omission","safety intent missed","other")
CANONICAL_ERROR_CATEGORIES=taxonomy.CANONICAL_ERROR_CODES
QA_STATUSES=("pending_review","approved","rejected","correction_required","resubmitted")
QA_DECISIONS=("approved","rejected","correction_required")
DATASET_PROVENANCE=("human_curated","imported_external","synthetic_demo","adjudicated_reference")
DEMO_DATASET=Path(__file__).resolve().parent.parent/"data"/"portfolio_demo_dataset.json"

def _json(value: Any, default: Any) -> Any:
    try: return json.loads(value) if isinstance(value,str) else default
    except (ValueError,TypeError): return default

def create_guideline(name: str, task_type: str, language: str, instructions: str,
                     label_definitions: dict[str,str], examples: list[dict[str,str]], creator: str,
                     *, label_schema: dict[str,Any]|None=None, validation_mode: str="advisory") -> int:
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
    if validation_mode not in {"advisory","strict"}:
        raise ValueError("Guideline validation mode must be 'advisory' or 'strict'.")
    if label_schema is not None:
        if not isinstance(label_schema,dict):
            raise ValueError("Guideline label schema must be a JSON object.")
        if label_schema:
            from jsonschema import Draft202012Validator
            try:
                Draft202012Validator.check_schema(label_schema)
            except Exception as exc:
                raise ValueError(f"Invalid guideline JSON Schema: {getattr(exc, 'message', str(exc))}") from None
    schema_text=json.dumps(label_schema or {},ensure_ascii=False)
    with connection() as c:
        version=int(c.execute("SELECT COALESCE(MAX(version),0)+1 FROM annotation_guidelines WHERE name=?",(name,)).fetchone()[0])
        cur=c.execute("INSERT INTO annotation_guidelines(name,version,task_type,language,instructions,label_definitions_json,examples_json,label_schema_json,validation_mode,created_by) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (name,version,task_type,language.strip(),instructions,json.dumps(label_definitions,ensure_ascii=False),json.dumps(examples,ensure_ascii=False),schema_text,validation_mode,creator))
        gid=int(cur.lastrowid); audit_in(c,creator,"created","annotation_guideline",gid,{"name":name,"version":version,"task_type":task_type,"validation_mode":validation_mode})
    return gid

def guideline_history(task_type: str|None=None) -> list[dict[str,Any]]:
    q="SELECT * FROM annotation_guidelines"; args=()
    if task_type: q+=" WHERE task_type=?"; args=(task_type,)
    out=rows(q+" ORDER BY name,version DESC",args)
    for item in out:
        item["label_definitions"]=_json(item.pop("label_definitions_json"),{})
        item["examples"]=_json(item.pop("examples_json"),[])
        item["label_schema"]=_json(item.pop("label_schema_json","{}"),{})
    return out

def create_dataset(name: str, task_type: str, creator: str, *, language_scope: str="Hindi-English",
                   description: str="", provenance_type: str="human_curated", is_demo: bool=False,
                   guideline_id: int|None=None, source_name: str="", metadata: dict[str,Any]|None=None) -> int:
    name=name.strip() if isinstance(name,str) else ""
    creator=creator.strip() if isinstance(creator,str) else ""
    language_scope=language_scope.strip() if isinstance(language_scope,str) else ""
    if not name or len(name)>160 or not creator or not language_scope:
        raise ValueError("Dataset name, language scope, and creator are required (name max 160 characters).")
    if task_type not in TASK_TYPES:
        raise ValueError("Choose a supported annotation task type.")
    if provenance_type not in DATASET_PROVENANCE:
        raise ValueError("Choose a supported dataset provenance type.")
    if metadata is not None and not isinstance(metadata,dict):
        raise ValueError("Dataset metadata must be a JSON object.")
    try:
        meta_json=json.dumps(metadata or {},ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError):
        raise ValueError("Dataset metadata must contain valid JSON data.") from None
    demo_flag=1 if (is_demo or provenance_type=="synthetic_demo") else 0
    with connection() as c:
        if c.execute("SELECT 1 FROM annotation_datasets WHERE lower(trim(name))=lower(trim(?))",(name,)).fetchone():
            raise ValueError(f'An annotation dataset named "{name}" already exists.')
        if guideline_id is not None:
            g=c.execute("SELECT task_type FROM annotation_guidelines WHERE id=?",(guideline_id,)).fetchone()
            if not g or g["task_type"]!=task_type:
                raise ValueError("Guideline version was not found or does not match the dataset task type.")
        cur=c.execute(
            "INSERT INTO annotation_datasets(name,task_type,language_scope,description,provenance_type,is_demo,guideline_id,source_name,metadata_json,created_by) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (name,task_type,language_scope,str(description or "").strip()[:4000],provenance_type,demo_flag,guideline_id,str(source_name or "").strip()[:300],meta_json,creator),
        )
        did=int(cur.lastrowid)
        audit_in(c,creator,"created","annotation_dataset",did,{"name":name,"task_type":task_type,"provenance_type":provenance_type,"is_demo":bool(demo_flag)})
    return did

def list_datasets(*, include_demo: bool=True) -> list[dict[str,Any]]:
    q="""SELECT d.*, g.name AS guideline_name, g.version AS guideline_version,
        (SELECT COUNT(*) FROM quality_examples x WHERE x.dataset_id=d.id) AS example_count,
        (SELECT COUNT(*) FROM language_reviews l WHERE l.dataset_id=d.id) AS language_review_count,
        (SELECT COUNT(*) FROM dataset_qa_findings f WHERE f.dataset_id=d.id AND f.review_status='open') AS open_findings_count
        FROM annotation_datasets d LEFT JOIN annotation_guidelines g ON g.id=d.guideline_id"""
    if not include_demo:
        q+=" WHERE d.is_demo=0"
    out=rows(q+" ORDER BY d.id DESC")
    for item in out:
        item["metadata"]=_json(item.pop("metadata_json","{}"),{})
    return out

def create_example(input_text: str, task_type: str, language: str, creator: str, expected_annotators: int=2,
                   *, dataset_id: int|None=None, item_metadata: dict[str,Any]|None=None) -> int:
    input_text=input_text.strip() if isinstance(input_text,str) else ""
    creator=creator.strip() if isinstance(creator,str) else ""
    if not input_text or len(input_text)>30000 or not creator: raise ValueError("Example text and creator are required (maximum 30,000 characters).")
    if task_type not in TASK_TYPES or not isinstance(language,str) or not language.strip(): raise ValueError("Choose a supported task type and language.")
    if isinstance(expected_annotators,bool) or not isinstance(expected_annotators,int) or not 1<=expected_annotators<=10: raise ValueError("Expected annotators must be from 1 to 10.")
    if item_metadata is not None and not isinstance(item_metadata,dict):
        raise ValueError("Item metadata must be a JSON object.")
    try:
        meta_json=json.dumps(item_metadata or {},ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError):
        raise ValueError("Item metadata must contain valid JSON data.") from None
    key="usr-"+uuid.uuid4().hex
    with connection() as c:
        is_demo=0
        if dataset_id is not None:
            ds=c.execute("SELECT id,is_demo FROM annotation_datasets WHERE id=?",(dataset_id,)).fetchone()
            if not ds: raise ValueError("Annotation dataset not found.")
            is_demo=int(ds["is_demo"])
        cur=c.execute("INSERT INTO quality_examples(example_key,input_text,task_type,language,is_demo,expected_annotators,dataset_id,item_metadata_json,created_by) VALUES(?,?,?,?,?,?,?,?,?)",
            (key,input_text,task_type,language.strip(),is_demo,expected_annotators,dataset_id,meta_json,creator))
        eid=int(cur.lastrowid); audit_in(c,creator,"created","quality_example",eid,{"task_type":task_type,"expected_annotators":expected_annotators,"dataset_id":dataset_id})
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

def examples(task_type: str|None=None, include_demo: bool=True, *, dataset_id: int|None=None) -> list[dict[str,Any]]:
    q="SELECT * FROM quality_examples"; clauses=[]; args=[]
    if task_type: clauses.append("task_type=?"); args.append(task_type)
    if not include_demo: clauses.append("is_demo=0")
    if dataset_id is not None: clauses.append("dataset_id=?"); args.append(dataset_id)
    if clauses: q+=" WHERE "+" AND ".join(clauses)
    out=rows(q+" ORDER BY is_demo,id DESC",tuple(args))
    for item in out:
        item["reference_labels"]=_json(item.pop("reference_labels_json"),{})
        item["demo_decisions"]=_json(item.pop("demo_decisions_json"),[])
        item["item_metadata"]=_json(item.pop("item_metadata_json","{}"),{})
    return out

def validate_annotation_against_guideline(primary_label: str, labels: dict[str,Any], guideline: dict[str,Any]) -> dict[str,Any]:
    definitions=_json(guideline.get("label_definitions_json"),{}) if "label_definitions_json" in guideline else (guideline.get("label_definitions") or {})
    schema=_json(guideline.get("label_schema_json","{}"),{}) if "label_schema_json" in guideline else (guideline.get("label_schema") or {})
    mode=guideline.get("validation_mode") or "advisory"
    allowed=[str(k) for k in definitions] if isinstance(definitions,dict) else []
    allowed_norm={k.strip().casefold() for k in allowed if k.strip()}
    label_ok=True if not allowed_norm else (primary_label.strip().casefold() in allowed_norm)
    schema_errors: list[str]=[]
    if isinstance(schema,dict) and schema:
        schema_errors=validate_json_schema(json.dumps(labels,ensure_ascii=False),json.dumps(schema,ensure_ascii=False))
    return {"valid":label_ok and not schema_errors,"validation_mode":mode,"label_in_definitions":label_ok,"allowed_labels":allowed,"schema_errors":schema_errors}

def save_annotation(example_id: int, annotator: str, primary_label: str, labels: dict[str,Any],
                    notes: str, evidence: str, ambiguous: bool, error_categories: list[str],
                    guideline_id: int|None=None, status: str="complete", *, strict_guideline: bool|None=None,
                    review_role: str="primary_annotator", source_origin: str="human",
                    correction_reason: str="") -> int:
    annotator=" ".join(annotator.strip().split()) if isinstance(annotator,str) else ""
    primary_label=primary_label.strip() if isinstance(primary_label,str) else ""
    if not annotator or len(annotator)>120 or not primary_label or len(primary_label)>2000: raise ValueError("Annotator and primary label are required (label maximum 2,000 characters).")
    if not isinstance(labels,dict) or len(labels)>100: raise ValueError("Structured labels must be a JSON object with at most 100 fields.")
    if review_role not in {"primary_annotator","independent_reviewer"}: raise ValueError("Choose a supported annotation review role.")
    if source_origin not in {"human","ai_suggestion"}: raise ValueError("Choose a supported annotation source origin.")
    try:
        labels_json=json.dumps(labels,ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError):
        raise ValueError("Structured labels must contain valid JSON data.") from None
    if any(not isinstance(x,str) or not (x in ERROR_CATEGORIES or taxonomy.is_supported_error_category(x)) for x in error_categories):
        raise ValueError("Choose supported error categories.")
    if status not in {"draft","complete"}: raise ValueError("Choose draft or complete status.")
    found=rows("SELECT * FROM quality_examples WHERE id=?",(example_id,))
    if not found: raise ValueError("Example not found.")
    guideline_row=None
    if guideline_id is not None:
        gids=rows("SELECT * FROM annotation_guidelines WHERE id=?",(guideline_id,))
        if not gids or gids[0]["task_type"]!=found[0]["task_type"]: raise ValueError("Guideline version does not match this example type.")
        guideline_row=gids[0]
        check=validate_annotation_against_guideline(primary_label,labels,guideline_row)
        enforce=check["validation_mode"]=="strict" if strict_guideline is None else bool(strict_guideline)
        if enforce and not check["label_in_definitions"]:
            raise ValueError(f"Primary label '{primary_label}' is not defined in the selected guideline.")
        if enforce and check["schema_errors"]:
            raise ValueError("Structured labels failed guideline JSON Schema validation: "+"; ".join(check["schema_errors"]))
    with connection() as c:
        prior=c.execute("SELECT id,version,qa_status,review_role FROM quality_annotations WHERE example_id=? AND lower(trim(annotator))=lower(trim(?)) ORDER BY version DESC LIMIT 1",(example_id,annotator)).fetchone()
        version=(int(prior["version"])+1) if prior else 1
        correction_of=int(prior["id"]) if prior else None
        effective_role=str(prior["review_role"]) if prior else review_role
        qa_status="resubmitted" if (prior and prior["qa_status"] in {"rejected","correction_required"} and status=="complete") else "pending_review"
        wf_status="Resubmitted" if qa_status=="resubmitted" else "Pending"
        cur=c.execute("INSERT INTO quality_annotations(example_id,annotator,version,primary_label,labels_json,notes,evidence,is_ambiguous,error_categories_json,guideline_id,status,correction_of,qa_status,review_workflow_status,review_role,source_origin,correction_reason) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (example_id,annotator,version,primary_label,labels_json,str(notes or "").strip()[:10000],str(evidence or "").strip()[:10000],int(bool(ambiguous)),json.dumps(error_categories,ensure_ascii=False),guideline_id,status,correction_of,qa_status,wf_status,effective_role,source_origin,str(correction_reason or "").strip()[:4000]))
        aid=int(cur.lastrowid); audit_in(c,annotator,"created" if prior is None else "corrected","quality_annotation",aid,{"example_id":example_id,"version":version,"correction_of":correction_of,"status":status,"qa_status":qa_status,"review_workflow_status":wf_status,"review_role":effective_role,"source_origin":source_origin})
        if status=="complete":complete_assignment_in(c,annotator,"quality_example",example_id)
    return aid

def annotation_history(example_id: int|None=None) -> list[dict[str,Any]]:
    q="""SELECT a.*,x.example_key,x.input_text,x.task_type,x.language,x.is_demo,x.dataset_id,g.name AS guideline_name,g.version AS guideline_version
        FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id LEFT JOIN annotation_guidelines g ON g.id=a.guideline_id"""
    args=()
    if example_id is not None: q+=" WHERE a.example_id=?"; args=(example_id,)
    out=rows(q+" ORDER BY a.example_id,lower(trim(a.annotator)),a.version DESC",args)
    for x in out:
        x["labels"]=_json(x.pop("labels_json"),{}); x["error_categories"]=_json(x.pop("error_categories_json"),[])
    return out

def _latest_real_completed() -> list[dict[str,Any]]:
    records=rows("""SELECT a.*,x.task_type,x.is_demo,g.name AS guideline_name,g.version AS guideline_version
        FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id
        LEFT JOIN annotation_guidelines g ON g.id=a.guideline_id
        WHERE a.status='complete' AND a.source_origin='human' AND x.is_demo=0 ORDER BY a.example_id,a.version DESC,a.id DESC""")
    latest={}
    for r in records: latest.setdefault((r["example_id"],taxonomy.normalize_identity(r["annotator"])),r)
    return list(latest.values())

def _agreement_stats(paired: list[tuple[int, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    from aitel import iaa_reliability

    valid_pairs = [
        (eid, a, b)
        for eid, a, b in paired
        if taxonomy.normalize_identity(a["annotator"]) != taxonomy.normalize_identity(b["annotator"])
    ]
    cat = iaa_reliability.cohen_kappa_categorical(
        [(taxonomy.normalize_identity(a["primary_label"]), taxonomy.normalize_identity(b["primary_label"])) for _, a, b in valid_pairs]
    )
    reason = cat["kappa_unavailable_reason"]
    if reason and "expected agreement is 1.0" in reason:
        reason = "Cohen's kappa is undefined because expected agreement is 1 (degenerate class distribution)."
    category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _, a, b in valid_pairs:
        values = category[a["task_type"]]
        values[1] += 1
        values[0] += int(taxonomy.normalize_identity(a["primary_label"]) == taxonomy.normalize_identity(b["primary_label"]))
    return {
        "paired_examples": cat["paired_examples"],
        "agreement_count": cat["agreement_count"],
        "disagreement_count": cat["disagreement_count"],
        "exact_agreement": cat["exact_agreement"],
        "cohen_kappa": cat["cohen_kappa"],
        "kappa_unavailable_reason": reason,
        "category_agreement": {k: {"n": v[1], "exact_agreement": v[0] / v[1]} for k, v in category.items()},
    }


def agreement_report() -> dict[str, Any]:
    """Summarize canonical human IAA metrics in the legacy dashboard shape (delegating stats to iaa_reliability)."""
    from aitel import iaa_reliability

    eligible = iaa_reliability._eligible_annotation_sets(version_basis="latest_eligible")
    canonical = iaa_reliability.categorical_iaa_report(version_basis="latest_eligible")
    diag = canonical["diagnostics"]
    selected = eligible["selected_by_example"]
    examples_meta = eligible["examples"]

    all_human_real = _latest_real_completed()
    unlinked_annotations = sum(1 for x in all_human_real if x["guideline_id"] is None)

    by_guideline_pairs: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for example_id, items in selected.items():
        if len(items) != 2:
            continue
        gid = int(items[0]["guideline_id"])
        by_guideline_pairs[gid].append((example_id, items[0], items[1]))

    groups: dict[str, Any] = {}
    for str_gid, canon_grp in canonical["by_guideline_version"].items():
        gid = int(str_gid)
        pairs = by_guideline_pairs.get(gid, [])
        if pairs:
            legacy_stats = _agreement_stats(pairs)
        else:
            cat = canon_grp["categorical"]
            legacy_stats = {
                "paired_examples": cat["paired_examples"],
                "agreement_count": cat["agreement_count"],
                "disagreement_count": cat["disagreement_count"],
                "exact_agreement": cat["exact_agreement"],
                "cohen_kappa": cat["cohen_kappa"],
                "kappa_unavailable_reason": cat["kappa_unavailable_reason"],
                "category_agreement": {},
            }
        groups[str_gid] = {
            "guideline_id": gid,
            "name": canon_grp.get("guideline_name"),
            "version": canon_grp.get("guideline_version"),
            **legacy_stats,
        }

    paired = [pair for pairs in by_guideline_pairs.values() for pair in pairs]
    if len(groups) == 1:
        sole = next(iter(groups.values()))
        overall = {
            "paired_examples": sole["paired_examples"],
            "agreement_count": sole["agreement_count"],
            "disagreement_count": sole["disagreement_count"],
            "exact_agreement": sole["exact_agreement"],
            "cohen_kappa": sole["cohen_kappa"],
            "kappa_unavailable_reason": sole["kappa_unavailable_reason"],
            "category_agreement": sole["category_agreement"],
        }
    else:
        overall = _agreement_stats([])
        if len(groups) > 1:
            overall.update(
                {
                    "paired_examples": sum(x["paired_examples"] for x in groups.values()),
                    "agreement_count": sum(x["agreement_count"] for x in groups.values()),
                    "disagreement_count": sum(x["disagreement_count"] for x in groups.values()),
                    "kappa_unavailable_reason": "Agreement spans multiple guideline versions; inspect the separate per-version results.",
                }
            )
        elif diag["excluded_unlinked_guideline_examples"] or not groups:
            overall["kappa_unavailable_reason"] = "Agreement requires two annotations linked to the same guideline version."

    disagreements = []
    for example_id, a, b in paired:
        if taxonomy.normalize_identity(a["primary_label"]) == taxonomy.normalize_identity(b["primary_label"]):
            continue
        example = examples_meta.get(example_id) or rows(
            "SELECT id,example_key,input_text,task_type,language FROM quality_examples WHERE id=?", (example_id,)
        )[0]
        disagreements.append({"example": example, "annotator_a": a, "annotator_b": b, "guideline_id": a["guideline_id"]})

    error_counts = Counter(cat for x in all_human_real for cat in _json(x.get("error_categories_json"), []))
    over_annotated = diag["multi_rater_examples"]
    unlinked_examples = diag["excluded_unlinked_guideline_examples"]
    mixed_guidelines = diag["excluded_mismatched_guideline_examples"]
    warnings = list(canonical["warnings"])
    if not paired and "No real examples have two completed annotations linked to the same guideline version; demo samples are excluded." not in warnings:
        warnings.append("No real examples have two completed annotations linked to the same guideline version; demo samples are excluded.")
    if len(groups) > 1:
        warnings.append("Multiple guideline versions are present; only separate per-version metrics are reported.")
    if over_annotated:
        warnings.append(f"{over_annotated} real example(s) have more than two distinct completed annotators and are omitted from the two-annotator pair metric.")

    overall.update(
        {
            "real_examples_with_annotations": len({x["example_id"] for x in all_human_real}),
            "unlinked_guideline_annotations": unlinked_annotations,
            "unlinked_guideline_examples": unlinked_examples,
            "mixed_guideline_examples": mixed_guidelines,
            "excluded_rejected_records": diag["excluded_rejected_records"],
            "guideline_version_count": len(groups),
            "by_guideline_version": groups,
            "common_error_categories": [{"category": k, "count": v} for k, v in error_counts.most_common()],
            "disagreements": disagreements,
            "warnings": list(dict.fromkeys(warnings)),
            "demo_annotations_excluded": True,
            "canonical_engine": "iaa_reliability",
        }
    )
    return overall

def adjudicate(example_id: int, annotation_a_id: int, annotation_b_id: int, adjudicator: str,
               final_label: str, final_labels: dict[str,Any], rationale: str,
               *, error_attribution: dict[str,Any]|None=None, adjudication_status: str="final",
               outcome: str="new_adjudicated_annotation") -> int:
    adjudicator=" ".join(adjudicator.strip().split()) if isinstance(adjudicator,str) else ""
    final_label=final_label.strip() if isinstance(final_label,str) else ""
    rationale=rationale.strip() if isinstance(rationale,str) else ""
    if not adjudicator or not final_label or not rationale: raise ValueError("Adjudicator, final label, and rationale are required.")
    if adjudication_status not in {"final","escalated"}: raise ValueError("Adjudication status must be 'final' or 'escalated'.")
    if outcome not in {"accepted_a","accepted_b","both_rejected","new_adjudicated_annotation","escalated"}:
        raise ValueError("Unsupported adjudication outcome.")
    if error_attribution is not None and not isinstance(error_attribution,dict): raise ValueError("Error attribution must be a JSON object.")
    with connection() as c:
        records=c.execute("SELECT id,example_id,annotator,status FROM quality_annotations WHERE id IN (?,?)",(annotation_a_id,annotation_b_id)).fetchall()
        if len(records)!=2 or any(int(x["example_id"])!=example_id or x["status"]!="complete" for x in records): raise ValueError("Choose two completed annotations from the selected example.")
        if taxonomy.normalize_identity(records[0]["annotator"])==taxonomy.normalize_identity(records[1]["annotator"]): raise ValueError("Adjudication requires two distinct annotators.")
        if any(taxonomy.normalize_identity(x["annotator"])==taxonomy.normalize_identity(adjudicator) for x in records):
            raise ValueError("Adjudicator cannot adjudicate their own annotation.")
        cur=c.execute("INSERT INTO quality_adjudications(example_id,annotation_a_id,annotation_b_id,adjudicator,final_label,final_labels_json,rationale,error_attribution_json,adjudication_status,outcome) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (example_id,annotation_a_id,annotation_b_id,adjudicator,final_label,json.dumps(final_labels,ensure_ascii=False),rationale,json.dumps(error_attribution or {},ensure_ascii=False),adjudication_status,outcome))
        jid=int(cur.lastrowid); audit_in(c,adjudicator,"adjudicated","quality_example",example_id,{"adjudication_id":jid,"final_label":final_label,"adjudication_status":adjudication_status,"outcome":outcome})
    return jid

def adjudication_history() -> list[dict[str,Any]]:
    out=rows("""SELECT d.*,x.example_key,x.input_text,x.task_type FROM quality_adjudications d JOIN quality_examples x ON x.id=d.example_id ORDER BY d.id DESC""")
    for x in out:
        x["final_labels"]=_json(x.pop("final_labels_json"),{})
        x["error_attribution"]=_json(x.pop("error_attribution_json","{}"),{})
    return out

def submit_qa_review(target_type: str, target_id: int, qa_reviewer: str, decision: str,
                     *, error_categories: list[str]|None=None, severity: str|None=None,
                     comments: str="", proposed_correction: dict[str,Any]|None=None) -> int:
    qa_reviewer=" ".join(qa_reviewer.strip().split()) if isinstance(qa_reviewer,str) else ""
    comments=comments.strip() if isinstance(comments,str) else ""
    if target_type not in {"quality_annotation","language_review"}:
        raise ValueError("QA review target must be 'quality_annotation' or 'language_review'.")
    if decision not in QA_DECISIONS or not qa_reviewer:
        raise ValueError("QA reviewer and supported decision ('approved', 'rejected', or 'correction_required') are required.")
    if decision in {"rejected","correction_required"} and not comments:
        raise ValueError("Reviewer comments are required when rejecting or requesting corrections.")
    if severity is not None and severity not in taxonomy.SEVERITY_LEVELS:
        raise ValueError("Choose a supported QA severity ('minor', 'major', or 'critical').")
    if proposed_correction is not None and not isinstance(proposed_correction,dict):
        raise ValueError("Proposed correction must be a JSON object.")
    normalized_errors=taxonomy.normalize_error_categories(error_categories or [])
    with connection() as c:
        if target_type=="quality_annotation":
            target=c.execute("SELECT id,annotator AS author,status FROM quality_annotations WHERE id=?",(target_id,)).fetchone()
        else:
            target=c.execute("SELECT id,evaluator AS author,status FROM language_reviews WHERE id=?",(target_id,)).fetchone()
        if not target:
            raise ValueError("Target review record was not found.")
        if target["status"]!="complete":
            raise ValueError("Only completed records can be QA-reviewed.")
        if taxonomy.normalize_identity(target["author"])==taxonomy.normalize_identity(qa_reviewer):
            raise ValueError("Self-review is not allowed: QA reviewer must differ from the original annotator.")
        wf_map={"approved":"Approved","rejected":"Rejected","correction_required":"Correction Requested"}
        wf_dec=wf_map[decision]
        cur=c.execute(
            "INSERT INTO annotation_qa_reviews(target_type,target_id,qa_reviewer,decision,error_categories_json,severity,reviewer_comments,proposed_correction_json,workflow_decision,decision_reason) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (target_type,target_id,qa_reviewer,decision,json.dumps(normalized_errors,ensure_ascii=False),severity,comments[:10000],json.dumps(proposed_correction or {},ensure_ascii=False),wf_dec,comments[:10000]),
        )
        qrid=int(cur.lastrowid)
        table="quality_annotations" if target_type=="quality_annotation" else "language_reviews"
        c.execute(f"UPDATE {table} SET qa_status=?,review_workflow_status=?,qa_reviewed_by=?,qa_reviewed_at=CURRENT_TIMESTAMP,qa_comment=? WHERE id=?",(decision,wf_dec,qa_reviewer,comments[:10000],target_id))
        audit_in(c,qa_reviewer,f"qa_{decision}",target_type,target_id,{"qa_review_id":qrid,"error_categories":normalized_errors,"severity":severity})
    return qrid

def qa_review_history(target_type: str|None=None, target_id: int|None=None) -> list[dict[str,Any]]:
    q="SELECT * FROM annotation_qa_reviews"; clauses=[]; args=[]
    if target_type is not None: clauses.append("target_type=?"); args.append(target_type)
    if target_id is not None: clauses.append("target_id=?"); args.append(target_id)
    if clauses: q+=" WHERE "+" AND ".join(clauses)
    out=rows(q+" ORDER BY id DESC",tuple(args))
    for item in out:
        item["error_categories"]=_json(item.pop("error_categories_json","[]"),[])
        item["proposed_correction"]=_json(item.pop("proposed_correction_json","{}"),{})
    return out

def qa_summary(*, dataset_id: int|None=None, include_demo: bool=False) -> dict[str,Any]:
    """Summarize QA status counts over real (non-demo by default) annotation and language review records."""
    clauses=["a.status='complete'"]
    args: list[Any]=[]
    if not include_demo:
        clauses.append("x.is_demo=0")
    if dataset_id is not None:
        clauses.append("x.dataset_id=?"); args.append(dataset_id)
    ann_rows=rows(f"SELECT a.id,a.qa_status FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id WHERE {' AND '.join(clauses)}",tuple(args))
    status_counts=Counter(r["qa_status"] for r in ann_rows)
    lang_clauses=["l.status='complete'"]
    lang_args: list[Any]=[]
    if not include_demo:
        lang_clauses.append("COALESCE(d.is_demo,0)=0 AND COALESCE(x.is_demo,0)=0")
    if dataset_id is not None:
        lang_clauses.append("l.dataset_id=?"); lang_args.append(dataset_id)
    lang_rows=rows(f"""SELECT l.id,l.qa_status FROM language_reviews l
        LEFT JOIN annotation_datasets d ON d.id=l.dataset_id
        LEFT JOIN quality_examples x ON x.id=l.example_id
        WHERE {' AND '.join(lang_clauses)}""",tuple(lang_args))
    lang_status_counts=Counter(r["qa_status"] for r in lang_rows)
    qa_reviews=qa_review_history()
    real_ann_ids={int(r["id"]) for r in ann_rows}; real_lang_ids={int(r["id"]) for r in lang_rows}
    filtered_reviews=[r for r in qa_reviews if (r["target_type"]=="quality_annotation" and int(r["target_id"]) in real_ann_ids) or (r["target_type"]=="language_review" and int(r["target_id"]) in real_lang_ids)]
    error_counts=Counter(cat for r in filtered_reviews for cat in r["error_categories"])
    severity_counts=Counter(r["severity"] for r in filtered_reviews if r.get("severity"))
    return {
        "annotation_total":len(ann_rows),
        "annotation_by_qa_status":{s:status_counts.get(s,0) for s in QA_STATUSES},
        "language_review_total":len(lang_rows),
        "language_review_by_qa_status":{s:lang_status_counts.get(s,0) for s in QA_STATUSES},
        "qa_reviews_logged":len(filtered_reviews),
        "error_category_counts":dict(error_counts),
        "severity_counts":dict(severity_counts),
        "demo_excluded":not include_demo,
    }

def export_annotations_jsonl() -> str:
    return "\n".join(json.dumps(item,ensure_ascii=False) for item in annotation_history())

def export_annotations_csv() -> str:
    out=io.StringIO(); data=annotation_history(); fields=list(data[0]) if data else ["id","example_id","example_key","input_text","task_type","language","dataset_id","annotator","version","primary_label","labels","notes","evidence","is_ambiguous","error_categories","guideline_name","guideline_version","status","correction_of","qa_status","qa_reviewed_by","qa_reviewed_at","qa_comment","created_at"]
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
        count=len({
            taxonomy.normalize_identity(r["annotator"])
            for r in rows("SELECT annotator FROM quality_annotations WHERE example_id=? AND status='complete' AND source_origin='human'",(ex["id"],))
        })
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
    """Compute per-reviewer metrics over real (non-demo), human-only records."""
    ann_rows = rows(
        """SELECT a.example_id, a.annotator, a.status, a.version, a.guideline_id, a.primary_label
           FROM quality_annotations a
           JOIN quality_examples x ON x.id = a.example_id
           WHERE x.is_demo = 0 AND a.source_origin = 'human'
           ORDER BY a.example_id, a.version DESC, a.id DESC"""
    )
    report = agreement_report()
    by_example = defaultdict(list)
    latest_completed = _latest_real_completed()
    for r in latest_completed:
        by_example[r["example_id"]].append(r)

    stats: dict[str, dict[str, Any]] = {}
    for row in ann_rows:
        key = taxonomy.normalize_identity(row["annotator"])
        slot = stats.setdefault(
            key,
            {
                "reviewer": " ".join(row["annotator"].strip().split()),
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
        if taxonomy.normalize_identity(a["annotator"]) == taxonomy.normalize_identity(b["annotator"]):
            continue
        if a["guideline_id"] is None or b["guideline_id"] is None or a["guideline_id"] != b["guideline_id"]:
            continue
        agreed = taxonomy.normalize_identity(a["primary_label"]) == taxonomy.normalize_identity(b["primary_label"])
        for ann in (a, b):
            key = taxonomy.normalize_identity(ann["annotator"])
            if key in stats:
                stats[key]["paired_examples"] += 1
                if agreed:
                    stats[key]["agreements"] += 1
                else:
                    stats[key]["disagreements"] += 1

    for adj in adjudication_history():
        for ann_id in (adj["annotation_a_id"], adj["annotation_b_id"]):
            match = rows("SELECT annotator FROM quality_annotations WHERE id=? AND source_origin='human'", (ann_id,))
            if match:
                key = taxonomy.normalize_identity(match[0]["annotator"])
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
        if item["status"] == "complete" and item.get("source_origin", "human") == "human":
            latest_by_annotator.setdefault(taxonomy.normalize_identity(item["annotator"]), item)
        elif item["status"] == "draft" and item.get("source_origin", "human") == "human":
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
