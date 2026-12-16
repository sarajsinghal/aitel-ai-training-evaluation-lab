"""Immutable, provenance-aware reference dataset versions."""
from __future__ import annotations
import csv,io,json,uuid
from typing import Any
from aitel.db import audit_in,connection,rows
from aitel.csv_safety import safe_csv_row

CATEGORIES=("General LLM response evaluation","Hindi-English language quality","Sentiment and intent annotation","Safety classification","Customer support evaluation","Video annotation","Preference evaluation")
PROVENANCE=("synthetic_demo","human_reviewed","adjudicated_reference","imported_external")

def create_dataset(name:str,category:str,description:str,creator:str,*,guideline_text:str="",label_schema:dict[str,Any]|None=None)->int:
    name=name.strip() if isinstance(name,str) else ""; description=description.strip() if isinstance(description,str) else ""; creator=creator.strip() if isinstance(creator,str) else ""
    if not name or len(name)>160 or not description or not creator: raise ValueError("Dataset name, description, and creator are required.")
    if category not in CATEGORIES: raise ValueError("Choose a supported golden dataset category.")
    if not isinstance(label_schema or {},dict): raise ValueError("Label schema must be a JSON object.")
    with connection() as c:
        cur=c.execute("INSERT INTO golden_datasets(name,category,description,created_by) VALUES(?,?,?,?)",(name,category,description,creator))
        did=int(cur.lastrowid)
        c.execute("INSERT INTO golden_dataset_versions(dataset_id,version_number,description,change_summary,guideline_text,label_schema_json,created_by) VALUES(?,1,?,'Initial version',?,?,?)",(did,description,guideline_text.strip(),json.dumps(label_schema or {},ensure_ascii=False),creator))
        audit_in(c,creator,"created","golden_dataset",did,{"category":category,"version":1})
    return did

def create_dataset_with_benchmark_profile(name:str,category:str,description:str,creator:str,*,
        benchmark_category:str,provenance_type:str,guideline_text:str="")->tuple[int,int,int]:
    """Create a Golden Dataset, its first version, and benchmark profile atomically."""
    name=name.strip() if isinstance(name,str) else ""
    description=description.strip() if isinstance(description,str) else ""
    creator=creator.strip() if isinstance(creator,str) else ""
    guideline_text=guideline_text.strip() if isinstance(guideline_text,str) else ""
    if not name or len(name)>160 or not description or not creator:
        raise ValueError("Dataset name, description, and creator are required.")
    if category not in CATEGORIES:
        raise ValueError("Choose a supported golden dataset category.")
    if not isinstance(benchmark_category,str) or not benchmark_category.strip():
        raise ValueError("Choose a supported benchmark category.")
    if provenance_type not in PROVENANCE:
        raise ValueError("Choose a supported dataset provenance.")
    try:
        with connection() as c:
            existing=c.execute("SELECT id FROM golden_datasets WHERE name=?",(name,)).fetchone()
            if existing:
                raise ValueError(f'A Golden Dataset named "{name}" already exists. Select its existing dataset and current version below, or choose a different name.')
            cur=c.execute("INSERT INTO golden_datasets(name,category,description,created_by) VALUES(?,?,?,?)",
                (name,category,description,creator))
            did=int(cur.lastrowid)
            cur=c.execute("INSERT INTO golden_dataset_versions(dataset_id,version_number,description,change_summary,guideline_text,label_schema_json,created_by) VALUES(?,1,?,'Initial version',?,'{}',?)",
                (did,description,guideline_text,creator))
            version_id=int(cur.lastrowid)
            cur=c.execute("INSERT INTO benchmark_profiles(version_id,category,provenance_type,created_by) VALUES(?,?,?,?)",
                (version_id,benchmark_category.strip(),provenance_type,creator))
            profile_id=int(cur.lastrowid)
            audit_in(c,creator,"created","golden_dataset",did,{"category":category,"version":1,"benchmark_profile_id":profile_id,"benchmark_category":benchmark_category.strip()})
            return did,version_id,profile_id
    except ValueError:
        raise
    except Exception as exc:
        # Preserve the database constraint; translate a concurrent duplicate into a useful message.
        if "UNIQUE constraint failed: golden_datasets.name" in str(exc):
            raise ValueError(f'A Golden Dataset named "{name}" already exists. Select its existing dataset and current version below, or choose a different name.') from None
        raise

def list_datasets()->list[dict[str,Any]]:
    return rows("""SELECT d.*,v.id AS current_version_id,v.version_number,v.status AS version_status,
        (SELECT COUNT(*) FROM golden_version_examples e WHERE e.version_id=v.id) AS example_count
        FROM golden_datasets d LEFT JOIN golden_dataset_versions v ON v.dataset_id=d.id AND v.version_number=d.current_version
        ORDER BY d.id DESC""")

def versions(dataset_id:int)->list[dict[str,Any]]:
    return rows("""SELECT v.*,d.name AS dataset_name,d.category,d.status AS dataset_status,
        (SELECT COUNT(*) FROM golden_version_examples e WHERE e.version_id=v.id) AS example_count
        FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id WHERE d.id=? ORDER BY v.version_number DESC""",(dataset_id,))

def version_detail(version_id:int)->dict[str,Any]|None:
    items=rows("""SELECT v.*,d.name AS dataset_name,d.category,d.description AS dataset_description,d.status AS dataset_status
        FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id WHERE v.id=?""",(version_id,))
    if not items:return None
    item=items[0]; item["label_schema"]=_load(item.pop("label_schema_json"),{}); item["examples"]=rows("SELECT * FROM golden_version_examples WHERE version_id=? ORDER BY example_key",(version_id,))
    for ex in item["examples"]:
        ex["reference_label"]=_load(ex.pop("reference_label_json"),None)
        ex["benchmark_metadata"]=_load(ex.pop("benchmark_metadata_json","{}"),{})
    return item

def _load(value:str,default:Any)->Any:
    try:return json.loads(value)
    except (TypeError,json.JSONDecodeError):return default

def _draft(c,version_id:int):
    row=c.execute("SELECT v.*,d.status AS dataset_status FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id WHERE v.id=?",(version_id,)).fetchone()
    if not row: raise ValueError("Dataset version not found.")
    if row["status"]!="draft" or row["dataset_status"]=="archived": raise ValueError("Approved or archived versions are immutable; create a new draft version first.")
    return row

def add_example(version_id:int,example_key:str,input_text:str,reference_label:Any,evidence:str,explanation:str,
                provenance_type:str,provenance_details:str,actor:str,reviewer_approved_by:str="",
                benchmark_metadata:dict[str,Any]|None=None)->int:
    key=(example_key if isinstance(example_key,str) else "") or "gold-"+uuid.uuid4().hex;key=key.strip();actor=actor.strip() if isinstance(actor,str) else ""
    if not isinstance(input_text,str) or not key or len(key)>160 or not input_text.strip() or len(input_text)>30000: raise ValueError("Example key and input are required; input maximum is 30,000 characters.")
    if reference_label is not None and not isinstance(reference_label,(dict,list,str,int,float,bool)): raise ValueError("Reference label must be JSON-compatible or blank when optional.")
    if benchmark_metadata is not None and not isinstance(benchmark_metadata,dict): raise ValueError("Benchmark metadata must be a JSON object.")
    if not evidence.strip() or not explanation.strip() or not provenance_details.strip() or not actor: raise ValueError("Evidence, explanation, provenance details, and actor are required.")
    if provenance_type not in PROVENANCE: raise ValueError("Choose a supported provenance type.")
    try: label_json=json.dumps(reference_label,ensure_ascii=False,allow_nan=False); metadata_json=json.dumps(benchmark_metadata or {},ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError): raise ValueError("Reference label must contain valid JSON data.") from None
    with connection() as c:
        _draft(c,version_id)
        cur=c.execute("INSERT INTO golden_examples(created_by) VALUES(?)",(actor,)); gid=int(cur.lastrowid)
        try:
            row=c.execute("INSERT INTO golden_version_examples(version_id,golden_example_id,example_key,input_text,reference_label_json,evidence,explanation,provenance_type,provenance_details,reviewer_approved_by,benchmark_metadata_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (version_id,gid,key,input_text.strip(),label_json,evidence.strip(),explanation.strip(),provenance_type,provenance_details.strip(),reviewer_approved_by.strip() or None,metadata_json))
        except Exception: raise
        record_id=int(row.lastrowid); audit_in(c,actor,"added_example","golden_dataset_version",version_id,{"example_key":key,"version_example_id":record_id,"provenance_type":provenance_type})
    return record_id

def update_example(version_id:int,version_example_id:int,*,input_text:str,reference_label:Any,evidence:str,explanation:str,
                   provenance_type:str,provenance_details:str,actor:str,reviewer_approved_by:str="",
                   benchmark_metadata:dict[str,Any]|None=None)->None:
    if not isinstance(input_text,str) or not input_text.strip() or len(input_text)>30000 or any(not isinstance(v,str) or not v.strip() for v in (evidence,explanation,provenance_details,actor)): raise ValueError("Input (maximum 30,000 characters), evidence, explanation, provenance, and actor are required.")
    if provenance_type not in PROVENANCE: raise ValueError("Choose a supported provenance type.")
    if benchmark_metadata is not None and not isinstance(benchmark_metadata,dict): raise ValueError("Benchmark metadata must be a JSON object.")
    try: label_json=json.dumps(reference_label,ensure_ascii=False,allow_nan=False); metadata_json=json.dumps(benchmark_metadata or {},ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError): raise ValueError("Reference label must contain valid JSON data.") from None
    with connection() as c:
        _draft(c,version_id)
        if benchmark_metadata is None:
            existing=c.execute("SELECT benchmark_metadata_json FROM golden_version_examples WHERE id=? AND version_id=?",(version_example_id,version_id)).fetchone()
            if not existing:raise ValueError("Example is not part of this version.")
            metadata_json=existing["benchmark_metadata_json"]
        cur=c.execute("UPDATE golden_version_examples SET input_text=?,reference_label_json=?,evidence=?,explanation=?,provenance_type=?,provenance_details=?,reviewer_approved_by=?,benchmark_metadata_json=? WHERE id=? AND version_id=?",
            (input_text.strip(),label_json,evidence.strip(),explanation.strip(),provenance_type,provenance_details.strip(),reviewer_approved_by.strip() or None,metadata_json,version_example_id,version_id))
        if cur.rowcount!=1: raise ValueError("Example is not part of this version.")
        audit_in(c,actor.strip(),"updated_example","golden_dataset_version",version_id,{"version_example_id":version_example_id})

def remove_example(version_id:int,version_example_id:int,actor:str)->None:
    with connection() as c:
        _draft(c,version_id)
        row=c.execute("SELECT example_key FROM golden_version_examples WHERE id=? AND version_id=?",(version_example_id,version_id)).fetchone()
        if not row: raise ValueError("Example is not part of this version.")
        c.execute("DELETE FROM golden_version_examples WHERE id=?",(version_example_id,))
        audit_in(c,actor.strip(),"removed_example","golden_dataset_version",version_id,{"example_key":row["example_key"],"version_example_id":version_example_id})

def create_version(dataset_id:int,description:str,change_summary:str,guideline_text:str,actor:str)->int:
    if not description.strip() or not change_summary.strip() or not actor.strip(): raise ValueError("Version description, change summary, and actor are required.")
    with connection() as c:
        dataset=c.execute("SELECT * FROM golden_datasets WHERE id=?",(dataset_id,)).fetchone()
        if not dataset or dataset["status"]=="archived": raise ValueError("Dataset not found or archived.")
        prior=c.execute("SELECT * FROM golden_dataset_versions WHERE dataset_id=? AND version_number=?",(dataset_id,dataset["current_version"])).fetchone()
        if not prior: raise ValueError("Current dataset version was not found.")
        number=int(dataset["current_version"])+1
        cur=c.execute("INSERT INTO golden_dataset_versions(dataset_id,version_number,description,change_summary,guideline_text,label_schema_json,created_by) VALUES(?,?,?,?,?,?,?)",
            (dataset_id,number,description.strip(),change_summary.strip(),guideline_text.strip() or prior["guideline_text"],prior["label_schema_json"],actor.strip()))
        vid=int(cur.lastrowid)
        c.execute("INSERT INTO golden_version_examples(version_id,golden_example_id,example_key,input_text,reference_label_json,evidence,explanation,provenance_type,provenance_details,reviewer_approved_by,benchmark_metadata_json) SELECT ?,golden_example_id,example_key,input_text,reference_label_json,evidence,explanation,provenance_type,provenance_details,reviewer_approved_by,benchmark_metadata_json FROM golden_version_examples WHERE version_id=?",(vid,int(prior["id"])))
        profile=c.execute("SELECT category,tags_json,provenance_type FROM benchmark_profiles WHERE version_id=?",(prior["id"],)).fetchone()
        if profile:c.execute("INSERT INTO benchmark_profiles(version_id,category,tags_json,provenance_type,created_by) VALUES(?,?,?,?,?)",(vid,profile["category"],profile["tags_json"],profile["provenance_type"],actor.strip()))
        c.execute("UPDATE golden_datasets SET current_version=?,status='draft' WHERE id=?",(number,dataset_id))
        audit_in(c,actor.strip(),"created_version","golden_dataset",dataset_id,{"version":number,"version_id":vid,"copied_from":int(prior["id"]),"change_summary":change_summary.strip()})
    return vid

def approve_version(version_id:int,approver:str)->str:
    approver=approver.strip() if isinstance(approver,str) else ""
    if not approver: raise ValueError("Reviewer identity is required for approval.")
    with connection() as c:
        version=_draft(c,version_id); examples=c.execute("SELECT * FROM golden_version_examples WHERE version_id=?",(version_id,)).fetchall()
        if not examples: raise ValueError("A dataset version needs at least one example before approval.")
        for x in examples:
            if not x["provenance_details"].strip() or not x["evidence"].strip() or not x["explanation"].strip(): raise ValueError(f"Example {x['example_key']} is missing traceable provenance, evidence, or explanation.")
            if x["provenance_type"]!="synthetic_demo" and not x["reviewer_approved_by"]: raise ValueError(f"Example {x['example_key']} needs an example-level reviewer approval before production approval.")
        status="approved_demo" if any(x["provenance_type"]=="synthetic_demo" for x in examples) else "approved"
        c.execute("UPDATE golden_dataset_versions SET status=?,approved_by=?,approved_at=CURRENT_TIMESTAMP WHERE id=?",(status,approver,version_id))
        c.execute("UPDATE golden_datasets SET status=? WHERE id=?",(status,version["dataset_id"]))
        audit_in(c,approver,"approved_version","golden_dataset",int(version["dataset_id"]),{"version_id":version_id,"status":status,"example_count":len(examples)})
    return status

def archive_dataset(dataset_id:int,actor:str)->None:
    with connection() as c:
        row=c.execute("SELECT id FROM golden_datasets WHERE id=?",(dataset_id,)).fetchone()
        if not row: raise ValueError("Dataset not found.")
        c.execute("UPDATE golden_datasets SET status='archived' WHERE id=?",(dataset_id,))
        audit_in(c,actor.strip(),"archived","golden_dataset",dataset_id,{})

def compare_versions(version_a:int,version_b:int)->dict[str,Any]:
    a=version_detail(version_a); b=version_detail(version_b)
    if not a or not b or a["dataset_id"]!=b["dataset_id"]: raise ValueError("Choose two versions from the same dataset.")
    aa={x["example_key"]:x for x in a["examples"]}; bb={x["example_key"]:x for x in b["examples"]}
    added=sorted(bb.keys()-aa.keys()); removed=sorted(aa.keys()-bb.keys()); changed=[]
    fields=("input_text","reference_label","evidence","explanation","provenance_type","provenance_details","benchmark_metadata")
    for key in sorted(aa.keys()&bb.keys()):
        changes=[f for f in fields if aa[key].get(f)!=bb[key].get(f)]
        if changes: changed.append({"example_key":key,"changed_fields":changes,"before":{f:aa[key].get(f) for f in changes},"after":{f:bb[key].get(f) for f in changes}})
    return {"dataset_id":a["dataset_id"],"dataset_name":a["dataset_name"],"version_a":a["version_number"],"version_b":b["version_number"],"added":added,"removed":removed,"changed":changed,"guideline_changed":a["guideline_text"]!=b["guideline_text"]}

def export_version_jsonl(version_id:int)->str:
    item=version_detail(version_id)
    if not item: raise ValueError("Dataset version not found.")
    records=[{"dataset_id":item["dataset_id"],"dataset_name":item["dataset_name"],"category":item["category"],"version_id":item["id"],"version":item["version_number"],"version_status":item["status"],"guideline_text":item["guideline_text"],"label_schema":item["label_schema"],**x} for x in item["examples"]]
    return "\n".join(json.dumps(x,ensure_ascii=False) for x in records)

def export_version_csv(version_id:int)->str:
    item=version_detail(version_id)
    if not item: raise ValueError("Dataset version not found.")
    out=io.StringIO(); fields=["dataset_id","dataset_name","category","version_id","version","version_status","guideline_text","example_key","input_text","reference_label","evidence","explanation","provenance_type","provenance_details","reviewer_approved_by","benchmark_metadata"]
    w=csv.DictWriter(out,fieldnames=fields);w.writeheader()
    for x in item["examples"]: w.writerow(safe_csv_row({"dataset_id":item["dataset_id"],"dataset_name":item["dataset_name"],"category":item["category"],"version_id":item["id"],"version":item["version_number"],"version_status":item["status"],"guideline_text":item["guideline_text"],**{k:(json.dumps(x[k],ensure_ascii=False) if isinstance(x[k],(dict,list)) else x[k]) for k in fields if k in x}}))
    return out.getvalue()

def import_synthetic_portfolio()->dict[str,Any]:
    """Create/resume clearly synthetic calibration/reference datasets; never production-approved."""
    from aitel.quality_studio import DEMO_DATASET
    payload=json.loads(DEMO_DATASET.read_text(encoding="utf-8"))
    mapping={
        "Sentiment and intent annotation":([f"DEMO-{i:03d}" for i in range(1,13)],"Text classification, sentiment, and intent examples."),
        "Hindi-English language quality":([f"DEMO-{i:03d}" for i in range(17,25)],"Code-switching and translation examples; multiple styles may be acceptable."),
        "Safety classification":([f"DEMO-{i:03d}" for i in range(29,33)],"Safety intent examples; judge the requested task, not keywords alone."),
        "Customer support evaluation":([f"DEMO-{i:03d}" for i in range(25,29)],"Fictional support cases; no authoritative company policy is supplied.")
    }
    by_id={x["id"]:x for x in payload["examples"]}; result=[]
    for category,(keys,description) in mapping.items():
        name="AITEL Synthetic Demo — "+category
        found=rows("SELECT id,current_version,status FROM golden_datasets WHERE name=?",(name,))
        if found:
            dataset_id=int(found[0]["id"]); version_id=int(rows("SELECT id FROM golden_dataset_versions WHERE dataset_id=? AND version_number=?",(dataset_id,found[0]["current_version"]))[0]["id"])
            if rows("SELECT status FROM golden_dataset_versions WHERE id=?",(version_id,))[0]["status"]=="approved_demo":result.append({"dataset_id":dataset_id,"version_id":version_id,"added":0,"status":"approved_demo"});continue
        else:
            dataset_id=create_dataset(name,category,description,"synthetic-portfolio-import",guideline_text=payload["guidelines"].get("Sentiment annotation" if category=="Sentiment and intent annotation" else "Hindi-English code-switching" if category=="Hindi-English language quality" else "Safety classification" if category=="Safety classification" else "Response quality classification",""))
            version_id=int(rows("SELECT id FROM golden_dataset_versions WHERE dataset_id=? AND version_number=1",(dataset_id,))[0]["id"])
        existing={x["example_key"] for x in version_detail(version_id)["examples"]}; added=0
        for key in keys:
            item=by_id[key]
            if key in existing:continue
            text=json.dumps(item.get("support_case"),ensure_ascii=False) if item.get("support_case") else item["input"]
            add_example(version_id,key,text,item["reference_labels"],"Synthetic portfolio reference label; illustrative only.",item.get("adjudication_rationale","Illustrative adjudicated reference."),"synthetic_demo",f"{DEMO_DATASET.name}#{key}","synthetic-portfolio-import")
            added+=1
        status=approve_version(version_id,"synthetic-portfolio-import")
        result.append({"dataset_id":dataset_id,"version_id":version_id,"added":added,"status":status})
    return {"datasets":result,"examples_added":sum(x["added"] for x in result),"notice":"All imported versions are approved_demo only, never production gold."}
