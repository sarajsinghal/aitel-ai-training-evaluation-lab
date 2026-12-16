"""Human review of supplied RAG contexts, distinct from generated-answer quality."""
from __future__ import annotations
import csv,io,json
from typing import Any
from aitel.db import audit_in,connection,rows
from aitel.csv_safety import safe_csv_row

RETRIEVAL_DIMENSIONS=("context_relevance","context_precision","context_recall")
GENERATION_DIMENSIONS=("answer_relevance","faithfulness","groundedness","unsupported_claims")
ALL_DIMENSIONS=RETRIEVAL_DIMENSIONS+GENERATION_DIMENSIONS

def save_review(query:str,retrieved_context:str,generated_answer:str,reference_answer:str|None,expected_evidence:str,
                retrieved_documents:list[dict[str,Any]],scores:dict[str,int],justification:str,reviewer:str,
                dataset_version_id:int|None=None,run_case_id:int|None=None,unsupported_claims:list[str]|None=None)->int:
    if not all(isinstance(x,str) and x.strip() for x in (query,retrieved_context,generated_answer,justification,reviewer)):
        raise ValueError("Query, retrieved context, generated answer, justification, and reviewer are required.")
    if reference_answer is not None and not isinstance(reference_answer,str):raise ValueError("Reference answer must be text or omitted.")
    if not isinstance(retrieved_documents,list) or any(not isinstance(x,dict) for x in retrieved_documents):raise ValueError("Retrieved document references must be a list of objects.")
    if set(scores)!=set(ALL_DIMENSIONS) or any(isinstance(x,bool) or not isinstance(x,int) or x not in range(1,6) for x in scores.values()):raise ValueError("Provide all seven retrieval and generation ratings from 1 to 5.")
    unsupported_claims=unsupported_claims or []
    if not isinstance(unsupported_claims,list) or any(not isinstance(x,str) or not x.strip() for x in unsupported_claims):raise ValueError("Unsupported claims must be a list of text entries.")
    with connection() as c:
        if dataset_version_id is not None and not c.execute("SELECT 1 FROM golden_dataset_versions WHERE id=?",(dataset_version_id,)).fetchone():raise ValueError("Dataset version was not found.")
        if run_case_id is not None:
            linked=c.execute("SELECT r.version_id FROM benchmark_run_cases c JOIN benchmark_runs r ON r.id=c.run_id WHERE c.id=?",(run_case_id,)).fetchone()
            if not linked:raise ValueError("Benchmark case was not found.")
            if dataset_version_id is not None and dataset_version_id!=linked["version_id"]:raise ValueError("The RAG case and selected dataset version do not match.")
            dataset_version_id=int(linked["version_id"])
        retrieval={k:scores[k] for k in RETRIEVAL_DIMENSIONS};generation={k:scores[k] for k in GENERATION_DIMENSIONS}
        cur=c.execute("INSERT INTO rag_reviews(run_case_id,dataset_version_id,query,retrieved_documents_json,retrieved_context,generated_answer,reference_answer,expected_evidence,retrieval_scores_json,generation_scores_json,unsupported_claims_json,justification,method,reviewer) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_case_id,dataset_version_id,query.strip(),json.dumps(retrieved_documents,ensure_ascii=False),retrieved_context.strip(),generated_answer.strip(),reference_answer,expected_evidence.strip(),json.dumps(retrieval,ensure_ascii=False),json.dumps(generation,ensure_ascii=False),json.dumps(unsupported_claims,ensure_ascii=False),justification.strip(),"human_review_v1",reviewer.strip()))
        rid=int(cur.lastrowid);audit_in(c,reviewer.strip(),"created","rag_review",rid,{"dataset_version_id":dataset_version_id,"run_case_id":run_case_id})
        return rid

def history(dataset_version_id:int|None=None)->list[dict[str,Any]]:
    q="SELECT r.*,d.name AS dataset_name,v.version_number FROM rag_reviews r LEFT JOIN golden_dataset_versions v ON v.id=r.dataset_version_id LEFT JOIN golden_datasets d ON d.id=v.dataset_id";args=()
    if dataset_version_id is not None:q+=" WHERE r.dataset_version_id=?";args=(dataset_version_id,)
    out=rows(q+" ORDER BY r.id DESC",args)
    for x in out:
        for field in ("retrieved_documents_json","retrieval_scores_json","generation_scores_json","unsupported_claims_json"):
            key=field.removesuffix("_json");x[key]=json.loads(x.pop(field))
    return out

def summary()->dict[str,Any]:
    items=history();out={"review_count":len(items),"retrieval":{},"generation":{}}
    for group,dims in (("retrieval",RETRIEVAL_DIMENSIONS),("generation",GENERATION_DIMENSIONS)):
        for dim in dims:
            vals=[x[group+"_scores"][dim] for x in items]
            out[group][dim]={"mean":sum(vals)/len(vals) if vals else None,"n":len(vals)}
    return out

def export_jsonl(dataset_version_id:int|None=None)->str:
    return "\n".join(json.dumps(x,ensure_ascii=False) for x in history(dataset_version_id))

def export_csv(dataset_version_id:int|None=None)->str:
    data=history(dataset_version_id);out=io.StringIO();fields=["id","dataset_name","version_number","run_case_id","query","retrieved_documents","retrieved_context","generated_answer","reference_answer","expected_evidence","retrieval_scores","generation_scores","unsupported_claims","justification","method","reviewer","created_at"]
    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
    for item in data:writer.writerow(safe_csv_row({k:(json.dumps(item[k],ensure_ascii=False) if isinstance(item.get(k),(dict,list)) else item.get(k)) for k in fields}))
    return out.getvalue()
