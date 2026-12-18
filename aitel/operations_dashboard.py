"""Cross-module AI training operations metrics from saved records only."""
from __future__ import annotations
import json
from aitel.db import rows
from aitel import quality_studio,training_ops,error_analysis

def summary()->dict:
    scalar=lambda sql:rows(sql)[0]["n"]
    agreement=quality_studio.agreement_report()
    performance=training_ops.performance_summary()
    production=rows("""SELECT ca.score_json FROM calibration_attempts ca JOIN golden_dataset_versions v ON v.id=ca.version_id
        WHERE ca.status IN ('submitted','reviewed') AND v.status='approved'""")
    correct=total=0
    for x in production:
        try:score=json.loads(x["score_json"]);correct+=int(score.get("correct_count",0));total+=int(score.get("total_count",0))
        except (TypeError,ValueError):pass
    provenance=rows("""SELECT ve.provenance_type,COUNT(*) n FROM golden_datasets d JOIN golden_dataset_versions v ON v.dataset_id=d.id AND v.version_number=d.current_version
        JOIN golden_version_examples ve ON ve.version_id=v.id WHERE d.status<>'archived' GROUP BY ve.provenance_type""")
    trends=rows("SELECT date(created_at) AS day,status,COUNT(*) AS count FROM quality_flags WHERE created_at>=datetime('now','-30 day') GROUP BY date(created_at),status ORDER BY day")
    active_flags=rows("SELECT status,COUNT(*) AS n FROM quality_flags WHERE status<>'resolved' GROUP BY status")
    return {
        "annotation_operations":{"total_examples":scalar("SELECT COUNT(*) n FROM quality_examples"),"real_examples":scalar("SELECT COUNT(*) n FROM quality_examples WHERE is_demo=0"),"synthetic_examples":scalar("SELECT COUNT(*) n FROM quality_examples WHERE is_demo=1"),
            "completed_quality_annotations":scalar("SELECT COUNT(*) n FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id WHERE x.is_demo=0 AND a.source_origin='human' AND a.status='complete'"),"pending_legacy_tasks":scalar("SELECT COUNT(*) n FROM tasks WHERE status<>'Complete'"),
            "corrected_annotation_versions":scalar("SELECT COUNT(*) n FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id WHERE x.is_demo=0 AND a.source_origin='human' AND a.status='complete' AND a.correction_of IS NOT NULL"),"adjudications":scalar("SELECT COUNT(*) n FROM quality_adjudications d JOIN quality_examples x ON x.id=d.example_id WHERE x.is_demo=0"),
            "flagged_examples":scalar("SELECT COUNT(DISTINCT source_record_id) n FROM quality_flags WHERE source_module='quality_example' AND status<>'resolved'"),
            "unresolved_disagreements":agreement["disagreement_count"]},
        "quality_control":{"active_flags":sum(x["n"] for x in active_flags),"by_status":{x["status"]:x["n"] for x in active_flags},"flag_trends_30d":trends,
            "automated_evaluation_failures":scalar("SELECT COUNT(*) n FROM automated_evaluations WHERE status IN ('failed','partially_completed')")},
        "evaluators":{"known_labels":len(performance),"activity":performance,"production_reference_accuracy":{"correct":correct,"n":total,"accuracy":correct/total if total else None,"warning":"Fewer than 10 production reference decisions; descriptive only." if total<10 else None},
            "calibration_attempts":{"total":scalar("SELECT COUNT(*) n FROM calibration_attempts"),"submitted":scalar("SELECT COUNT(*) n FROM calibration_attempts WHERE status IN ('submitted','reviewed')"),
                "production_submitted":scalar("SELECT COUNT(*) n FROM calibration_attempts a JOIN golden_dataset_versions v ON v.id=a.version_id WHERE a.status IN ('submitted','reviewed') AND v.status='approved'"),
                "demo_submitted":scalar("SELECT COUNT(*) n FROM calibration_attempts a JOIN golden_dataset_versions v ON v.id=a.version_id WHERE a.status IN ('submitted','reviewed') AND v.status='approved_demo'")},
            "exact_interannotator_agreement":{"agreement_count":agreement["agreement_count"],"n":agreement["paired_examples"],"rate":agreement["exact_agreement"],"kappa":agreement["cohen_kappa"],"warnings":agreement["warnings"]}},
        "golden_datasets":{"total":scalar("SELECT COUNT(*) n FROM golden_datasets"),"approved_production":scalar("SELECT COUNT(*) n FROM golden_datasets WHERE status='approved'"),
            "approved_demo":scalar("SELECT COUNT(*) n FROM golden_datasets WHERE status='approved_demo'"),"versions":scalar("SELECT COUNT(*) n FROM golden_dataset_versions"),
            "examples_by_provenance":{x["provenance_type"]:x["n"] for x in provenance}},
        "errors":error_analysis.report()
    }
