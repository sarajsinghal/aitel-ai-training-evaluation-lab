"""Read-only executive metrics assembled from AITEL's saved records."""
from __future__ import annotations

from typing import Any

from aitel import language_studio, quality_studio, rag_evaluation, taxonomy
from aitel.db import rows


def _count(sql: str, params: tuple[Any, ...] = ()) -> int:
    result = rows(sql, params)
    return int(result[0]["n"] or 0) if result else 0


def _grouped(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    return rows(sql, params)


def _reviewer_labels() -> int:
    # Count recorded normalized labels only; they are not authenticated accounts.
    all_rows = rows("""SELECT label FROM (
        SELECT annotator AS label FROM tasks
        UNION ALL SELECT annotator FROM quality_annotations WHERE source_origin='human' AND status='complete'
        UNION ALL SELECT evaluator FROM evaluations
        UNION ALL SELECT evaluator FROM language_reviews WHERE source_origin='human' AND status='complete'
        UNION ALL SELECT reviewer FROM preferences
        UNION ALL SELECT adjudicator FROM quality_adjudications
        UNION ALL SELECT evaluator FROM support_evaluations
        UNION ALL SELECT evaluator FROM video_evaluations
        UNION ALL SELECT annotator FROM video_events
        UNION ALL SELECT annotator FROM physical_error_records
        UNION ALL SELECT reviewer FROM video_review_records
        UNION ALL SELECT reviewer FROM rag_reviews
    ) WHERE trim(COALESCE(label,''))<>''""")
    return len({taxonomy.normalize_identity(r["label"]) for r in all_rows if r.get("label") and str(r["label"]).strip()})


def summary() -> dict[str, Any]:
    """Return current dashboard data without changing database records."""
    completed_legacy = _count("""SELECT COUNT(*) n FROM tasks WHERE status='Complete'
        AND trim(COALESCE(label,''))<>''""")
    completed_quality = _count("""SELECT COUNT(*) n FROM quality_annotations a
        JOIN quality_examples x ON x.id=a.example_id
        WHERE a.status='complete' AND a.source_origin='human' AND x.is_demo=0""")
    agreement = quality_studio.agreement_report()
    language = language_studio.summary()
    rag = rag_evaluation.summary()

    top_metrics = {
        "annotation_tasks": _count("SELECT COUNT(*) n FROM tasks"),
        "completed_annotations": completed_legacy + completed_quality,
        "completed_legacy_tasks": completed_legacy,
        "completed_real_quality_annotations": completed_quality,
        "human_evaluations": _count("SELECT COUNT(*) n FROM evaluations"),
        "automated_evaluations": _count("SELECT COUNT(*) n FROM automated_evaluations"),
        "benchmark_runs": _count("SELECT COUNT(*) n FROM benchmark_runs"),
        "benchmark_datasets": _count("""SELECT COUNT(DISTINCT v.dataset_id) n
            FROM benchmark_profiles p JOIN golden_dataset_versions v ON v.id=p.version_id"""),
        "calibration_attempts": _count("SELECT COUNT(*) n FROM calibration_attempts"),
        "quality_control_actions": _count("SELECT COUNT(*) n FROM quality_control_actions"),
    }

    real_reviewer_rows = _grouped("""SELECT a.annotator
        FROM quality_annotations a JOIN quality_examples x ON x.id=a.example_id
        WHERE x.is_demo=0 AND a.status='complete' AND a.source_origin='human'""")
    real_annotation = {
        "examples": _count("SELECT COUNT(*) n FROM quality_examples WHERE is_demo=0"),
        "completed_reviews": completed_quality,
        "reviewer_labels": len({taxonomy.normalize_identity(r["annotator"]) for r in real_reviewer_rows}),
        "adjudications": _count("""SELECT COUNT(*) n FROM quality_adjudications d
            JOIN quality_examples x ON x.id=d.example_id WHERE x.is_demo=0"""),
        "agreement": agreement,
        "review_activity": _grouped("""SELECT 'Legacy task annotations' AS workflow,COUNT(*) AS records
            FROM tasks WHERE status='Complete' AND trim(COALESCE(label,''))<>'' UNION ALL
            SELECT 'Guideline-linked quality reviews',COUNT(*) FROM quality_annotations a
            JOIN quality_examples x ON x.id=a.example_id
            WHERE x.is_demo=0 AND a.status='complete' AND a.source_origin='human'"""),
    }

    language_data = {
        **language,
        "correction_count": _count("""SELECT COUNT(*) n FROM language_reviews l
            LEFT JOIN annotation_datasets d ON d.id=l.dataset_id
            LEFT JOIN quality_examples x ON x.id=l.example_id
            WHERE l.status='complete' AND l.source_origin='human'
              AND COALESCE(d.is_demo,0)=0 AND COALESCE(x.is_demo,0)=0
              AND trim(l.corrected_text)<>''"""),
        "hinglish_count": _count("""SELECT COUNT(*) n FROM language_reviews l
            LEFT JOIN annotation_datasets d ON d.id=l.dataset_id
            LEFT JOIN quality_examples x ON x.id=l.example_id
            WHERE l.status='complete' AND l.source_origin='human'
              AND COALESCE(d.is_demo,0)=0 AND COALESCE(x.is_demo,0)=0
              AND (l.style IN ('Hinglish','Mixed-language') OR l.direction='Hindi-English mixed-language')"""),
    }

    qc_status = _grouped("""SELECT status,COUNT(*) AS records FROM quality_flags
        WHERE status<>'resolved' GROUP BY status ORDER BY status""")
    training = {
        "reviewer_labels": _reviewer_labels(),
        "assignments": _grouped("SELECT status,COUNT(*) AS records FROM evaluator_assignments GROUP BY status ORDER BY status"),
        "calibration": _grouped("""SELECT CASE WHEN v.status='approved_demo' THEN 'Demo only'
            WHEN v.status='approved' THEN 'Approved production' ELSE 'Other version status' END AS version_type,
            a.status,COUNT(*) AS records FROM calibration_attempts a
            JOIN golden_dataset_versions v ON v.id=a.version_id
            GROUP BY version_type,a.status ORDER BY version_type,a.status"""),
        "dataset_versions": _grouped("""SELECT status,COUNT(*) AS records FROM golden_dataset_versions
            GROUP BY status ORDER BY status"""),
        "qc_queue": qc_status,
        "qc_actions": _grouped("""SELECT action,COUNT(*) AS records FROM quality_control_actions
            GROUP BY action ORDER BY records DESC,action"""),
    }

    model_runs = _grouped("""SELECT provider_id,requested_model,COUNT(*) AS run_count
        FROM benchmark_runs GROUP BY provider_id,requested_model
        ORDER BY run_count DESC,provider_id,requested_model""")
    benchmarking = {
        "runs": _count("SELECT COUNT(*) n FROM benchmark_runs"),
        "models": model_runs,
        "prompt_versions": _count("SELECT COUNT(*) n FROM benchmark_prompts"),
        "prompt_runs": _count("SELECT COUNT(*) n FROM benchmark_runs WHERE prompt_version_id IS NOT NULL"),
        "available_runs": rows("""SELECT r.id,r.version_id,r.prompt_version_id,r.provider_id,
            r.requested_model,r.configuration_json,r.created_at,v.version_number,d.name AS dataset_name
            FROM benchmark_runs r JOIN golden_dataset_versions v ON v.id=r.version_id
            JOIN golden_datasets d ON d.id=v.dataset_id ORDER BY r.id DESC LIMIT 30"""),
        "categories": _grouped("""SELECT category,COUNT(*) AS profiles FROM benchmark_profiles
            GROUP BY category ORDER BY profiles DESC,category"""),
    }

    evaluations = {
        "human": _count("SELECT COUNT(*) n FROM evaluations"),
        "automated": _count("SELECT COUNT(*) n FROM automated_evaluations"),
        "automated_completion": _grouped("""SELECT status,COUNT(*) AS records FROM automated_evaluations
            GROUP BY status ORDER BY status"""),
        "categories": benchmarking["categories"],
        "recent": _grouped("""SELECT created_at AS timestamp,'Human evaluation' AS module,'Saved' AS status
            FROM evaluations UNION ALL
            SELECT COALESCE(completed_at,created_at),'Automated evaluation',status FROM automated_evaluations
            UNION ALL SELECT created_at,'Benchmark run',status FROM benchmark_runs
            UNION ALL SELECT created_at,'RAG evaluation','Reviewed' FROM rag_reviews
            ORDER BY timestamp DESC LIMIT 12"""),
    }

    daily_activity = _grouped("""SELECT day,module,SUM(records) AS records FROM (
        SELECT date(created_at) AS day,'Human evaluations' AS module,COUNT(*) AS records
            FROM evaluations WHERE date(created_at)>=date('now','-90 day') GROUP BY date(created_at)
        UNION ALL SELECT date(created_at),'Automated evaluations',COUNT(*)
            FROM automated_evaluations WHERE date(created_at)>=date('now','-90 day') GROUP BY date(created_at)
        UNION ALL SELECT date(a.created_at),'Real annotations',COUNT(*) FROM quality_annotations a
            JOIN quality_examples x ON x.id=a.example_id
            WHERE x.is_demo=0 AND a.status='complete' AND a.source_origin='human'
            AND date(a.created_at)>=date('now','-90 day') GROUP BY date(a.created_at)
        UNION ALL SELECT date(l.created_at),'Language reviews',COUNT(*) FROM language_reviews l
            LEFT JOIN annotation_datasets d ON d.id=l.dataset_id
            LEFT JOIN quality_examples x ON x.id=l.example_id
            WHERE l.status='complete' AND l.source_origin='human'
              AND COALESCE(d.is_demo,0)=0 AND COALESCE(x.is_demo,0)=0
              AND date(l.created_at)>=date('now','-90 day') GROUP BY date(l.created_at)
        UNION ALL SELECT date(created_at),'Benchmark runs',COUNT(*) FROM benchmark_runs
            WHERE date(created_at)>=date('now','-90 day') GROUP BY date(created_at)
    ) GROUP BY day,module ORDER BY day""")

    recent_activity = _grouped("""SELECT action,entity AS module,created_at AS timestamp
        FROM audit_log ORDER BY id DESC LIMIT 15""")
    return {
        "top_metrics": top_metrics,
        "evaluations": evaluations,
        "annotation_quality": real_annotation,
        "language": language_data,
        "training": training,
        "benchmarking": benchmarking,
        "rag": rag,
        "daily_activity": daily_activity,
        "recent_activity": recent_activity,
    }
