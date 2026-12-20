from __future__ import annotations
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(os.environ.get("AITEL_DATABASE_PATH", Path(__file__).resolve().parent.parent / "aitel.db"))

@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    """Open one SQLite connection and always close it after use."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c=sqlite3.connect(DB_PATH, timeout=15)
    try:
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=15000")
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def _backup_before_schema_upgrade() -> None:
    """Create and verify a non-overwriting SQLite backup before upgrading a file database."""
    if str(DB_PATH) == ":memory:" or not DB_PATH.is_file():
        return
    source_uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source_uri, uri=True, timeout=15)) as source:
        version = int(source.execute("PRAGMA user_version").fetchone()[0])
        if version > 16:
            raise RuntimeError(f"Database schema version {version} is newer than this application supports (16).")
        if version >= 16:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = DB_PATH.with_name(f"{DB_PATH.stem}.pre-v12-v16-{stamp}.db")
        suffix = 1
        while True:
            candidate = backup_path if suffix == 1 else backup_path.with_name(
                f"{backup_path.stem}.{suffix}{backup_path.suffix}"
            )
            try:
                descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                suffix += 1
                continue
            os.close(descriptor)
            backup_path = candidate
            break
        try:
            with closing(sqlite3.connect(backup_path, timeout=15)) as backup:
                source.backup(backup)
            with closing(sqlite3.connect(backup_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as verified:
                integrity = verified.execute("PRAGMA integrity_check").fetchone()
                foreign_key_issues = verified.execute("PRAGMA foreign_key_check").fetchall()
                if not integrity or integrity[0] != "ok" or foreign_key_issues:
                    raise RuntimeError(
                        f"Database backup verification failed at {backup_path}; the original database was not migrated."
                    )
        except Exception as exc:
            raise RuntimeError(
                f"Could not create and verify the pre-migration backup at {backup_path}; the original database was not migrated."
            ) from exc


def init_db() -> None:
    _backup_before_schema_upgrade()
    with connection() as c:
        if str(DB_PATH) != ":memory:":
            # Enable WAL mode for concurrent Streamlit reads/writes without altering table schemas.
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,task_type TEXT NOT NULL,language TEXT NOT NULL DEFAULT 'English',status TEXT NOT NULL DEFAULT 'Open',annotator TEXT NOT NULL DEFAULT 'demo',label TEXT,notes TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS evaluations(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response TEXT NOT NULL,accuracy INTEGER NOT NULL,relevance INTEGER NOT NULL,completeness INTEGER NOT NULL,instruction_following INTEGER NOT NULL,reasoning_quality INTEGER NOT NULL DEFAULT 3 CHECK(reasoning_quality BETWEEN 1 AND 5),language_quality INTEGER NOT NULL DEFAULT 3 CHECK(language_quality BETWEEN 1 AND 5),safety INTEGER NOT NULL,justification TEXT NOT NULL,evaluator TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS preferences(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response_a TEXT NOT NULL,response_b TEXT NOT NULL,winner TEXT NOT NULL CHECK(winner IN ('A','B','Tie')),rationale TEXT NOT NULL,reviewer TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY,name TEXT NOT NULL,dataset TEXT NOT NULL,config_json TEXT NOT NULL,metrics_json TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY,actor TEXT NOT NULL,action TEXT NOT NULL,entity TEXT NOT NULL,entity_id INTEGER,details TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS prompt_versions(id INTEGER PRIMARY KEY,prompt_name TEXT NOT NULL,version INTEGER NOT NULL,system_instruction TEXT NOT NULL,test_input TEXT NOT NULL,expected_behavior TEXT NOT NULL,actual_output TEXT NOT NULL DEFAULT '',evaluation_notes TEXT NOT NULL DEFAULT '',created_by TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(prompt_name,version));
        CREATE TABLE IF NOT EXISTS parallel_responses(id INTEGER PRIMARY KEY,request_id TEXT NOT NULL UNIQUE,prompt TEXT NOT NULL,provider TEXT NOT NULL DEFAULT 'parallel.ai',model TEXT NOT NULL DEFAULT 'parallel',reasoning_effort TEXT NOT NULL,response_text TEXT NOT NULL DEFAULT '',citations_json TEXT NOT NULL DEFAULT '[]',response_metadata_json TEXT NOT NULL DEFAULT '{}',status TEXT NOT NULL CHECK(status IN ('completed','failed')),error_type TEXT,error_message TEXT,usage_json TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE INDEX IF NOT EXISTS idx_parallel_responses_created ON parallel_responses(created_at);
        CREATE TABLE IF NOT EXISTS automated_evaluations(
            id INTEGER PRIMARY KEY,
            response_id INTEGER NOT NULL REFERENCES parallel_responses(id) ON DELETE CASCADE,
            evaluator_type TEXT NOT NULL DEFAULT 'parallel_provider_assisted',
            method_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('awaiting_review','completed','partially_completed','insufficient_evidence','failed')),
            max_claims INTEGER NOT NULL CHECK(max_claims BETWEEN 1 AND 10),
            criteria_json TEXT NOT NULL DEFAULT '{}', metrics_json TEXT NOT NULL DEFAULT '{}',
            usage_json TEXT NOT NULL DEFAULT '{}', request_count INTEGER NOT NULL DEFAULT 0 CHECK(request_count>=0),
            error_message TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            completed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS automated_claims(
            id INTEGER PRIMARY KEY,
            evaluation_id INTEGER NOT NULL REFERENCES automated_evaluations(id) ON DELETE CASCADE,
            response_id INTEGER NOT NULL REFERENCES parallel_responses(id) ON DELETE CASCADE,
            claim_text TEXT NOT NULL, category TEXT NOT NULL, section TEXT NOT NULL DEFAULT '',
            objectively_verifiable INTEGER NOT NULL CHECK(objectively_verifiable IN (0,1)),
            verdict TEXT CHECK(verdict IS NULL OR verdict IN ('Supported','Contradicted','Partially Supported','Insufficient Evidence','Not Verifiable','Not Applicable')),
            verification_status TEXT NOT NULL DEFAULT 'pending' CHECK(verification_status IN ('pending','assessed','failed','not_needed')),
            explanation TEXT NOT NULL DEFAULT '', confidence REAL CHECK(confidence IS NULL OR confidence BETWEEN 0 AND 1),
            supporting_evidence_json TEXT NOT NULL DEFAULT '[]', contradicting_evidence_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS automated_citation_assessments(
            id INTEGER PRIMARY KEY,
            evaluation_id INTEGER NOT NULL REFERENCES automated_evaluations(id) ON DELETE CASCADE,
            claim_id INTEGER REFERENCES automated_claims(id) ON DELETE SET NULL,
            url TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', relevance TEXT NOT NULL DEFAULT 'not_assessed',
            authority TEXT NOT NULL DEFAULT 'not_assessed', source_type TEXT NOT NULL DEFAULT 'unknown',
            claim_support TEXT NOT NULL DEFAULT 'not_assessed', accessibility TEXT NOT NULL DEFAULT 'not_independently_checked',
            explanation TEXT NOT NULL DEFAULT '', retrieved_at TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(evaluation_id,claim_id,url)
        );
        CREATE TABLE IF NOT EXISTS automated_verification_cache(
            cache_key TEXT PRIMARY KEY, result_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS annotation_guidelines(
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
            task_type TEXT NOT NULL, language TEXT NOT NULL, instructions TEXT NOT NULL,
            label_definitions_json TEXT NOT NULL DEFAULT '{}', examples_json TEXT NOT NULL DEFAULT '[]',
            label_schema_json TEXT NOT NULL DEFAULT '{}',
            validation_mode TEXT NOT NULL DEFAULT 'advisory' CHECK(validation_mode IN ('advisory','strict')),
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(name,version)
        );
        CREATE TABLE IF NOT EXISTS annotation_datasets(
            id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, task_type TEXT NOT NULL,
            language_scope TEXT NOT NULL DEFAULT 'Hindi-English', description TEXT NOT NULL DEFAULT '',
            provenance_type TEXT NOT NULL DEFAULT 'human_curated' CHECK(provenance_type IN ('human_curated','imported_external','synthetic_demo','adjudicated_reference')),
            is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1)),
            guideline_id INTEGER REFERENCES annotation_guidelines(id),
            source_name TEXT NOT NULL DEFAULT '',
            import_status TEXT NOT NULL DEFAULT 'manual' CHECK(import_status IN ('manual','imported','partial','failed')),
            validation_status TEXT NOT NULL DEFAULT 'not_run' CHECK(validation_status IN ('not_run','valid','warnings','failed')),
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS dataset_imports(
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER NOT NULL REFERENCES annotation_datasets(id) ON DELETE CASCADE,
            source_filename TEXT NOT NULL,
            file_format TEXT NOT NULL CHECK(file_format IN ('csv','jsonl')),
            file_sha256 TEXT NOT NULL,
            encoding_detected TEXT NOT NULL DEFAULT 'utf-8',
            total_rows INTEGER NOT NULL DEFAULT 0 CHECK(total_rows>=0),
            valid_rows INTEGER NOT NULL DEFAULT 0 CHECK(valid_rows>=0),
            invalid_rows INTEGER NOT NULL DEFAULT 0 CHECK(invalid_rows>=0),
            duplicate_rows INTEGER NOT NULL DEFAULT 0 CHECK(duplicate_rows>=0),
            imported_rows INTEGER NOT NULL DEFAULT 0 CHECK(imported_rows>=0),
            import_status TEXT NOT NULL CHECK(import_status IN ('imported','partial','failed')),
            validation_status TEXT NOT NULL CHECK(validation_status IN ('valid','warnings','failed')),
            column_mapping_json TEXT NOT NULL DEFAULT '{}',
            validation_summary_json TEXT NOT NULL DEFAULT '{}',
            imported_by TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS dataset_qa_findings(
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER REFERENCES annotation_datasets(id) ON DELETE CASCADE,
            target_type TEXT NOT NULL CHECK(target_type IN ('quality_example','quality_annotation','language_review')),
            target_id INTEGER NOT NULL,
            example_id INTEGER REFERENCES quality_examples(id) ON DELETE CASCADE,
            rule_code TEXT NOT NULL,
            error_category TEXT NOT NULL,
            severity TEXT NOT NULL CHECK(severity IN ('minor','major','critical')),
            description TEXT NOT NULL,
            suggested_correction TEXT NOT NULL DEFAULT '',
            review_status TEXT NOT NULL DEFAULT 'open' CHECK(review_status IN ('open','acknowledged','resolved','dismissed')),
            is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1)),
            reviewed_by TEXT,
            reviewed_at TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(target_type,target_id,rule_code)
        );
        CREATE TABLE IF NOT EXISTS quality_examples(
            id INTEGER PRIMARY KEY, example_key TEXT NOT NULL UNIQUE, input_text TEXT NOT NULL,
            task_type TEXT NOT NULL, language TEXT NOT NULL, is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1)),
            expected_annotators INTEGER NOT NULL DEFAULT 2 CHECK(expected_annotators BETWEEN 1 AND 10),
            reference_labels_json TEXT NOT NULL DEFAULT '{}', demo_decisions_json TEXT NOT NULL DEFAULT '[]',
            adjudicated_label TEXT, disagreement_example INTEGER NOT NULL DEFAULT 0 CHECK(disagreement_example IN (0,1)),
            dataset_id INTEGER REFERENCES annotation_datasets(id),
            item_metadata_json TEXT NOT NULL DEFAULT '{}',
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS quality_annotations(
            id INTEGER PRIMARY KEY, example_id INTEGER NOT NULL REFERENCES quality_examples(id) ON DELETE CASCADE,
            annotator TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0), primary_label TEXT NOT NULL,
            labels_json TEXT NOT NULL DEFAULT '{}', notes TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '',
            is_ambiguous INTEGER NOT NULL DEFAULT 0 CHECK(is_ambiguous IN (0,1)),
            error_categories_json TEXT NOT NULL DEFAULT '[]', guideline_id INTEGER REFERENCES annotation_guidelines(id),
            status TEXT NOT NULL CHECK(status IN ('draft','complete')), correction_of INTEGER REFERENCES quality_annotations(id),
            qa_status TEXT NOT NULL DEFAULT 'pending_review' CHECK(qa_status IN ('pending_review','approved','rejected','correction_required','resubmitted')),
            qa_reviewed_by TEXT, qa_reviewed_at TEXT, qa_comment TEXT NOT NULL DEFAULT '',
            review_workflow_status TEXT NOT NULL DEFAULT 'Pending' CHECK(review_workflow_status IN ('Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required')),
            review_role TEXT NOT NULL DEFAULT 'primary_annotator' CHECK(review_role IN ('primary_annotator','independent_reviewer')),
            source_origin TEXT NOT NULL DEFAULT 'human' CHECK(source_origin IN ('human','ai_suggestion')),
            correction_reason TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(example_id,annotator,version)
        );
        CREATE TABLE IF NOT EXISTS quality_adjudications(
            id INTEGER PRIMARY KEY, example_id INTEGER NOT NULL REFERENCES quality_examples(id) ON DELETE CASCADE,
            annotation_a_id INTEGER NOT NULL REFERENCES quality_annotations(id), annotation_b_id INTEGER NOT NULL REFERENCES quality_annotations(id),
            adjudicator TEXT NOT NULL, final_label TEXT NOT NULL, final_labels_json TEXT NOT NULL DEFAULT '{}',
            rationale TEXT NOT NULL,
            error_attribution_json TEXT NOT NULL DEFAULT '{}',
            adjudication_status TEXT NOT NULL DEFAULT 'final' CHECK(adjudication_status IN ('final','escalated')),
            outcome TEXT NOT NULL DEFAULT 'new_adjudicated_annotation' CHECK(outcome IN ('accepted_a','accepted_b','both_rejected','new_adjudicated_annotation','escalated')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS language_reviews(
            id INTEGER PRIMARY KEY, direction TEXT NOT NULL, style TEXT NOT NULL, source_text TEXT NOT NULL,
            candidate_text TEXT NOT NULL, corrected_text TEXT NOT NULL DEFAULT '', scores_json TEXT NOT NULL,
            issue_categories_json TEXT NOT NULL DEFAULT '[]', evidence_json TEXT NOT NULL DEFAULT '{}',
            rationale TEXT NOT NULL, evaluator TEXT NOT NULL,
            dataset_id INTEGER REFERENCES annotation_datasets(id),
            example_id INTEGER REFERENCES quality_examples(id),
            guideline_id INTEGER REFERENCES annotation_guidelines(id),
            version INTEGER NOT NULL DEFAULT 1 CHECK(version>0),
            correction_of INTEGER REFERENCES language_reviews(id),
            status TEXT NOT NULL DEFAULT 'complete' CHECK(status IN ('draft','complete')),
            qa_status TEXT NOT NULL DEFAULT 'pending_review' CHECK(qa_status IN ('pending_review','approved','rejected','correction_required','resubmitted')),
            qa_reviewed_by TEXT, qa_reviewed_at TEXT, qa_comment TEXT NOT NULL DEFAULT '',
            review_workflow_status TEXT NOT NULL DEFAULT 'Pending' CHECK(review_workflow_status IN ('Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required')),
            review_role TEXT NOT NULL DEFAULT 'primary_annotator' CHECK(review_role IN ('primary_annotator','independent_reviewer')),
            source_origin TEXT NOT NULL DEFAULT 'human' CHECK(source_origin IN ('human','ai_suggestion')),
            correction_reason TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS annotation_review_assignments(
            id INTEGER PRIMARY KEY,
            target_type TEXT NOT NULL CHECK(target_type IN ('quality_example','quality_annotation','language_review')),
            target_id INTEGER NOT NULL,
            assignment_role TEXT NOT NULL CHECK(assignment_role IN ('independent_annotation','qa_review','adjudication')),
            original_annotator TEXT NOT NULL DEFAULT '',
            assigned_reviewer TEXT NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'Pending' CHECK(review_status IN ('Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required')),
            reviewer_comments TEXT NOT NULL DEFAULT '',
            decision_reason TEXT NOT NULL DEFAULT '',
            assigned_by TEXT NOT NULL,
            assigned_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            submitted_at TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS annotation_qa_reviews(
            id INTEGER PRIMARY KEY,
            target_type TEXT NOT NULL CHECK(target_type IN ('quality_annotation','language_review')),
            target_id INTEGER NOT NULL,
            qa_reviewer TEXT NOT NULL,
            decision TEXT NOT NULL CHECK(decision IN ('approved','rejected','correction_required')),
            error_categories_json TEXT NOT NULL DEFAULT '[]',
            severity TEXT CHECK(severity IS NULL OR severity IN ('minor','major','critical')),
            reviewer_comments TEXT NOT NULL DEFAULT '',
            proposed_correction_json TEXT NOT NULL DEFAULT '{}',
            assignment_id INTEGER REFERENCES annotation_review_assignments(id),
            workflow_decision TEXT NOT NULL DEFAULT '' CHECK(workflow_decision IN ('','Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required')),
            decision_reason TEXT NOT NULL DEFAULT '',
            escalate_adjudication INTEGER NOT NULL DEFAULT 0 CHECK(escalate_adjudication IN (0,1)),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS ai_assistant_suggestions(
            id INTEGER PRIMARY KEY,
            target_type TEXT NOT NULL CHECK(target_type IN ('quality_example','language_review_draft','dataset_qa_finding','calibration_attempt','iaa_report','training_operations','evaluation_report')),
            target_id INTEGER,
            task_type TEXT NOT NULL,
            provider_id TEXT NOT NULL CHECK(provider_id IN ('ollama','parallel','openai')),
            deployment_scope TEXT NOT NULL CHECK(deployment_scope IN ('local','cloud')),
            model_name TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            model_params_json TEXT NOT NULL DEFAULT '{}',
            suggestion_json TEXT NOT NULL DEFAULT '{}',
            rationale_text TEXT NOT NULL DEFAULT '',
            usage_json TEXT NOT NULL DEFAULT '{}',
            latency_ms INTEGER CHECK(latency_ms IS NULL OR latency_ms>=0),
            status TEXT NOT NULL DEFAULT 'generated' CHECK(status IN ('generated','accepted','used_as_draft','dismissed','failed')),
            error_type TEXT,
            error_message TEXT,
            reviewed_by TEXT,
            reviewed_at TEXT,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS support_evaluations(
            id INTEGER PRIMARY KEY, example_id INTEGER NOT NULL REFERENCES quality_examples(id) ON DELETE CASCADE,
            scores_json TEXT NOT NULL, evidence_json TEXT NOT NULL, rationale TEXT NOT NULL,
            evaluator TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS evaluator_profiles(
            id INTEGER PRIMARY KEY, evaluator_key TEXT NOT NULL UNIQUE, display_name TEXT NOT NULL,
            identity_type TEXT NOT NULL CHECK(identity_type IN ('named_label','demo_label')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS evaluator_assignments(
            id INTEGER PRIMARY KEY, evaluator_id INTEGER NOT NULL REFERENCES evaluator_profiles(id),
            target_type TEXT NOT NULL CHECK(target_type IN ('quality_example','legacy_task','human_evaluation','parallel_response','language_review','support_case','support_evaluation','video_task','preference')),
            target_id INTEGER NOT NULL, task_category TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','in_progress','completed','cancelled')),
            assigned_by TEXT NOT NULL, assigned_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, completed_at TEXT,
            UNIQUE(evaluator_id,target_type,target_id)
        );
        CREATE TABLE IF NOT EXISTS evaluator_feedback(
            id INTEGER PRIMARY KEY, evaluator_id INTEGER NOT NULL REFERENCES evaluator_profiles(id),
            assignment_id INTEGER REFERENCES evaluator_assignments(id), feedback_type TEXT NOT NULL CHECK(feedback_type IN ('strength','coaching','correction_request','general')),
            message TEXT NOT NULL, author TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS golden_datasets(
            id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, category TEXT NOT NULL CHECK(category IN ('General LLM response evaluation','Hindi-English language quality','Sentiment and intent annotation','Safety classification','Customer support evaluation','Video annotation','Preference evaluation')),
            description TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','approved','approved_demo','archived')),
            current_version INTEGER NOT NULL DEFAULT 1, created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS golden_dataset_versions(
            id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES golden_datasets(id) ON DELETE CASCADE,
            version_number INTEGER NOT NULL CHECK(version_number>0), description TEXT NOT NULL, change_summary TEXT NOT NULL DEFAULT '',
            guideline_text TEXT NOT NULL DEFAULT '', label_schema_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','approved','approved_demo','archived')),
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, approved_by TEXT, approved_at TEXT,
            UNIQUE(dataset_id,version_number)
        );
        CREATE TABLE IF NOT EXISTS golden_examples(
            id INTEGER PRIMARY KEY, created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS golden_version_examples(
            id INTEGER PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES golden_dataset_versions(id) ON DELETE CASCADE,
            golden_example_id INTEGER NOT NULL REFERENCES golden_examples(id), example_key TEXT NOT NULL,
            input_text TEXT NOT NULL, reference_label_json TEXT NOT NULL, evidence TEXT NOT NULL, explanation TEXT NOT NULL,
            provenance_type TEXT NOT NULL CHECK(provenance_type IN ('synthetic_demo','human_reviewed','adjudicated_reference','imported_external')),
            provenance_details TEXT NOT NULL, reviewer_approved_by TEXT, benchmark_metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(version_id,example_key)
        );
        CREATE TABLE IF NOT EXISTS benchmark_profiles(
            id INTEGER PRIMARY KEY, version_id INTEGER NOT NULL UNIQUE REFERENCES golden_dataset_versions(id),
            category TEXT NOT NULL, tags_json TEXT NOT NULL DEFAULT '[]', provenance_type TEXT NOT NULL DEFAULT 'synthetic_demo', created_by TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS benchmark_prompts(
            id INTEGER PRIMARY KEY, prompt_name TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
            description TEXT NOT NULL, instructions TEXT NOT NULL, dataset_version_id INTEGER REFERENCES golden_dataset_versions(id),
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(prompt_name,version)
        );
        CREATE TABLE IF NOT EXISTS benchmark_runs(
            id INTEGER PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES golden_dataset_versions(id),
            profile_id INTEGER REFERENCES benchmark_profiles(id), prompt_version_id INTEGER REFERENCES benchmark_prompts(id),
            prompt_snapshot TEXT NOT NULL DEFAULT '', provider_id TEXT NOT NULL, requested_model TEXT NOT NULL,
            model_version TEXT, configuration_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN ('queued','running','completed','partial','failed')),
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT
        );
        CREATE TABLE IF NOT EXISTS benchmark_run_cases(
            id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
            version_example_id INTEGER NOT NULL REFERENCES golden_version_examples(id), example_key TEXT NOT NULL,
            input_text TEXT NOT NULL, reference_label_json TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}',
            UNIQUE(run_id,example_key)
        );
        CREATE TABLE IF NOT EXISTS benchmark_responses(
            id INTEGER PRIMARY KEY, run_case_id INTEGER NOT NULL REFERENCES benchmark_run_cases(id) ON DELETE CASCADE,
            attempt_number INTEGER NOT NULL CHECK(attempt_number>0), provider_id TEXT NOT NULL, provider_name TEXT NOT NULL,
            model_name TEXT NOT NULL, model_version TEXT, request_id TEXT, prompt_text TEXT NOT NULL,
            response_text TEXT NOT NULL DEFAULT '', status TEXT NOT NULL CHECK(status IN ('completed','failed')),
            error_type TEXT, error_message TEXT, usage_json TEXT NOT NULL DEFAULT '{}', citations_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}', imported INTEGER NOT NULL DEFAULT 0 CHECK(imported IN (0,1)),
            parallel_response_id INTEGER REFERENCES parallel_responses(id), response_timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(run_case_id,attempt_number)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS uq_benchmark_provider_request ON benchmark_responses(provider_id,request_id) WHERE request_id IS NOT NULL;
        CREATE TABLE IF NOT EXISTS benchmark_rule_evaluations(
            id INTEGER PRIMARY KEY, run_case_id INTEGER NOT NULL REFERENCES benchmark_run_cases(id),
            response_id INTEGER NOT NULL REFERENCES benchmark_responses(id), configuration_json TEXT NOT NULL,
            results_json TEXT NOT NULL, summary_json TEXT NOT NULL, created_by TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS rag_reviews(
            id INTEGER PRIMARY KEY, run_case_id INTEGER REFERENCES benchmark_run_cases(id),
            dataset_version_id INTEGER REFERENCES golden_dataset_versions(id), query TEXT NOT NULL,
            retrieved_documents_json TEXT NOT NULL DEFAULT '[]', retrieved_context TEXT NOT NULL,
            generated_answer TEXT NOT NULL, reference_answer TEXT, expected_evidence TEXT NOT NULL DEFAULT '',
            retrieval_scores_json TEXT NOT NULL DEFAULT '{}', generation_scores_json TEXT NOT NULL DEFAULT '{}',
            unsupported_claims_json TEXT NOT NULL DEFAULT '[]', justification TEXT NOT NULL, method TEXT NOT NULL,
            reviewer TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS calibration_attempts(
            id INTEGER PRIMARY KEY, evaluator_id INTEGER NOT NULL REFERENCES evaluator_profiles(id),
            version_id INTEGER NOT NULL REFERENCES golden_dataset_versions(id), attempt_number INTEGER NOT NULL CHECK(attempt_number>0),
            status TEXT NOT NULL DEFAULT 'in_progress' CHECK(status IN ('in_progress','submitted','reviewed')),
            score_json TEXT NOT NULL DEFAULT '{}', started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, submitted_at TEXT,
            UNIQUE(evaluator_id,version_id,attempt_number)
        );
        CREATE TABLE IF NOT EXISTS calibration_responses(
            id INTEGER PRIMARY KEY, attempt_id INTEGER NOT NULL REFERENCES calibration_attempts(id) ON DELETE CASCADE,
            version_example_id INTEGER NOT NULL REFERENCES golden_version_examples(id), answer_json TEXT,
            notes TEXT NOT NULL DEFAULT '', submitted_at TEXT, UNIQUE(attempt_id,version_example_id)
        );
        CREATE TABLE IF NOT EXISTS quality_flags(
            id INTEGER PRIMARY KEY, source_module TEXT NOT NULL, source_record_id INTEGER NOT NULL,
            code TEXT NOT NULL, description TEXT NOT NULL, severity TEXT NOT NULL CHECK(severity IN ('low','medium','high')),
            status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','correction_requested','resolved','escalated')),
            flagged_by TEXT NOT NULL, assigned_to INTEGER REFERENCES evaluator_profiles(id), created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(source_module,source_record_id,code)
        );
        CREATE TABLE IF NOT EXISTS quality_control_actions(
            id INTEGER PRIMARY KEY, flag_id INTEGER NOT NULL REFERENCES quality_flags(id) ON DELETE CASCADE,
            actor TEXT NOT NULL, action TEXT NOT NULL CHECK(action IN ('comment','request_correction','approve_correction','resolve','escalate')),
            comment TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_auto_eval_response ON automated_evaluations(response_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_auto_claim_eval ON automated_claims(evaluation_id);
        CREATE INDEX IF NOT EXISTS idx_auto_citation_eval ON automated_citation_assessments(evaluation_id);
        CREATE INDEX IF NOT EXISTS idx_quality_examples_type ON quality_examples(task_type,is_demo);
        CREATE INDEX IF NOT EXISTS idx_quality_annotations_example ON quality_annotations(example_id,annotator,version);
        CREATE INDEX IF NOT EXISTS idx_quality_adjudication_example ON quality_adjudications(example_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_language_reviews_created ON language_reviews(created_at);
        CREATE INDEX IF NOT EXISTS idx_support_evaluations_example ON support_evaluations(example_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_ops_assignments_evaluator ON evaluator_assignments(evaluator_id,status);
        CREATE INDEX IF NOT EXISTS idx_golden_versions_dataset ON golden_dataset_versions(dataset_id,version_number);
        CREATE INDEX IF NOT EXISTS idx_golden_version_examples ON golden_version_examples(version_id);
        CREATE INDEX IF NOT EXISTS idx_benchmark_runs_version ON benchmark_runs(version_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_benchmark_cases_run ON benchmark_run_cases(run_id);
        CREATE INDEX IF NOT EXISTS idx_benchmark_responses_case ON benchmark_responses(run_case_id,attempt_number);
        CREATE INDEX IF NOT EXISTS idx_benchmark_rule_case ON benchmark_rule_evaluations(run_case_id,response_id);
        CREATE INDEX IF NOT EXISTS idx_rag_reviews_version ON rag_reviews(dataset_version_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_calibration_evaluator ON calibration_attempts(evaluator_id,started_at);
        CREATE INDEX IF NOT EXISTS idx_quality_flags_status ON quality_flags(status,severity,created_at);
        CREATE INDEX IF NOT EXISTS idx_quality_control_actions_flag ON quality_control_actions(flag_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status,created_at);
        CREATE INDEX IF NOT EXISTS idx_evaluations_created ON evaluations(created_at);
        CREATE INDEX IF NOT EXISTS idx_preferences_created ON preferences(created_at);
        CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log(entity,entity_id);
        """)
        c.execute("BEGIN IMMEDIATE")
        existing_columns = {row["name"] for row in c.execute("PRAGMA table_info(evaluations)")}
        for column in ("reasoning_quality", "language_quality"):
            if column not in existing_columns:
                c.execute(f"ALTER TABLE evaluations ADD COLUMN {column} INTEGER NOT NULL DEFAULT 3 CHECK({column} BETWEEN 1 AND 5)")
        if "parallel_response_id" not in existing_columns:
            c.execute("ALTER TABLE evaluations ADD COLUMN parallel_response_id INTEGER REFERENCES parallel_responses(id)")
        if "evaluation_evidence_json" not in existing_columns:
            c.execute("ALTER TABLE evaluations ADD COLUMN evaluation_evidence_json TEXT NOT NULL DEFAULT '{}'")
        if "benchmark_run_case_id" not in existing_columns:
            c.execute("ALTER TABLE evaluations ADD COLUMN benchmark_run_case_id INTEGER")
        if "failure_categories_json" not in existing_columns:
            c.execute("ALTER TABLE evaluations ADD COLUMN failure_categories_json TEXT NOT NULL DEFAULT '[]'")
        example_columns = {row["name"] for row in c.execute("PRAGMA table_info(golden_version_examples)")}
        if "benchmark_metadata_json" not in example_columns:
            c.execute("ALTER TABLE golden_version_examples ADD COLUMN benchmark_metadata_json TEXT NOT NULL DEFAULT '{}'")
        profile_columns = {row["name"] for row in c.execute("PRAGMA table_info(benchmark_profiles)")}
        if "provenance_type" not in profile_columns:
            c.execute("ALTER TABLE benchmark_profiles ADD COLUMN provenance_type TEXT NOT NULL DEFAULT 'synthetic_demo'")
        response_columns = {row["name"] for row in c.execute("PRAGMA table_info(benchmark_responses)")}
        if "response_timestamp" not in response_columns:
            c.execute("ALTER TABLE benchmark_responses ADD COLUMN response_timestamp TEXT NOT NULL DEFAULT ''")
            c.execute("UPDATE benchmark_responses SET response_timestamp=created_at WHERE response_timestamp=''")
        # Phase 1 additive v7 migrations for existing databases.
        guideline_columns = {row["name"] for row in c.execute("PRAGMA table_info(annotation_guidelines)")}
        if "label_schema_json" not in guideline_columns:
            c.execute("ALTER TABLE annotation_guidelines ADD COLUMN label_schema_json TEXT NOT NULL DEFAULT '{}'")
        if "validation_mode" not in guideline_columns:
            c.execute("ALTER TABLE annotation_guidelines ADD COLUMN validation_mode TEXT NOT NULL DEFAULT 'advisory' CHECK(validation_mode IN ('advisory','strict'))")
        qexample_columns = {row["name"] for row in c.execute("PRAGMA table_info(quality_examples)")}
        if "dataset_id" not in qexample_columns:
            c.execute("ALTER TABLE quality_examples ADD COLUMN dataset_id INTEGER REFERENCES annotation_datasets(id)")
        if "item_metadata_json" not in qexample_columns:
            c.execute("ALTER TABLE quality_examples ADD COLUMN item_metadata_json TEXT NOT NULL DEFAULT '{}'")
        qann_columns = {row["name"] for row in c.execute("PRAGMA table_info(quality_annotations)")}
        if "qa_status" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN qa_status TEXT NOT NULL DEFAULT 'pending_review' CHECK(qa_status IN ('pending_review','approved','rejected','correction_required','resubmitted'))")
        if "qa_reviewed_by" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN qa_reviewed_by TEXT")
        if "qa_reviewed_at" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN qa_reviewed_at TEXT")
        if "qa_comment" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN qa_comment TEXT NOT NULL DEFAULT ''")
        if "review_workflow_status" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN review_workflow_status TEXT NOT NULL DEFAULT 'Pending' CHECK(review_workflow_status IN ('Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required'))")
            c.execute("UPDATE quality_annotations SET review_workflow_status=CASE qa_status WHEN 'approved' THEN 'Approved' WHEN 'rejected' THEN 'Rejected' WHEN 'correction_required' THEN 'Correction Requested' WHEN 'resubmitted' THEN 'Resubmitted' ELSE 'Pending' END")
        if "review_role" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN review_role TEXT NOT NULL DEFAULT 'primary_annotator' CHECK(review_role IN ('primary_annotator','independent_reviewer'))")
        if "source_origin" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN source_origin TEXT NOT NULL DEFAULT 'human' CHECK(source_origin IN ('human','ai_suggestion'))")
        if "correction_reason" not in qann_columns:
            c.execute("ALTER TABLE quality_annotations ADD COLUMN correction_reason TEXT NOT NULL DEFAULT ''")
        lang_columns = {row["name"] for row in c.execute("PRAGMA table_info(language_reviews)")}
        if "dataset_id" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN dataset_id INTEGER REFERENCES annotation_datasets(id)")
        if "example_id" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN example_id INTEGER REFERENCES quality_examples(id)")
        if "guideline_id" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN guideline_id INTEGER REFERENCES annotation_guidelines(id)")
        if "version" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN version INTEGER NOT NULL DEFAULT 1 CHECK(version>0)")
        if "correction_of" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN correction_of INTEGER REFERENCES language_reviews(id)")
        if "status" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN status TEXT NOT NULL DEFAULT 'complete' CHECK(status IN ('draft','complete'))")
        if "qa_status" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN qa_status TEXT NOT NULL DEFAULT 'pending_review' CHECK(qa_status IN ('pending_review','approved','rejected','correction_required','resubmitted'))")
        if "qa_reviewed_by" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN qa_reviewed_by TEXT")
        if "qa_reviewed_at" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN qa_reviewed_at TEXT")
        if "qa_comment" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN qa_comment TEXT NOT NULL DEFAULT ''")
        if "review_workflow_status" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN review_workflow_status TEXT NOT NULL DEFAULT 'Pending' CHECK(review_workflow_status IN ('Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required'))")
            c.execute("UPDATE language_reviews SET review_workflow_status=CASE qa_status WHEN 'approved' THEN 'Approved' WHEN 'rejected' THEN 'Rejected' WHEN 'correction_required' THEN 'Correction Requested' WHEN 'resubmitted' THEN 'Resubmitted' ELSE 'Pending' END")
        if "review_role" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN review_role TEXT NOT NULL DEFAULT 'primary_annotator' CHECK(review_role IN ('primary_annotator','independent_reviewer'))")
        if "source_origin" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN source_origin TEXT NOT NULL DEFAULT 'human' CHECK(source_origin IN ('human','ai_suggestion'))")
        if "correction_reason" not in lang_columns:
            c.execute("ALTER TABLE language_reviews ADD COLUMN correction_reason TEXT NOT NULL DEFAULT ''")
        adj_columns = {row["name"] for row in c.execute("PRAGMA table_info(quality_adjudications)")}
        if "error_attribution_json" not in adj_columns:
            c.execute("ALTER TABLE quality_adjudications ADD COLUMN error_attribution_json TEXT NOT NULL DEFAULT '{}'")
        if "adjudication_status" not in adj_columns:
            c.execute("ALTER TABLE quality_adjudications ADD COLUMN adjudication_status TEXT NOT NULL DEFAULT 'final' CHECK(adjudication_status IN ('final','escalated'))")
        if "outcome" not in adj_columns:
            c.execute("ALTER TABLE quality_adjudications ADD COLUMN outcome TEXT NOT NULL DEFAULT 'new_adjudicated_annotation' CHECK(outcome IN ('accepted_a','accepted_b','both_rejected','new_adjudicated_annotation','escalated'))")
        qa_rev_columns = {row["name"] for row in c.execute("PRAGMA table_info(annotation_qa_reviews)")}
        if "assignment_id" not in qa_rev_columns:
            c.execute("ALTER TABLE annotation_qa_reviews ADD COLUMN assignment_id INTEGER REFERENCES annotation_review_assignments(id)")
        if "workflow_decision" not in qa_rev_columns:
            c.execute("ALTER TABLE annotation_qa_reviews ADD COLUMN workflow_decision TEXT NOT NULL DEFAULT '' CHECK(workflow_decision IN ('','Pending','In Progress','Approved','Rejected','Correction Requested','Resubmitted','Adjudication Required'))")
        if "decision_reason" not in qa_rev_columns:
            c.execute("ALTER TABLE annotation_qa_reviews ADD COLUMN decision_reason TEXT NOT NULL DEFAULT ''")
        if "escalate_adjudication" not in qa_rev_columns:
            c.execute("ALTER TABLE annotation_qa_reviews ADD COLUMN escalate_adjudication INTEGER NOT NULL DEFAULT 0 CHECK(escalate_adjudication IN (0,1))")
        # Phase 2 additive v8 migrations for annotation_datasets metadata & import/QA tracking.
        ads_columns = {row["name"] for row in c.execute("PRAGMA table_info(annotation_datasets)")}
        if "source_name" not in ads_columns:
            c.execute("ALTER TABLE annotation_datasets ADD COLUMN source_name TEXT NOT NULL DEFAULT ''")
        if "import_status" not in ads_columns:
            c.execute("ALTER TABLE annotation_datasets ADD COLUMN import_status TEXT NOT NULL DEFAULT 'manual' CHECK(import_status IN ('manual','imported','partial','failed'))")
        if "validation_status" not in ads_columns:
            c.execute("ALTER TABLE annotation_datasets ADD COLUMN validation_status TEXT NOT NULL DEFAULT 'not_run' CHECK(validation_status IN ('not_run','valid','warnings','failed'))")
        if "metadata_json" not in ads_columns:
            c.execute("ALTER TABLE annotation_datasets ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'")
        if "updated_at" not in ads_columns:
            c.execute("ALTER TABLE annotation_datasets ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")
            c.execute("UPDATE annotation_datasets SET updated_at=created_at WHERE updated_at=''")
        # Phase 4C additive v11 migrations: calibration thresholds + expanded AI suggestion target types.
        gdv_columns = {row["name"] for row in c.execute("PRAGMA table_info(golden_dataset_versions)")}
        if "calibration_pass_threshold" not in gdv_columns:
            c.execute("ALTER TABLE golden_dataset_versions ADD COLUMN calibration_pass_threshold REAL CHECK(calibration_pass_threshold IS NULL OR (calibration_pass_threshold BETWEEN 0 AND 1))")
        if "calibration_kappa_threshold" not in gdv_columns:
            c.execute("ALTER TABLE golden_dataset_versions ADD COLUMN calibration_kappa_threshold REAL CHECK(calibration_kappa_threshold IS NULL OR (calibration_kappa_threshold BETWEEN 0 AND 1))")
        ai_tbl_sql = c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='ai_assistant_suggestions'").fetchone()
        if ai_tbl_sql and "calibration_attempt" not in (ai_tbl_sql["sql"] or ""):
            c.execute("""CREATE TABLE ai_assistant_suggestions_v11(
                id INTEGER PRIMARY KEY,
                target_type TEXT NOT NULL CHECK(target_type IN ('quality_example','language_review_draft','dataset_qa_finding','calibration_attempt','iaa_report','training_operations','evaluation_report')),
                target_id INTEGER,
                task_type TEXT NOT NULL,
                provider_id TEXT NOT NULL CHECK(provider_id IN ('ollama','parallel','openai')),
                deployment_scope TEXT NOT NULL CHECK(deployment_scope IN ('local','cloud')),
                model_name TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                model_params_json TEXT NOT NULL DEFAULT '{}',
                suggestion_json TEXT NOT NULL DEFAULT '{}',
                rationale_text TEXT NOT NULL DEFAULT '',
                usage_json TEXT NOT NULL DEFAULT '{}',
                latency_ms INTEGER CHECK(latency_ms IS NULL OR latency_ms>=0),
                status TEXT NOT NULL DEFAULT 'generated' CHECK(status IN ('generated','accepted','used_as_draft','dismissed','failed')),
                error_type TEXT,
                error_message TEXT,
                reviewed_by TEXT,
                reviewed_at TEXT,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            c.execute("INSERT INTO ai_assistant_suggestions_v11 SELECT * FROM ai_assistant_suggestions")
            c.execute("DROP TABLE ai_assistant_suggestions")
            c.execute("ALTER TABLE ai_assistant_suggestions_v11 RENAME TO ai_assistant_suggestions")
        c.execute("CREATE INDEX IF NOT EXISTS idx_annotation_datasets_demo ON annotation_datasets(is_demo,created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_dataset_imports_dataset ON dataset_imports(dataset_id,created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_dataset_imports_hash ON dataset_imports(dataset_id,file_sha256)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_dataset_qa_findings_dataset ON dataset_qa_findings(dataset_id,review_status,severity)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_dataset_qa_findings_target ON dataset_qa_findings(target_type,target_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_quality_examples_dataset ON quality_examples(dataset_id,is_demo)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_quality_annotations_qa ON quality_annotations(qa_status,created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_annotation_qa_reviews_target ON annotation_qa_reviews(target_type,target_id,created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_ann_review_assign_reviewer ON annotation_review_assignments(lower(trim(assigned_reviewer)),review_status)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_ann_review_assign_target ON annotation_review_assignments(target_type,target_id,assignment_role)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_ai_suggestions_target ON ai_assistant_suggestions(target_type,target_id,created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_ai_suggestions_provider ON ai_assistant_suggestions(provider_id,deployment_scope,created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_language_reviews_dataset ON language_reviews(dataset_id,example_id,qa_status)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_language_reviews_correction ON language_reviews(correction_of)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_evaluations_parallel_response ON evaluations(parallel_response_id)")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_evaluations_parallel_response ON evaluations(parallel_response_id) WHERE parallel_response_id IS NOT NULL")
        # Additive same-parent safeguards. These preserve existing rows and
        # protect relationships that SQLite cannot express with simple FKs.
        triggers=(
            """CREATE TRIGGER IF NOT EXISTS trg_eval_benchmark_case_insert BEFORE INSERT ON evaluations
            WHEN NEW.benchmark_run_case_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM benchmark_run_cases WHERE id=NEW.benchmark_run_case_id)
            BEGIN SELECT RAISE(ABORT,'benchmark evaluation case does not exist'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_eval_benchmark_case_update BEFORE UPDATE OF benchmark_run_case_id ON evaluations
            WHEN NEW.benchmark_run_case_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM benchmark_run_cases WHERE id=NEW.benchmark_run_case_id)
            BEGIN SELECT RAISE(ABORT,'benchmark evaluation case does not exist'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_preserve_benchmark_case_evaluations BEFORE DELETE ON benchmark_run_cases
            WHEN EXISTS(SELECT 1 FROM evaluations WHERE benchmark_run_case_id=OLD.id)
            BEGIN SELECT RAISE(ABORT,'benchmark case has historical evaluations and cannot be deleted'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_benchmark_case_parent_insert BEFORE INSERT ON benchmark_run_cases
            WHEN NOT EXISTS(SELECT 1 FROM benchmark_runs r JOIN golden_version_examples e ON e.id=NEW.version_example_id
                WHERE r.id=NEW.run_id AND e.version_id=r.version_id)
            BEGIN SELECT RAISE(ABORT,'benchmark case example must belong to the run dataset version'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_benchmark_case_parent_update BEFORE UPDATE OF run_id,version_example_id ON benchmark_run_cases
            WHEN NOT EXISTS(SELECT 1 FROM benchmark_runs r JOIN golden_version_examples e ON e.id=NEW.version_example_id
                WHERE r.id=NEW.run_id AND e.version_id=r.version_id)
            BEGIN SELECT RAISE(ABORT,'benchmark case example must belong to the run dataset version'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_benchmark_profile_parent_insert BEFORE INSERT ON benchmark_runs
            WHEN NEW.profile_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM benchmark_profiles p WHERE p.id=NEW.profile_id AND p.version_id=NEW.version_id)
            BEGIN SELECT RAISE(ABORT,'benchmark profile must belong to the run dataset version'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_benchmark_profile_parent_update BEFORE UPDATE OF profile_id,version_id ON benchmark_runs
            WHEN NEW.profile_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM benchmark_profiles p WHERE p.id=NEW.profile_id AND p.version_id=NEW.version_id)
            BEGIN SELECT RAISE(ABORT,'benchmark profile must belong to the run dataset version'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_calibration_response_parent_insert BEFORE INSERT ON calibration_responses
            WHEN NOT EXISTS(SELECT 1 FROM calibration_attempts a JOIN golden_version_examples e ON e.id=NEW.version_example_id
                WHERE a.id=NEW.attempt_id AND e.version_id=a.version_id)
            BEGIN SELECT RAISE(ABORT,'calibration example must belong to the attempt dataset version'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_calibration_response_parent_update BEFORE UPDATE OF attempt_id,version_example_id ON calibration_responses
            WHEN NOT EXISTS(SELECT 1 FROM calibration_attempts a JOIN golden_version_examples e ON e.id=NEW.version_example_id
                WHERE a.id=NEW.attempt_id AND e.version_id=a.version_id)
            BEGIN SELECT RAISE(ABORT,'calibration example must belong to the attempt dataset version'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_calibration_attempt_version_update BEFORE UPDATE OF version_id ON calibration_attempts
            WHEN EXISTS(SELECT 1 FROM calibration_responses r JOIN golden_version_examples e ON e.id=r.version_example_id
                WHERE r.attempt_id=OLD.id AND e.version_id<>NEW.version_id)
            BEGIN SELECT RAISE(ABORT,'calibration version cannot change after responses are assigned'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_rule_evaluation_parent_insert BEFORE INSERT ON benchmark_rule_evaluations
            WHEN NOT EXISTS(SELECT 1 FROM benchmark_responses r WHERE r.id=NEW.response_id AND r.run_case_id=NEW.run_case_id)
            BEGIN SELECT RAISE(ABORT,'rule evaluation response must belong to the selected benchmark case'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_rule_evaluation_parent_update BEFORE UPDATE OF run_case_id,response_id ON benchmark_rule_evaluations
            WHEN NOT EXISTS(SELECT 1 FROM benchmark_responses r WHERE r.id=NEW.response_id AND r.run_case_id=NEW.run_case_id)
            BEGIN SELECT RAISE(ABORT,'rule evaluation response must belong to the selected benchmark case'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_automated_claim_parent_insert BEFORE INSERT ON automated_claims
            WHEN NOT EXISTS(SELECT 1 FROM automated_evaluations e WHERE e.id=NEW.evaluation_id AND e.response_id=NEW.response_id)
            BEGIN SELECT RAISE(ABORT,'claim response must match its automated evaluation'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_automated_claim_parent_update BEFORE UPDATE OF evaluation_id,response_id ON automated_claims
            WHEN NOT EXISTS(SELECT 1 FROM automated_evaluations e WHERE e.id=NEW.evaluation_id AND e.response_id=NEW.response_id)
            BEGIN SELECT RAISE(ABORT,'claim response must match its automated evaluation'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_adjudication_parent_insert BEFORE INSERT ON quality_adjudications
            WHEN NOT EXISTS(SELECT 1 FROM quality_annotations a JOIN quality_annotations b ON b.id=NEW.annotation_b_id
                WHERE a.id=NEW.annotation_a_id AND a.example_id=NEW.example_id AND b.example_id=NEW.example_id)
            BEGIN SELECT RAISE(ABORT,'adjudication annotations must belong to the selected example'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_adjudication_parent_update BEFORE UPDATE OF example_id,annotation_a_id,annotation_b_id ON quality_adjudications
            WHEN NOT EXISTS(SELECT 1 FROM quality_annotations a JOIN quality_annotations b ON b.id=NEW.annotation_b_id
                WHERE a.id=NEW.annotation_a_id AND a.example_id=NEW.example_id AND b.example_id=NEW.example_id)
            BEGIN SELECT RAISE(ABORT,'adjudication annotations must belong to the selected example'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_rag_review_parent_insert BEFORE INSERT ON rag_reviews
            WHEN NEW.run_case_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM benchmark_run_cases c JOIN benchmark_runs r ON r.id=c.run_id
                WHERE c.id=NEW.run_case_id AND (NEW.dataset_version_id IS NULL OR NEW.dataset_version_id=r.version_id))
            BEGIN SELECT RAISE(ABORT,'RAG review case and dataset version must match'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_rag_review_parent_update BEFORE UPDATE OF run_case_id,dataset_version_id ON rag_reviews
            WHEN NEW.run_case_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM benchmark_run_cases c JOIN benchmark_runs r ON r.id=c.run_id
                WHERE c.id=NEW.run_case_id AND (NEW.dataset_version_id IS NULL OR NEW.dataset_version_id=r.version_id))
            BEGIN SELECT RAISE(ABORT,'RAG review case and dataset version must match'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_quality_annotations_norm_identity_insert BEFORE INSERT ON quality_annotations
            WHEN EXISTS(SELECT 1 FROM quality_annotations WHERE id<>COALESCE(NEW.id,-1) AND example_id=NEW.example_id
                AND lower(trim(annotator))=lower(trim(NEW.annotator)) AND version=NEW.version)
            BEGIN SELECT RAISE(ABORT,'normalized annotator version already exists for this example'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_quality_annotations_norm_identity_update BEFORE UPDATE OF example_id,annotator,version ON quality_annotations
            WHEN EXISTS(SELECT 1 FROM quality_annotations WHERE id<>NEW.id AND example_id=NEW.example_id
                AND lower(trim(annotator))=lower(trim(NEW.annotator)) AND version=NEW.version)
            BEGIN SELECT RAISE(ABORT,'normalized annotator version already exists for this example'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_qa_review_target_exists_insert BEFORE INSERT ON annotation_qa_reviews
            WHEN NOT ((NEW.target_type='quality_annotation' AND EXISTS(SELECT 1 FROM quality_annotations WHERE id=NEW.target_id))
                OR (NEW.target_type='language_review' AND EXISTS(SELECT 1 FROM language_reviews WHERE id=NEW.target_id)))
            BEGIN SELECT RAISE(ABORT,'QA review target record does not exist'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_qa_review_target_exists_update BEFORE UPDATE OF target_type,target_id ON annotation_qa_reviews
            WHEN NOT ((NEW.target_type='quality_annotation' AND EXISTS(SELECT 1 FROM quality_annotations WHERE id=NEW.target_id))
                OR (NEW.target_type='language_review' AND EXISTS(SELECT 1 FROM language_reviews WHERE id=NEW.target_id)))
            BEGIN SELECT RAISE(ABORT,'QA review target record does not exist'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_qa_review_no_self_annotation_insert BEFORE INSERT ON annotation_qa_reviews
            WHEN NEW.target_type='quality_annotation' AND EXISTS(SELECT 1 FROM quality_annotations a
                WHERE a.id=NEW.target_id AND lower(trim(a.annotator))=lower(trim(NEW.qa_reviewer)))
            BEGIN SELECT RAISE(ABORT,'annotator cannot QA-review their own annotation'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_qa_review_no_self_annotation_update BEFORE UPDATE OF target_type,target_id,qa_reviewer ON annotation_qa_reviews
            WHEN NEW.target_type='quality_annotation' AND EXISTS(SELECT 1 FROM quality_annotations a
                WHERE a.id=NEW.target_id AND lower(trim(a.annotator))=lower(trim(NEW.qa_reviewer)))
            BEGIN SELECT RAISE(ABORT,'annotator cannot QA-review their own annotation'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_qa_review_no_self_language_insert BEFORE INSERT ON annotation_qa_reviews
            WHEN NEW.target_type='language_review' AND EXISTS(SELECT 1 FROM language_reviews l
                WHERE l.id=NEW.target_id AND lower(trim(l.evaluator))=lower(trim(NEW.qa_reviewer)))
            BEGIN SELECT RAISE(ABORT,'evaluator cannot QA-review their own language review'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_qa_review_no_self_language_update BEFORE UPDATE OF target_type,target_id,qa_reviewer ON annotation_qa_reviews
            WHEN NEW.target_type='language_review' AND EXISTS(SELECT 1 FROM language_reviews l
                WHERE l.id=NEW.target_id AND lower(trim(l.evaluator))=lower(trim(NEW.qa_reviewer)))
            BEGIN SELECT RAISE(ABORT,'evaluator cannot QA-review their own language review'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_adjudication_no_self_insert BEFORE INSERT ON quality_adjudications
            WHEN EXISTS(SELECT 1 FROM quality_annotations a WHERE a.id IN (NEW.annotation_a_id,NEW.annotation_b_id)
                AND lower(trim(a.annotator))=lower(trim(NEW.adjudicator)))
            BEGIN SELECT RAISE(ABORT,'adjudicator cannot adjudicate their own annotation'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_adjudication_no_self_update BEFORE UPDATE OF annotation_a_id,annotation_b_id,adjudicator ON quality_adjudications
            WHEN EXISTS(SELECT 1 FROM quality_annotations a WHERE a.id IN (NEW.annotation_a_id,NEW.annotation_b_id)
                AND lower(trim(a.annotator))=lower(trim(NEW.adjudicator)))
            BEGIN SELECT RAISE(ABORT,'adjudicator cannot adjudicate their own annotation'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_language_review_correction_insert BEFORE INSERT ON language_reviews
            WHEN NEW.correction_of IS NOT NULL AND NOT EXISTS(SELECT 1 FROM language_reviews p
                WHERE p.id=NEW.correction_of AND lower(trim(p.evaluator))=lower(trim(NEW.evaluator)))
            BEGIN SELECT RAISE(ABORT,'language review correction must belong to the same evaluator'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_language_review_correction_update BEFORE UPDATE OF correction_of,evaluator ON language_reviews
            WHEN NEW.correction_of IS NOT NULL AND NOT EXISTS(SELECT 1 FROM language_reviews p
                WHERE p.id=NEW.correction_of AND lower(trim(p.evaluator))=lower(trim(NEW.evaluator)))
            BEGIN SELECT RAISE(ABORT,'language review correction must belong to the same evaluator'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_ann_review_assign_target_exists_insert BEFORE INSERT ON annotation_review_assignments
            WHEN NOT ((NEW.target_type='quality_example' AND EXISTS(SELECT 1 FROM quality_examples WHERE id=NEW.target_id))
                OR (NEW.target_type='quality_annotation' AND EXISTS(SELECT 1 FROM quality_annotations WHERE id=NEW.target_id))
                OR (NEW.target_type='language_review' AND EXISTS(SELECT 1 FROM language_reviews WHERE id=NEW.target_id)))
            BEGIN SELECT RAISE(ABORT,'review assignment target record does not exist'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_ann_review_assign_target_exists_update BEFORE UPDATE OF target_type,target_id ON annotation_review_assignments
            WHEN NOT ((NEW.target_type='quality_example' AND EXISTS(SELECT 1 FROM quality_examples WHERE id=NEW.target_id))
                OR (NEW.target_type='quality_annotation' AND EXISTS(SELECT 1 FROM quality_annotations WHERE id=NEW.target_id))
                OR (NEW.target_type='language_review' AND EXISTS(SELECT 1 FROM language_reviews WHERE id=NEW.target_id)))
            BEGIN SELECT RAISE(ABORT,'review assignment target record does not exist'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_ann_review_assign_no_self_insert BEFORE INSERT ON annotation_review_assignments
            WHEN trim(COALESCE(NEW.original_annotator,''))<>'' AND lower(trim(NEW.assigned_reviewer))=lower(trim(NEW.original_annotator))
            BEGIN SELECT RAISE(ABORT,'assigned reviewer cannot be the same as original annotator'); END""",
            """CREATE TRIGGER IF NOT EXISTS trg_ann_review_assign_no_self_update BEFORE UPDATE OF assigned_reviewer,original_annotator ON annotation_review_assignments
            WHEN trim(COALESCE(NEW.original_annotator,''))<>'' AND lower(trim(NEW.assigned_reviewer))=lower(trim(NEW.original_annotator))
            BEGIN SELECT RAISE(ABORT,'assigned reviewer cannot be the same as original annotator'); END""",
        )
        for trigger in triggers:c.execute(trigger)
        schema_version = int(c.execute("PRAGMA user_version").fetchone()[0])
        if schema_version < 11:
            c.execute("PRAGMA user_version=11")
            schema_version = 11
        if schema_version < 12:
            for statement in (
                """CREATE TABLE IF NOT EXISTS judge_validation_runs(
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, dataset_version_id INTEGER REFERENCES golden_dataset_versions(id),
                    judge_provider TEXT NOT NULL, judge_model TEXT NOT NULL, model_version TEXT NOT NULL DEFAULT '',
                    prompt_version TEXT NOT NULL, evaluation_method TEXT NOT NULL,
                    evaluation_configuration_json TEXT NOT NULL DEFAULT '{}', created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
                """CREATE TABLE IF NOT EXISTS judge_validation_cases(
                    id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES judge_validation_runs(id) ON DELETE CASCADE,
                    case_key TEXT NOT NULL, category TEXT NOT NULL, reference_label_json TEXT NOT NULL,
                    reference_source TEXT NOT NULL CHECK(reference_source='human_adjudicated'),
                    adjudication_basis TEXT NOT NULL, judge_label_json TEXT NOT NULL,
                    judge_run_ref TEXT NOT NULL DEFAULT '', repeat_index INTEGER NOT NULL DEFAULT 1 CHECK(repeat_index>0),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(run_id,case_key,repeat_index))""",
                "CREATE INDEX IF NOT EXISTS idx_judge_validation_cases_run ON judge_validation_cases(run_id,category,case_key)",
                """CREATE TABLE IF NOT EXISTS bias_studies(
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, judge_provider TEXT NOT NULL, judge_model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL, seed INTEGER NOT NULL, configuration_json TEXT NOT NULL DEFAULT '{}',
                    created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
                """CREATE TABLE IF NOT EXISTS bias_trials(
                    id INTEGER PRIMARY KEY, study_id INTEGER NOT NULL REFERENCES bias_studies(id) ON DELETE CASCADE,
                    case_key TEXT NOT NULL, category TEXT NOT NULL, prompt TEXT NOT NULL,
                    response_a TEXT NOT NULL, response_b TEXT NOT NULL, first_position TEXT NOT NULL CHECK(first_position IN ('A','B')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(study_id,case_key))""",
                """CREATE TABLE IF NOT EXISTS bias_evaluations(
                    id INTEGER PRIMARY KEY, trial_id INTEGER NOT NULL REFERENCES bias_trials(id) ON DELETE CASCADE,
                    presentation TEXT NOT NULL CHECK(presentation IN ('original','reversed')),
                    choice_position TEXT NOT NULL CHECK(choice_position IN ('left','right','tie','neither')),
                    score_left REAL CHECK(score_left IS NULL OR score_left BETWEEN 1 AND 5),
                    score_right REAL CHECK(score_right IS NULL OR score_right BETWEEN 1 AND 5),
                    created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(trial_id,presentation))""",
                "CREATE INDEX IF NOT EXISTS idx_bias_trials_study ON bias_trials(study_id,category)",
            ):
                c.execute(statement)
            c.execute("PRAGMA user_version=12")
            schema_version = 12
        if schema_version < 13:
            for statement in (
                """CREATE TABLE IF NOT EXISTS preference_datasets(
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
                """CREATE TABLE IF NOT EXISTS preference_dataset_versions(
                    id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES preference_datasets(id) ON DELETE RESTRICT,
                    version_number INTEGER NOT NULL CHECK(version_number>0),
                    status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','approved')),
                    split_seed INTEGER, split_ratios_json TEXT NOT NULL DEFAULT '{}',
                    created_by TEXT NOT NULL, approved_by TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(dataset_id,version_number))""",
                """CREATE TABLE IF NOT EXISTS preference_records(
                    id INTEGER PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES preference_dataset_versions(id) ON DELETE CASCADE,
                    prompt TEXT NOT NULL, response_a TEXT NOT NULL, response_b TEXT NOT NULL,
                    preferred_response TEXT NOT NULL CHECK(preferred_response IN ('A','B','Tie','Neither')),
                    model_a TEXT NOT NULL DEFAULT '', model_b TEXT NOT NULL DEFAULT '', reviewer TEXT NOT NULL,
                    confidence REAL CHECK(confidence IS NULL OR confidence BETWEEN 0 AND 1),
                    rationale TEXT NOT NULL DEFAULT '', category TEXT NOT NULL DEFAULT '',
                    provenance_type TEXT NOT NULL CHECK(provenance_type IN ('human_review','legacy_import','external_dataset','synthetic_demo')),
                    provenance_details TEXT NOT NULL, qa_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(qa_status IN ('pending','approved','rejected')),
                    prompt_hash TEXT NOT NULL, pair_hash TEXT NOT NULL,
                    split TEXT CHECK(split IS NULL OR split IN ('train','validation','test')),
                    source_preference_id INTEGER REFERENCES preferences(id) ON DELETE SET NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(version_id,pair_hash,reviewer))""",
                "CREATE INDEX IF NOT EXISTS idx_preference_records_version ON preference_records(version_id,split,qa_status)",
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_preference_records_reviewer_ci ON preference_records(version_id,pair_hash,lower(trim(reviewer)))",
                """CREATE TABLE IF NOT EXISTS reward_model_evaluations(
                    id INTEGER PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES preference_dataset_versions(id) ON DELETE RESTRICT,
                    model_name TEXT NOT NULL, model_revision TEXT NOT NULL DEFAULT '', score_source TEXT NOT NULL,
                    sample_count INTEGER NOT NULL CHECK(sample_count>=0), pairwise_accuracy REAL,
                    category_results_json TEXT NOT NULL DEFAULT '{}', predictions_json TEXT NOT NULL,
                    created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
                """CREATE TRIGGER IF NOT EXISTS trg_preference_record_approved_insert
                    BEFORE INSERT ON preference_records
                    WHEN EXISTS(SELECT 1 FROM preference_dataset_versions v WHERE v.id=NEW.version_id AND v.status='approved')
                    BEGIN SELECT RAISE(ABORT,'approved preference dataset versions are immutable'); END""",
                """CREATE TRIGGER IF NOT EXISTS trg_preference_record_approved_update
                    BEFORE UPDATE ON preference_records
                    WHEN EXISTS(SELECT 1 FROM preference_dataset_versions v WHERE v.id=OLD.version_id AND v.status='approved')
                      OR EXISTS(SELECT 1 FROM preference_dataset_versions v WHERE v.id=NEW.version_id AND v.status='approved')
                    BEGIN SELECT RAISE(ABORT,'approved preference dataset versions are immutable'); END""",
                """CREATE TRIGGER IF NOT EXISTS trg_preference_record_approved_delete
                    BEFORE DELETE ON preference_records
                    WHEN EXISTS(SELECT 1 FROM preference_dataset_versions v WHERE v.id=OLD.version_id AND v.status='approved')
                    BEGIN SELECT RAISE(ABORT,'approved preference dataset versions are immutable'); END""",
                """CREATE TRIGGER IF NOT EXISTS trg_preference_version_approved_update
                    BEFORE UPDATE ON preference_dataset_versions WHEN OLD.status='approved'
                    BEGIN SELECT RAISE(ABORT,'approved preference dataset versions are immutable'); END""",
                """CREATE TRIGGER IF NOT EXISTS trg_preference_version_approved_delete
                    BEFORE DELETE ON preference_dataset_versions WHEN OLD.status='approved'
                    BEGIN SELECT RAISE(ABORT,'approved preference dataset versions are immutable'); END""",
            ):
                c.execute(statement)
            c.execute("PRAGMA user_version=13")
            schema_version = 13
        if schema_version < 14:
            for statement in (
                """CREATE TABLE IF NOT EXISTS experiment_manifests(
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, benchmark_run_id INTEGER REFERENCES benchmark_runs(id),
                    dataset_version_id INTEGER REFERENCES golden_dataset_versions(id),
                    dataset_sha256 TEXT NOT NULL DEFAULT '', provider_id TEXT NOT NULL DEFAULT '',
                    model_name TEXT NOT NULL DEFAULT '', model_revision TEXT NOT NULL DEFAULT '',
                    prompt_version_id INTEGER REFERENCES benchmark_prompts(id), prompt_sha256 TEXT NOT NULL DEFAULT '',
                    evaluation_method TEXT NOT NULL, random_seed INTEGER,
                    configuration_json TEXT NOT NULL, configuration_sha256 TEXT NOT NULL,
                    environment_json TEXT NOT NULL DEFAULT '{}', results_json TEXT NOT NULL DEFAULT '{}',
                    created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
                "CREATE INDEX IF NOT EXISTS idx_experiment_manifests_created ON experiment_manifests(created_at)",
                """CREATE TABLE IF NOT EXISTS benchmark_designs(
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, version_number INTEGER NOT NULL CHECK(version_number>0),
                    objective TEXT NOT NULL, dataset_version_id INTEGER REFERENCES golden_dataset_versions(id),
                    design_json TEXT NOT NULL, validation_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','approved')),
                    created_by TEXT NOT NULL, approved_by TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(name,version_number))""",
                "CREATE INDEX IF NOT EXISTS idx_benchmark_designs_created ON benchmark_designs(created_at)",
            ):
                c.execute(statement)
            c.execute("PRAGMA user_version=14")
            schema_version = 14
        if schema_version < 15:
            run_columns = {row["name"] for row in c.execute("PRAGMA table_info(judge_validation_runs)")}
            if "rubric_version" not in run_columns:
                c.execute("ALTER TABLE judge_validation_runs ADD COLUMN rubric_version TEXT NOT NULL DEFAULT ''")
            if "rubric_json" not in run_columns:
                c.execute("ALTER TABLE judge_validation_runs ADD COLUMN rubric_json TEXT NOT NULL DEFAULT '{}'")
            c.execute(
                """CREATE TABLE IF NOT EXISTS judge_execution_attempts(
                    id INTEGER PRIMARY KEY,
                    run_id INTEGER NOT NULL REFERENCES judge_validation_runs(id) ON DELETE CASCADE,
                    case_key TEXT NOT NULL,
                    category TEXT NOT NULL,
                    input_prompt TEXT NOT NULL,
                    input_response TEXT NOT NULL,
                    rubric_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','completed','failed')),
                    output_json TEXT NOT NULL DEFAULT '{}',
                    error_type TEXT,
                    error_message TEXT,
                    provider_request_id TEXT,
                    validation_case_id INTEGER REFERENCES judge_validation_cases(id) ON DELETE SET NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    completed_at TEXT
                )"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_judge_execution_attempts_run ON judge_execution_attempts(run_id,created_at)")
            c.execute("PRAGMA user_version=15")
            schema_version = 15
        if schema_version < 16:
            manifest_columns = {row["name"] for row in c.execute("PRAGMA table_info(experiment_manifests)")}
            if "source_revision_sha256" not in manifest_columns:
                c.execute("ALTER TABLE experiment_manifests ADD COLUMN source_revision_sha256 TEXT NOT NULL DEFAULT ''")
            if "git_commit_sha256" not in manifest_columns:
                c.execute("ALTER TABLE experiment_manifests ADD COLUMN git_commit_sha256 TEXT NOT NULL DEFAULT ''")
            c.execute("PRAGMA user_version=16")

def safe_select(sql: str, args: tuple[Any, ...] = (), limit: int = 1000) -> list[dict[str, Any]]:
    """Run a bounded, read-only SELECT against application tables only."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Enter a SQL query.")
    if len(sql) > 10_000:
        raise ValueError("Query is too long (maximum 10,000 characters).")
    allowed_actions = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                       getattr(sqlite3, "SQLITE_RECURSIVE", -1)}
    allowed_tables = {"tasks", "evaluations", "preferences", "experiments", "audit_log",
                      "video_assets", "video_tasks", "video_task_assets", "video_events",
                      "video_annotations", "physical_error_records", "video_rubrics",
                      "video_rubric_criteria", "video_evaluations", "video_evaluation_scores",
                      "video_preference_pairs", "video_review_records", "video_no_error_records",
                      "prompt_versions", "automated_evaluations", "automated_claims",
                      "automated_citation_assessments", "automated_verification_cache", "annotation_guidelines",
                      "annotation_datasets", "annotation_qa_reviews", "annotation_review_assignments", "ai_assistant_suggestions", "dataset_imports", "dataset_qa_findings",
                      "quality_examples", "quality_annotations", "quality_adjudications", "language_reviews",
                      "support_evaluations", "evaluator_profiles", "evaluator_assignments", "evaluator_feedback",
                      "quality_flags", "quality_control_actions"}
    allowed_functions = {"abs", "avg", "coalesce", "count", "date", "datetime",
                         "ifnull", "instr", "length", "like", "lower", "max", "min", "nullif",
                         "round", "strftime", "substr", "sum", "time", "total", "trim", "typeof",
                         "upper", "unicode"}
    def authorize(action: int, arg1: str | None, arg2: str | None,
                  database: str | None, source: str | None) -> int:
        if action not in allowed_actions:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and arg1 not in allowed_tables:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() not in allowed_functions:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    with connection() as c:
        c.set_authorizer(authorize)
        c.set_progress_handler(lambda: 1, 250_000)
        try:
            cursor = c.execute(sql, args)
            return [dict(row) for row in cursor.fetchmany(max(1, min(int(limit), 1000)))]
        finally:
            c.set_authorizer(None)
            c.set_progress_handler(None, 0)

def execute(sql: str,args: tuple[Any,...]=()) -> int:
    with connection() as c:
        cur=c.execute(sql,args)
        return int(cur.lastrowid or 0)

def rows(sql: str,args: tuple[Any,...]=()) -> list[dict[str,Any]]:
    with connection() as c:
        return [dict(r) for r in c.execute(sql,args).fetchall()]

def audit(actor: str,action: str,entity: str,entity_id: int|None,details: dict[str,Any]) -> None:
    execute("INSERT INTO audit_log(actor,action,entity,entity_id,details) VALUES(?,?,?,?,?)",
            (actor,action,entity,entity_id,json.dumps(details,ensure_ascii=False)))

def audit_in(c: sqlite3.Connection, actor: str, action: str, entity: str,
             entity_id: int | None, details: dict[str, Any]) -> None:
    """Write an audit record in the caller's current transaction."""
    c.execute("INSERT INTO audit_log(actor,action,entity,entity_id,details) VALUES(?,?,?,?,?)",
              (actor, action, entity, entity_id, json.dumps(details, ensure_ascii=False)))
