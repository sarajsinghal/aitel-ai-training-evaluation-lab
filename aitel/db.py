from __future__ import annotations
import json
import os
import sqlite3
from contextlib import contextmanager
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

def init_db() -> None:
    with connection() as c:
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
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(name,version)
        );
        CREATE TABLE IF NOT EXISTS quality_examples(
            id INTEGER PRIMARY KEY, example_key TEXT NOT NULL UNIQUE, input_text TEXT NOT NULL,
            task_type TEXT NOT NULL, language TEXT NOT NULL, is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1)),
            expected_annotators INTEGER NOT NULL DEFAULT 2 CHECK(expected_annotators BETWEEN 1 AND 10),
            reference_labels_json TEXT NOT NULL DEFAULT '{}', demo_decisions_json TEXT NOT NULL DEFAULT '[]',
            adjudicated_label TEXT, disagreement_example INTEGER NOT NULL DEFAULT 0 CHECK(disagreement_example IN (0,1)),
            created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS quality_annotations(
            id INTEGER PRIMARY KEY, example_id INTEGER NOT NULL REFERENCES quality_examples(id) ON DELETE CASCADE,
            annotator TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0), primary_label TEXT NOT NULL,
            labels_json TEXT NOT NULL DEFAULT '{}', notes TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '',
            is_ambiguous INTEGER NOT NULL DEFAULT 0 CHECK(is_ambiguous IN (0,1)),
            error_categories_json TEXT NOT NULL DEFAULT '[]', guideline_id INTEGER REFERENCES annotation_guidelines(id),
            status TEXT NOT NULL CHECK(status IN ('draft','complete')), correction_of INTEGER REFERENCES quality_annotations(id),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(example_id,annotator,version)
        );
        CREATE TABLE IF NOT EXISTS quality_adjudications(
            id INTEGER PRIMARY KEY, example_id INTEGER NOT NULL REFERENCES quality_examples(id) ON DELETE CASCADE,
            annotation_a_id INTEGER NOT NULL REFERENCES quality_annotations(id), annotation_b_id INTEGER NOT NULL REFERENCES quality_annotations(id),
            adjudicator TEXT NOT NULL, final_label TEXT NOT NULL, final_labels_json TEXT NOT NULL DEFAULT '{}',
            rationale TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS language_reviews(
            id INTEGER PRIMARY KEY, direction TEXT NOT NULL, style TEXT NOT NULL, source_text TEXT NOT NULL,
            candidate_text TEXT NOT NULL, corrected_text TEXT NOT NULL DEFAULT '', scores_json TEXT NOT NULL,
            issue_categories_json TEXT NOT NULL DEFAULT '[]', evidence_json TEXT NOT NULL DEFAULT '{}',
            rationale TEXT NOT NULL, evaluator TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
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
        )
        for trigger in triggers:c.execute(trigger)
        if c.execute("PRAGMA user_version").fetchone()[0] < 6:
            c.execute("PRAGMA user_version=6")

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
