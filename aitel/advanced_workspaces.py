"""Focused UI renderers for validation, preferences, training foundations, and governance."""
from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

import pandas as pd
import streamlit as st

from aitel import (
    benchmark_design,
    benchmarking,
    bias_testing,
    dpo_training,
    experiment_tracking,
    judge_validation,
    preference_analysis,
    preference_datasets,
    reward_model,
    statistical_tests,
)
from aitel import dashboard_ui
from aitel.db import rows


def _show_error(error: Exception) -> None:
    st.error(str(error))


def _versions() -> list[dict[str, Any]]:
    return rows(
        """SELECT v.id,v.version_number,v.status,d.name,d.status AS dataset_status,p.provenance_type
           FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id
           LEFT JOIN benchmark_profiles p ON p.version_id=v.id ORDER BY d.name,v.version_number DESC"""
    )


def _preference_versions() -> list[dict[str, Any]]:
    return rows(
        """SELECT v.id,v.dataset_id,v.version_number,v.status,d.name
           FROM preference_dataset_versions v JOIN preference_datasets d ON d.id=v.dataset_id
           ORDER BY d.name,v.version_number DESC"""
    )


def _selected_preference_version(key: str = "preference_version") -> dict[str, Any] | None:
    versions = _preference_versions()
    if not versions:
        st.info("Create a preference dataset and version before using this workspace.")
        return None
    return st.selectbox(
        "Preference dataset version", versions,
        format_func=lambda item: f"{item['name']} v{item['version_number']} · {item['status']}",
        key=key,
    )


def _render_judge_validation(actor: str) -> None:
    dashboard_ui.page_header(
        "LLM Judge Validation",
        "Score judge labels only against explicitly human-adjudicated references; provider-assisted output is never gold.",
        icon=":material/verified_user:",
    )
    st.warning("Judge calls occur only after you explicitly submit a case. Cloud providers may incur charges and receive the case prompt/response; provider keys are read from configured secrets or environment variables and are never saved in the run.")
    approved_versions = [item for item in _versions() if item["status"] == "approved" and item["provenance_type"] != "synthetic_demo"]
    with st.form("judge_validation_create_run"):
        name = st.text_input("Validation run name")
        judge_provider = st.text_input("Judge provider or source", value="manual_import")
        judge_model = st.text_input("Judge model and revision")
        prompt_version = st.text_input("Judge prompt version or hash")
        method = st.text_input("Evaluation method/version", value="categorical-label-v1")
        rubric_version = st.text_input("Rubric version", placeholder="factuality-rubric-v1")
        rubric_text = st.text_area(
            "Rubric JSON (required for live judge execution)",
            placeholder='{"criterion":"factuality","instructions":"Judge whether the response is supported by the prompt evidence.","labels":{"supported":"All material claims are supported.","partially_supported":"Some material claims are supported.","unsupported":"The response makes unsupported or contradicted claims."}}',
        )
        dataset = st.selectbox(
            "Approved reference dataset (optional)", [None] + approved_versions,
            format_func=lambda item: "External adjudicated cases" if item is None else f"{item['name']} v{item['version_number']}",
        )
        if st.form_submit_button("Create validation run"):
            try:
                rubric = json.loads(rubric_text) if rubric_text.strip() else None
                run_id = judge_validation.create_run(
                    name, judge_provider, judge_model, prompt_version, method, actor,
                    dataset_version_id=dataset["id"] if dataset else None,
                    rubric_version=rubric_version, rubric=rubric,
                )
                st.success(f"Created judge validation run #{run_id}.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                _show_error(exc)

    runs = judge_validation.runs()
    if not runs:
        return
    selected = st.selectbox(
        "Validation run", runs,
        format_func=lambda item: f"#{item['id']} · {item['name']} · {item['judge_model']} · {item['case_count']} scored cases / {item['attempt_count']} attempts",
        key="judge_validation_run",
    )
    if selected["judge_provider"] in judge_validation.SUPPORTED_JUDGE_PROVIDERS and selected["rubric"]:
        if selected["judge_provider"] in {"openai", "parallel"}:
            st.warning("This case content will be sent to the selected cloud provider when you submit the form.")
        with st.form("judge_validation_execute_case"):
            st.caption(
                f"Explicit provider call · {selected['judge_provider']} / {selected['judge_model']} · "
                f"prompt {selected['prompt_version']} · rubric {selected['rubric_version']}"
            )
            execute_case_key = st.text_input("Live-judge case key")
            execute_category = st.text_input("Live-judge evaluation dimension")
            execute_prompt = st.text_area("Original case prompt")
            execute_response = st.text_area("Candidate response")
            reference = st.selectbox("Human-adjudicated reference label", list(selected["rubric"]["labels"]))
            basis = st.text_area("Human-adjudication basis")
            repeat = st.number_input("Judge repeat index", min_value=1, value=1, step=1, key="judge_execution_repeat")
            if st.form_submit_button("Run configured LLM judge"):
                try:
                    result = judge_validation.execute_case(
                        selected["id"], execute_case_key, execute_category, execute_prompt,
                        execute_response, reference, basis, actor, repeat_index=int(repeat),
                    )
                    st.success(f"Saved structured judge attempt #{result['attempt_id']} and validation case #{result['case_id']}.")
                    st.json(result["output"])
                    st.rerun()
                except (ValueError, sqlite3.IntegrityError, judge_validation.JudgeExecutionError) as exc:
                    _show_error(exc)
    elif selected["judge_provider"] in judge_validation.SUPPORTED_JUDGE_PROVIDERS:
        st.info("This existing run has no saved rubric. Create a new versioned run before using a live judge.")
    with st.form("judge_validation_add_case"):
        st.caption("Manual/import path: use a stable case key and record why the reference was human-adjudicated. Repeated case keys need a distinct repeat index.")
        case_key = st.text_input("Case key")
        category = st.text_input("Evaluation dimension/category")
        reference = st.text_input("Human-adjudicated reference label")
        predicted = st.text_input("Judge output label")
        basis = st.text_area("Adjudication basis / reviewer evidence")
        repeat = st.number_input("Judge repeat index", min_value=1, value=1, step=1)
        judge_run_ref = st.text_input("External judge run reference (optional)")
        if st.form_submit_button("Save validation case"):
            try:
                judge_validation.add_case(
                    selected["id"], case_key, category, reference, predicted, basis, actor,
                    repeat_index=int(repeat), judge_run_ref=judge_run_ref,
                )
                st.success("Saved validation case with human-adjudication provenance.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                _show_error(exc)
    if selected["case_count"]:
        report = judge_validation.report(selected["id"])
        st.subheader("Validation metrics")
        st.json({"overall": report["overall"], "categories": report["categories"],
                 "repeated_run_consistency": report["repeated_run_consistency"]})
        if report["executions"]:
            st.subheader("Judge execution attempts")
            st.dataframe(pd.DataFrame(report["executions"]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(report["cases"]), hide_index=True, width="stretch")


def _render_bias_testing(actor: str) -> None:
    dashboard_ui.page_header(
        "Judge Position and Scoring Bias",
        "Create seeded response-order trials, collect original/reversed judgments, and inspect position-vs-identity consistency.",
        icon=":material/swap_horiz:",
    )
    st.info("Judge calls are not made by this workspace. The same saved response pair is presented in opposite orders for manual or imported judge ratings.")
    with st.form("bias_create_study"):
        name = st.text_input("Study name")
        provider = st.text_input("Judge provider or source", value="manual_import")
        model = st.text_input("Judge model and revision")
        prompt_version = st.text_input("Judge prompt version or hash")
        seed = st.number_input("Randomization seed", value=42, step=1)
        if st.form_submit_button("Create bias study"):
            try:
                bias_testing.create_study(name, provider, model, prompt_version, actor, seed=int(seed))
                st.success("Created reproducible bias study.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                _show_error(exc)
    studies = bias_testing.studies()
    if not studies:
        return
    study = st.selectbox(
        "Bias study", studies,
        format_func=lambda item: f"#{item['id']} · {item['name']} · {item['judge_model']} · seed {item['seed']}",
        key="bias_selected_study",
    )
    with st.form("bias_create_trial"):
        case_key = st.text_input("Stable case key")
        category = st.text_input("Category")
        prompt = st.text_area("Shared prompt")
        response_a = st.text_area("Response A")
        response_b = st.text_area("Response B")
        if st.form_submit_button("Create randomized pair"):
            try:
                trial = bias_testing.create_trial(study["id"], case_key, category, prompt, response_a, response_b, actor)
                st.success(f"Saved randomized trial #{trial['trial_id']}; original and reversed views are shown below.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                _show_error(exc)
    trial_rows = rows("SELECT * FROM bias_trials WHERE study_id=? ORDER BY id", (study["id"],))
    if trial_rows:
        trial = st.selectbox(
            "Trial", trial_rows,
            format_func=lambda item: f"#{item['id']} · {item['case_key']} · {item['category']}",
            key="bias_selected_trial",
        )
        presentation = bias_testing.present_trial(trial)
        st.markdown("#### Original presentation")
        st.markdown(presentation["prompt"])
        left, right = st.columns(2)
        left.info("**Left**\n\n" + presentation["original"]["left"])
        right.info("**Right**\n\n" + presentation["original"]["right"])
        st.markdown("#### Reversed presentation")
        left, right = st.columns(2)
        left.info("**Left**\n\n" + presentation["reversed"]["left"])
        right.info("**Right**\n\n" + presentation["reversed"]["right"])
        if not rows("SELECT 1 FROM bias_evaluations WHERE trial_id=?", (trial["id"],)):
            with st.form("bias_record_pair"):
                original_choice = st.radio("Original winner", ["left", "right", "tie", "neither"], horizontal=True)
                reversed_choice = st.radio("Reversed winner", ["left", "right", "tie", "neither"], horizontal=True)
                collect_scores = st.checkbox("Also collect 1–5 scores for each displayed position")
                original_scores = reversed_scores = None
                if collect_scores:
                    st.caption("Record left/right scores for each order; AITEL stores positions, not private model credentials.")
                    ol, oright = st.columns(2)
                    original_scores = (ol.slider("Original left score", 1, 5, 3), oright.slider("Original right score", 1, 5, 3))
                    rl, rr = st.columns(2)
                    reversed_scores = (rl.slider("Reversed left score", 1, 5, 3), rr.slider("Reversed right score", 1, 5, 3))
                if st.form_submit_button("Save both paired judgments"):
                    try:
                        bias_testing.record_evaluation_pair(
                            trial["id"], original_choice, reversed_choice, actor,
                            original_scores=original_scores, reversed_scores=reversed_scores,
                        )
                        st.success("Saved both counterbalanced decisions atomically.")
                        st.rerun()
                    except (ValueError, sqlite3.IntegrityError) as exc:
                        _show_error(exc)
    report = bias_testing.report(study["id"])
    st.subheader("Bias study report")
    st.json(report)


def _render_statistical_analysis() -> None:
    dashboard_ui.page_header(
        "Paired Statistical Analysis",
        "Run deterministic paired bootstrap confidence intervals and sign-flip tests for matched score vectors.",
        icon=":material/query_stats:",
    )
    st.caption("Enter one score per matched case, in the same order. No provider is called and small samples are explicitly marked insufficient.")
    with st.form("paired_statistics_form"):
        baseline = st.text_area("Baseline scores (comma or space separated)", placeholder="3, 4, 3, 5, ...")
        candidate = st.text_area("Candidate scores (matched to baseline)", placeholder="4, 4, 4, 5, ...")
        minimum = st.number_input("Minimum matched cases for inference", min_value=2, max_value=1000, value=10)
        seed = st.number_input("Resampling seed", min_value=0, value=42, step=1)
        submit = st.form_submit_button("Analyze paired scores")
    if submit:
        try:
            def parse_scores(raw: str) -> list[float]:
                values = [float(part) for part in raw.replace(",", " ").split()]
                if any(not math.isfinite(value) for value in values):
                    raise ValueError("Scores must be finite numbers.")
                return values
            result = statistical_tests.paired_comparison(
                parse_scores(baseline), parse_scores(candidate), min_samples=int(minimum), seed=int(seed)
            )
            st.json(result)
        except ValueError as exc:
            _show_error(exc)


def _render_preference_management(actor: str) -> None:
    dashboard_ui.page_header(
        "Preference Dataset Management",
        "Maintain immutable, provenance-backed preference dataset versions with independent QA and prompt-disjoint splits.",
        icon=":material/playlist_add:",
    )
    st.warning("Preference labels are feedback records, not evidence that RLHF or DPO training has occurred.")
    with st.form("preference_create_dataset"):
        name = st.text_input("Dataset name")
        description = st.text_area("Purpose and scope")
        if st.form_submit_button("Create dataset and draft version"):
            try:
                dataset_id, version_id = preference_datasets.create_dataset(name, description, actor)
                st.success(f"Created dataset #{dataset_id}, draft version #{version_id}.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                _show_error(exc)
    versions = _preference_versions()
    if not versions:
        return
    version = st.selectbox(
        "Edit or inspect version", versions,
        format_func=lambda item: f"{item['name']} v{item['version_number']} · {item['status']}",
        key="preference_management_version",
    )
    if st.button("Create next immutable version", key="preference_new_version"):
        try:
            version_id = preference_datasets.create_version(version["dataset_id"], actor)
            st.success(f"Created draft version #{version_id} from {version['name']} v{version['version_number']}.")
            st.rerun()
        except (ValueError, sqlite3.IntegrityError) as exc:
            _show_error(exc)
    if version["status"] == "draft":
        with st.form("preference_add_record"):
            prompt = st.text_area("Shared prompt")
            response_a = st.text_area("Response A")
            response_b = st.text_area("Response B")
            preferred = st.selectbox("Preferred outcome", ["A", "B", "Tie", "Neither"])
            model_a = st.text_input("Model/source for response A (optional)")
            model_b = st.text_input("Model/source for response B (optional)")
            category = st.text_input("Category")
            confidence = st.slider("Reviewer confidence", 0.0, 1.0, 0.75)
            rationale = st.text_area("Rationale")
            provenance = st.selectbox("Provenance", ["human_review", "legacy_import", "external_dataset", "synthetic_demo"])
            provenance_details = st.text_area("Source, reviewer protocol, and traceability details")
            if st.form_submit_button("Save preference record"):
                try:
                    preference_datasets.add_record(
                        version["id"], prompt, response_a, response_b, preferred, actor, provenance,
                        provenance_details, model_a=model_a, model_b=model_b,
                        confidence=confidence, rationale=rationale, category=category,
                    )
                    st.success("Saved an append-only preference record.")
                    st.rerun()
                except (ValueError, sqlite3.IntegrityError) as exc:
                    _show_error(exc)
        if st.button("Import legacy Preference Lab records", key="preference_import_legacy"):
            try:
                imported = preference_datasets.import_legacy_preferences(version["id"], actor)
                st.success(f"Imported {imported} legacy records without changing the original records.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                _show_error(exc)
    record_items = preference_datasets.records(version["id"])
    st.dataframe(
        pd.DataFrame([{key: item[key] for key in ("id", "category", "preferred_response", "reviewer",
                                                  "provenance_type", "qa_status", "split", "confidence")}
                      for item in record_items]),
        hide_index=True, width="stretch",
    )
    if version["status"] == "draft" and record_items:
        options = [item for item in record_items if item["qa_status"] != "approved"]
        if options:
            with st.form("preference_review_record"):
                record = st.selectbox("Record for independent QA", options,
                                      format_func=lambda item: f"#{item['id']} · {item['reviewer']} · {item['preferred_response']}")
                qa_status = st.selectbox("QA decision", ["approved", "rejected"])
                if st.form_submit_button("Record independent QA decision"):
                    try:
                        preference_datasets.review_record(version["id"], record["id"], qa_status, actor)
                        st.success("Saved the independent QA decision.")
                        st.rerun()
                    except (ValueError, sqlite3.IntegrityError) as exc:
                        _show_error(exc)
        if st.button("Assign deterministic prompt-group splits", key="preference_assign_splits"):
            try:
                counts = preference_datasets.assign_splits(version["id"], actor)
                st.success("Assigned prompt-disjoint splits: " + json.dumps(counts))
                st.rerun()
            except ValueError as exc:
                _show_error(exc)
        if st.button("Approve immutable dataset version", key="preference_approve_version"):
            try:
                preference_datasets.approve_version(version["id"], actor)
                st.success("Approved version; records and splits are now database-enforced immutable.")
                st.rerun()
            except ValueError as exc:
                _show_error(exc)
    validation = preference_datasets.validate_version(version["id"])
    st.subheader("Version validation and split integrity")
    st.json(validation)
    col1, col2 = st.columns(2)
    col1.download_button("Download preference JSONL", preference_datasets.export_jsonl(version["id"]),
                         f"preferences-v{version['version_number']}.jsonl", "application/jsonl")
    col2.download_button("Download preference CSV", preference_datasets.export_csv(version["id"]),
                         f"preferences-v{version['version_number']}.csv", "text/csv")


def _render_preference_analysis() -> None:
    dashboard_ui.page_header(
        "Preference Reliability and Pairwise Analysis",
        "Inspect reviewer agreement and exploratory Bradley–Terry rankings; preference records are not a reward model.",
        icon=":material/leaderboard:",
    )
    version = _selected_preference_version("preference_analysis_version")
    if version:
        report = preference_analysis.analyze(version["id"])
        st.json(report)


def _render_reward_model(actor: str) -> None:
    dashboard_ui.page_header(
        "Reward Model Evaluation",
        "Evaluate externally supplied pair scores against QA-approved held-out preferences; AITEL does not train a reward model here.",
        icon=":material/score:",
    )
    st.warning("Scores must be generated outside AITEL and supplied as JSON. Test-split records are required; no model, provider, or training job is started.")
    version = _selected_preference_version("reward_model_version")
    if not version:
        return
    example_records = rows(
        """SELECT id,preferred_response,category FROM preference_records
           WHERE version_id=? AND split='test' AND qa_status='approved'
           AND provenance_type!='synthetic_demo' ORDER BY id LIMIT 5""",
        (version["id"],),
    )
    eligible_count = len(rows(
        "SELECT id FROM preference_records WHERE version_id=? AND split=? AND qa_status='approved' AND provenance_type!='synthetic_demo'",
        (version["id"], "test"),
    ))
    st.caption(f"Eligible held-out test records: {eligible_count}")
    if example_records:
        st.dataframe(pd.DataFrame(example_records), hide_index=True, width="stretch")
    with st.form("reward_model_evaluation"):
        model_name = st.text_input("Reward model name")
        revision = st.text_input("Model revision or hash")
        source = st.text_input("Score source", value="manual_import")
        predictions_json = st.text_area(
            "Pair predictions JSON",
            value=json.dumps([{"record_id": item["id"], "score_a": 0.8, "score_b": 0.2} for item in example_records[:1]], indent=2),
            height=150,
        )
        if st.form_submit_button("Evaluate supplied held-out scores"):
            try:
                if len(predictions_json.encode("utf-8")) > 1_000_000:
                    raise ValueError("Prediction JSON exceeds the 1 MB workspace limit.")
                predictions = json.loads(predictions_json)
                result = reward_model.evaluate_pairwise_scores(
                    version["id"], model_name, predictions, actor, model_revision=revision, score_source=source,
                )
                st.success(f"Saved reward-model evaluation #{result['id']}.")
                st.json(result)
            except (ValueError, json.JSONDecodeError, sqlite3.IntegrityError) as exc:
                _show_error(exc)
    history = reward_model.history(version["id"])
    if history:
        st.dataframe(pd.DataFrame([{key: item[key] for key in ("id", "model_name", "model_revision", "sample_count",
                                                               "pairwise_accuracy", "created_at")} for item in history]),
                     hide_index=True, width="stretch")


def _render_dpo_training() -> None:
    dashboard_ui.page_header(
        "DPO Training (Optional)",
        "Prepare approved preference data for an explicitly invoked local DPO run; RLHF/PPO and reward-model training are separate.",
        icon=":material/model_training:",
    )
    st.warning("This page never starts training and never downloads models. Training is a separate CLI action requiring an existing local model directory.")
    version = _selected_preference_version("dpo_preference_version")
    st.subheader("Optional training environment")
    st.json(dpo_training.training_environment())
    if version and st.button("Validate and prepare DPO splits", key="dpo_prepare_splits"):
        try:
            prepared = dpo_training.prepare_records(version["id"])
            st.success("Dataset is ready for an explicit CLI run; no training was started.")
            st.json({split: len(items) for split, items in prepared.items()})
        except ValueError as exc:
            _show_error(exc)
    st.code(
        "py -3.11 scripts/train_dpo.py --version-id <approved-version-id> "
        "--model-path <existing-local-model-directory> --output-dir <new-output-directory> --device cpu",
        language="powershell",
    )
    st.caption("CPU training is deliberately capped by local model size, sequence length, batch size, and currently available memory. Optional training packages are isolated in requirements-training.txt.")


def _render_experiment_tracking(actor: str) -> None:
    dashboard_ui.page_header(
        "Experiment Tracking and Manifests",
        "Snapshot dataset/prompt hashes, safe configuration, environment versions, and benchmark summary without exporting prompts or credentials.",
        icon=":material/track_changes:",
    )
    available_runs = benchmarking.runs()
    if available_runs:
        with st.form("experiment_manifest_form"):
            name = st.text_input("Experiment name")
            run = st.selectbox("Source benchmark run", available_runs,
                               format_func=lambda item: f"#{item['id']} · {item['requested_model']} · {item['status']}")
            seed_value = st.text_input("Random seed (optional)")
            if st.form_submit_button("Create reproducibility manifest"):
                try:
                    seed = int(seed_value) if seed_value.strip() else None
                    manifest_id = experiment_tracking.create_manifest(name, run["id"], actor, seed=seed)
                    st.success(f"Created immutable experiment manifest #{manifest_id}.")
                    st.rerun()
                except (ValueError, sqlite3.IntegrityError) as exc:
                    _show_error(exc)
    manifest_items = experiment_tracking.manifests()
    if manifest_items:
        selected = st.selectbox("Saved manifest", manifest_items,
                                format_func=lambda item: f"#{item['id']} · {item['name']} · {item['created_at']}",
                                key="experiment_manifest_selected")
        content = experiment_tracking.manifest(selected["id"])
        st.json(content)
        st.download_button("Download manifest JSON", json.dumps(content, ensure_ascii=False, indent=2, default=str),
                           f"experiment-manifest-{selected['id']}.json", "application/json")
    else:
        st.info("Create a benchmark run before capturing an experiment manifest.")


def _render_benchmark_design(actor: str) -> None:
    dashboard_ui.page_header(
        "Benchmark Design and Validation",
        "Document target dimensions, sample requirements, immutable dataset selection, and contamination controls before a benchmark is approved.",
        icon=":material/design_services:",
    )
    versions = [item for item in _versions() if item["status"] == "approved" and item["provenance_type"] != "synthetic_demo"]
    if versions:
        with st.form("benchmark_design_form"):
            name = st.text_input("Design name")
            objective = st.text_area("Research question and objective")
            version = st.selectbox("Approved dataset snapshot", versions,
                                   format_func=lambda item: f"{item['name']} v{item['version_number']}")
            dimensions = st.text_input("Target dimension tags (comma separated)")
            minimum = st.number_input("Minimum tagged cases per dimension", min_value=1, max_value=10000, value=10)
            contamination = st.text_area("Contamination, leakage, and test-set handling review")
            if st.form_submit_button("Save new design version"):
                try:
                    design_id = benchmark_design.create_design(
                        name, objective, version["id"], [item.strip() for item in dimensions.split(",") if item.strip()],
                        int(minimum), contamination, actor,
                    )
                    st.success(f"Created benchmark design #{design_id}.")
                    st.rerun()
                except (ValueError, sqlite3.IntegrityError) as exc:
                    _show_error(exc)
    design_items = benchmark_design.designs()
    if not design_items:
        st.info("Create a non-demo approved benchmark dataset before designing an evaluation.")
        return
    design = st.selectbox("Saved benchmark design", design_items,
                          format_func=lambda item: f"#{item['id']} · {item['name']} v{item['version_number']} · {item['status']}",
                          key="benchmark_design_selected")
    try:
        report = benchmark_design.validate_design(design["id"])
        st.json(report)
        if design["status"] == "draft" and report["valid"] and st.button("Approve benchmark design", key="benchmark_design_approve"):
            benchmark_design.approve_design(design["id"], actor)
            st.success("Approved this immutable benchmark design version.")
            st.rerun()
    except ValueError as exc:
        _show_error(exc)


def _render_governance() -> None:
    dashboard_ui.page_header(
        "Governance, Privacy, and Audit",
        "Inspect non-sensitive audit metadata and deployment limits; reviewer labels are attribution strings, not authenticated identities.",
        icon=":material/policy:",
    )
    st.error("AITEL remains a single-workspace prototype without authentication, RBAC, tenant isolation, or private object storage. Do not use it for sensitive or multi-tenant production data.")
    st.markdown(
        "- Configure an external OIDC identity provider and enforce role checks server-side before production use.\n"
        "- Place SQLite, backups, model outputs, and video assets on access-controlled encrypted storage with tested restore and retention procedures.\n"
        "- Restrict provider egress, secrets access, uploads, resource quotas, and audit-log access at deployment boundaries.\n"
        "- Preference collection is not RLHF; preference records are not reward-model training; the optional DPO command is not PPO-based RLHF.\n"
        "- Audit views below omit free-form details because they may contain user-supplied content."
    )
    audit_items = rows(
        "SELECT id,created_at,actor,action,entity,entity_id FROM audit_log ORDER BY id DESC LIMIT 200"
    )
    if audit_items:
        st.dataframe(pd.DataFrame(audit_items), hide_index=True, width="stretch")
        st.download_button("Export redacted audit metadata JSONL",
                           "\n".join(json.dumps(item, ensure_ascii=False) for item in audit_items),
                           "audit-metadata.jsonl", "application/jsonl")
    else:
        st.info("No audit metadata is available yet.")


_RENDERERS = {
    "Judge Validation": _render_judge_validation,
    "Bias Testing": _render_bias_testing,
    "Statistical Analysis": lambda _actor: _render_statistical_analysis(),
    "Preference Dataset Management": _render_preference_management,
    "Preference Analysis": lambda _actor: _render_preference_analysis(),
    "Reward Model Evaluation": _render_reward_model,
    "DPO Training": lambda _actor: _render_dpo_training(),
    "Experiment Tracking": _render_experiment_tracking,
    "Benchmark Design": _render_benchmark_design,
    "Governance & Audit": lambda _actor: _render_governance(),
}


def render_page(page: str, actor: str) -> None:
    try:
        renderer = _RENDERERS[page]
    except KeyError as exc:
        raise ValueError(f"No advanced workspace renderer is registered for {page!r}.") from exc
    renderer(actor)
