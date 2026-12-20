"""Reproducible, secret-minimized benchmark experiment manifests."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sqlite3
import re
import subprocess
from pathlib import Path
from typing import Any

import aitel
from aitel import benchmarking, golden_datasets
from aitel.db import audit_in, connection, rows

SAFE_CONFIGURATION_KEYS = {
    "score_scale", "evaluator_version", "method_version", "temperature", "top_p",
    "max_tokens", "max_output_tokens", "max_claims", "seed", "num_ctx", "num_predict",
}
SAFE_STRING_KEYS = {"score_scale", "evaluator_version", "method_version"}
PACKAGE_DISTRIBUTIONS = {
    "streamlit": "streamlit", "pandas": "pandas", "numpy": "numpy",
    "scikit_learn": "scikit-learn", "jsonschema": "jsonschema",
    "openai": "openai", "opencv": "opencv-python-headless",
}
SENSITIVE_TEXT_MARKERS = ("api_key", "api key", "secret", "token", "password", "bearer",
                          "authorization", "://", "sk-", "ghp_", "gho_", "xoxb-", "xoxp-")


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _dependency_hash() -> str:
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for name in ("requirements.txt", "requirements-training.txt"):
        path = root / name
        if path.is_file():
            digest.update(name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _resolved_packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name, distribution in PACKAGE_DISTRIBUTIONS.items():
        try:
            versions[name] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_commit_hash() -> str:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _source_revision_hash() -> str:
    root = Path(__file__).resolve().parent.parent
    excluded_dirs = {".git", ".venv", "venv", "__pycache__", "media", "node_modules"}
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in excluded_dirs for part in relative.parts):
            continue
        if relative.name.startswith(".env") or relative.suffix.lower() in {
            ".db", ".sqlite", ".sqlite3", ".pyc", ".log", ".png", ".jpg",
            ".jpeg", ".mp4", ".webm",
        }:
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError:
            continue
        digest.update(b"\0")
    return digest.hexdigest()


def _safe_label(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@/+ -]{0,100}", value):
        return ""
    folded = value.casefold()
    if any(marker in folded for marker in SENSITIVE_TEXT_MARKERS):
        return ""
    return value


def create_manifest(name: str, benchmark_run_id: int, actor: str, *, seed: int | None = None) -> int:
    if not isinstance(name, str) or not name.strip() or len(name) > 200:
        raise ValueError("Manifest name is required and must be under 200 characters.")
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("Manifest creator label is required.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("Random seed must be an integer or omitted.")
    run = benchmarking._run(benchmark_run_id)
    report = benchmarking.run_report(benchmark_run_id)
    dataset_text = golden_datasets.export_version_jsonl(run["version_id"])
    prompt_snapshot = run.get("prompt_snapshot") or ""
    full_configuration = run.get("configuration") or {}
    safe_configuration: dict[str, Any] = {}
    for key in sorted(SAFE_CONFIGURATION_KEYS & full_configuration.keys()):
        value = full_configuration[key]
        if key in SAFE_STRING_KEYS:
            safe_value = _safe_label(value)
            if safe_value:
                safe_configuration[key] = safe_value
        elif isinstance(value, (int, float, bool)) and (
            isinstance(value, bool) or (not isinstance(value, float) or math.isfinite(value))
        ):
            safe_configuration[key] = value
    if "seed" not in safe_configuration and seed is not None:
        safe_configuration["seed"] = seed
    safe_provider = _safe_label(run["provider_id"]) or "redacted"
    safe_model = _safe_label(run["requested_model"]) or "redacted"
    safe_revision = _safe_label(run.get("model_version") or "")
    configuration_hash = _canonical_hash({
        "provider_id": safe_provider, "model": safe_model,
        "model_version": safe_revision, "prompt_version_id": run.get("prompt_version_id"),
        "dataset_version_id": run["version_id"], "safe_configuration": safe_configuration,
    })
    environment = {
        "aitel_version": aitel.__version__,
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "platform": platform.system(),
        "dependency_manifest_sha256": _dependency_hash(),
        "resolved_package_versions": _resolved_packages(),
        "git_commit": _git_commit_hash(),
        "source_revision_sha256": _source_revision_hash(),
    }
    with connection() as conn:
        git_commit = environment["git_commit"]
        source_revision = environment["source_revision_sha256"]
        cursor = conn.execute(
            """INSERT INTO experiment_manifests
               (name,benchmark_run_id,dataset_version_id,dataset_sha256,provider_id,model_name,model_revision,
                prompt_version_id,prompt_sha256,evaluation_method,random_seed,configuration_json,
                configuration_sha256,environment_json,results_json,created_by,
                source_revision_sha256,git_commit_sha256)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (name.strip(), benchmark_run_id, run["version_id"], hashlib.sha256(dataset_text.encode("utf-8")).hexdigest(),
             safe_provider, safe_model, safe_revision,
             run.get("prompt_version_id"), hashlib.sha256(prompt_snapshot.encode("utf-8")).hexdigest(),
             "benchmark_run", seed, json.dumps(safe_configuration, sort_keys=True, ensure_ascii=False),
             configuration_hash, json.dumps(environment, sort_keys=True),
             json.dumps(report["summary"], ensure_ascii=False, sort_keys=True, default=str), actor.strip(),
             source_revision, git_commit),
        )
        manifest_id = int(cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "experiment_manifest", manifest_id,
                 {"benchmark_run_id": benchmark_run_id, "configuration_sha256": configuration_hash,
                  "dataset_sha256": hashlib.sha256(dataset_text.encode("utf-8")).hexdigest()})
        return manifest_id


def manifests() -> list[dict[str, Any]]:
    return rows(
        """SELECT id,name,benchmark_run_id,dataset_version_id,dataset_sha256,provider_id,model_name,
           model_revision,prompt_version_id,prompt_sha256,evaluation_method,random_seed,
           configuration_sha256,source_revision_sha256,git_commit_sha256,created_by,created_at
           FROM experiment_manifests ORDER BY id DESC"""
    )


def manifest(manifest_id: int) -> dict[str, Any]:
    found = rows("SELECT * FROM experiment_manifests WHERE id=?", (manifest_id,))
    if not found:
        raise ValueError("Experiment manifest was not found.")
    item = found[0]
    for key in ("configuration_json", "environment_json", "results_json"):
        item[key.removesuffix("_json")] = json.loads(item.pop(key))
    return item


def verify_manifest(manifest_id: int) -> dict[str, Any]:
    """Compare reproducibility identity against the current source and referenced run."""
    item = manifest(manifest_id)
    current_source = _source_revision_hash()
    current_git = _git_commit_hash()
    mismatches: list[str] = []
    environment = item["environment"]
    if environment.get("source_revision_sha256") and (
        environment["source_revision_sha256"] != current_source
    ):
        mismatches.append("source_revision")
    if environment.get("git_commit") and environment["git_commit"] != current_git:
        mismatches.append("git_commit")
    run = benchmarking._run(item["benchmark_run_id"])
    dataset_text = golden_datasets.export_version_jsonl(run["version_id"])
    current_dataset = hashlib.sha256(dataset_text.encode("utf-8")).hexdigest()
    if item["dataset_sha256"] != current_dataset:
        mismatches.append("dataset")
    prompt_snapshot = run.get("prompt_snapshot") or ""
    current_prompt = hashlib.sha256(prompt_snapshot.encode("utf-8")).hexdigest()
    if item["prompt_sha256"] != current_prompt:
        mismatches.append("prompt")
    return {
        "manifest_id": manifest_id,
        "status": "reproducible_identity_match" if not mismatches else "identity_changed",
        "mismatches": mismatches,
        "current_source_revision_sha256": current_source,
        "current_git_commit": current_git,
    }
