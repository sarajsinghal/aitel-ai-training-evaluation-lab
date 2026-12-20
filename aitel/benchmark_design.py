"""Versioned benchmark-design plans and contamination/sample-coverage checks."""
from __future__ import annotations

import hashlib
import json
from difflib import SequenceMatcher
from typing import Any, Sequence

from aitel import golden_datasets
from aitel.db import audit_in, connection, rows

SUGGESTED_CASES_PER_DIMENSION = 30


def create_design(
    name: str,
    objective: str,
    dataset_version_id: int,
    target_dimensions: Sequence[str],
    minimum_cases_per_dimension: int,
    contamination_review: str,
    actor: str,
    *,
    selection_method: str = "frozen approved dataset version",
) -> int:
    if any(not isinstance(value, str) or not value.strip() for value in (name, objective, contamination_review, actor)):
        raise ValueError("Design name, objective, contamination review, and author are required.")
    if len(name) > 200 or not isinstance(selection_method, str) or len(selection_method) > 200:
        raise ValueError("Design name and selection method must be under 200 characters.")
    if not isinstance(target_dimensions, Sequence) or isinstance(target_dimensions, (str, bytes)):
        raise ValueError("Target dimensions must be a list of labels.")
    dimensions = sorted({value.strip() for value in target_dimensions if isinstance(value, str) and value.strip()})
    if not dimensions or len(dimensions) > 30 or any(len(value) > 120 for value in dimensions):
        raise ValueError("Provide 1 to 30 short, distinct target dimensions.")
    if not isinstance(minimum_cases_per_dimension, int) or isinstance(minimum_cases_per_dimension, bool) or not 1 <= minimum_cases_per_dimension <= 10000:
        raise ValueError("Minimum cases per dimension must be between 1 and 10,000.")
    if len(contamination_review.strip()) < 20:
        raise ValueError("Document contamination and leakage controls in at least 20 characters.")
    version = rows(
        """SELECT v.status,p.provenance_type FROM golden_dataset_versions v
           LEFT JOIN benchmark_profiles p ON p.version_id=v.id WHERE v.id=?""",
        (dataset_version_id,),
    )
    if not version or version[0]["status"] != "approved" or version[0]["provenance_type"] in {None, "synthetic_demo"}:
        raise ValueError("Benchmark designs require an approved, non-demo dataset version.")
    design = {
        "target_dimensions": dimensions,
        "minimum_cases_per_dimension": minimum_cases_per_dimension,
        "contamination_review": contamination_review.strip(),
        "selection_method": selection_method.strip(),
        "sample_unit": "case",
        "inference_minimum_cases": 10,
        "recommended_cases_per_dimension": SUGGESTED_CASES_PER_DIMENSION,
    }
    with connection() as conn:
        current = int(conn.execute("SELECT COALESCE(MAX(version_number),0) FROM benchmark_designs WHERE name=?",
                                   (name.strip(),)).fetchone()[0])
        cursor = conn.execute(
            """INSERT INTO benchmark_designs
               (name,version_number,objective,dataset_version_id,design_json,created_by)
               VALUES(?,?,?,?,?,?)""",
            (name.strip(), current + 1, objective.strip(), dataset_version_id,
             json.dumps(design, ensure_ascii=False, sort_keys=True), actor.strip()),
        )
        design_id = int(cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "benchmark_design", design_id,
                 {"version_number": current + 1, "dataset_version_id": dataset_version_id,
                  "target_dimensions": dimensions})
        return design_id


def designs() -> list[dict[str, Any]]:
    return rows(
        """SELECT b.*,d.name AS dataset_name,v.version_number AS dataset_version
           FROM benchmark_designs b LEFT JOIN golden_dataset_versions v ON v.id=b.dataset_version_id
           LEFT JOIN golden_datasets d ON d.id=v.dataset_id ORDER BY b.id DESC"""
    )


def validate_design(design_id: int) -> dict[str, Any]:
    found = rows("SELECT * FROM benchmark_designs WHERE id=?", (design_id,))
    if not found:
        raise ValueError("Benchmark design was not found.")
    design = found[0]
    spec = json.loads(design["design_json"])
    version = golden_datasets.version_detail(design["dataset_version_id"]) if design["dataset_version_id"] else None
    errors: list[str] = []
    warnings: list[str] = []
    if not version or version["status"] != "approved":
        errors.append("The linked immutable dataset version is missing or not approved.")
        cases: list[dict[str, Any]] = []
    else:
        cases = version["examples"]
        profile = rows("SELECT provenance_type FROM benchmark_profiles WHERE version_id=?",
                       (design["dataset_version_id"],))
        if not profile or profile[0]["provenance_type"] == "synthetic_demo":
            errors.append("A non-demo benchmark profile is required for this design.")
    if not spec.get("contamination_review") or len(spec["contamination_review"]) < 20:
        errors.append("Contamination and leakage controls need a documented review.")
    case_hashes: dict[str, int] = {}
    coverage = {dimension: 0 for dimension in spec["target_dimensions"]}
    for case in cases:
        digest = hashlib.sha256(" ".join(case["input_text"].casefold().split()).encode("utf-8")).hexdigest()
        case_hashes[digest] = case_hashes.get(digest, 0) + 1
        metadata = case.get("benchmark_metadata") or {}
        tags = {str(tag).casefold() for tag in metadata.get("tags", [])}
        tags.add(str(metadata.get("category", "")).casefold())
        for dimension in spec["target_dimensions"]:
            if dimension.casefold() in tags:
                coverage[dimension] += 1
    duplicate_count = sum(count - 1 for count in case_hashes.values() if count > 1)
    normalized_prompts = [
        " ".join(str(case["input_text"]).casefold().split())
        for case in cases
    ]
    near_duplicate_pairs = sum(
        1
        for index, left in enumerate(normalized_prompts)
        for right in normalized_prompts[index + 1:]
        if left != right and SequenceMatcher(None, left, right).ratio() >= 0.95
    )
    duplicate_count += near_duplicate_pairs
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate or near-identical prompts were found within the selected version.")
    minimum = spec["minimum_cases_per_dimension"]
    missing_dimensions = [dimension for dimension, count in coverage.items() if count < minimum]
    if missing_dimensions:
        errors.append("Insufficient tagged cases for: " + ", ".join(missing_dimensions) + ".")
    if any(0 < count < SUGGESTED_CASES_PER_DIMENSION for count in coverage.values()):
        warnings.append(f"Fewer than {SUGGESTED_CASES_PER_DIMENSION} cases cover one or more dimensions; significance and subgroup estimates may be unstable.")
    if cases and len(cases) < 10:
        warnings.append("Fewer than 10 total cases are available; statistical inference is not supported.")
    return {
        "design_id": design_id, "valid": not errors, "errors": errors, "warnings": warnings,
        "case_count": len(cases), "dimension_coverage": coverage, "duplicate_prompt_count": duplicate_count,
        "specification": spec,
    }


def approve_design(design_id: int, actor: str) -> None:
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("Approver label is required.")
    report = validate_design(design_id)
    if not report["valid"]:
        raise ValueError("Design cannot be approved: " + " ".join(report["errors"]))
    with connection() as conn:
        cursor = conn.execute(
            "UPDATE benchmark_designs SET status='approved',approved_by=? WHERE id=? AND status='draft'",
            (actor.strip(), design_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("Only a draft benchmark design can be approved.")
        audit_in(conn, actor.strip(), "approved", "benchmark_design", design_id,
                 {"case_count": report["case_count"], "dimension_coverage": report["dimension_coverage"]})
