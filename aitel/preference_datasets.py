"""Versioned, traceable human preference datasets and leakage-safe exports."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import unicodedata
from typing import Any

from aitel import csv_safety
from aitel.db import audit_in, connection, rows

PROVENANCE_TYPES = {"human_review", "legacy_import", "external_dataset", "synthetic_demo"}
SPLITS = {"train", "validation", "test"}


def _normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def _hash(value: str) -> str:
    return hashlib.sha256(_normalized(value).encode("utf-8")).hexdigest()


def _pair_hash(prompt: str, response_a: str, response_b: str) -> str:
    ordered = sorted((_hash(response_a), _hash(response_b)))
    return hashlib.sha256(f"{_hash(prompt)}:{ordered[0]}:{ordered[1]}".encode("ascii")).hexdigest()


def normalized_choice(record: dict[str, Any]) -> str:
    choice = record["preferred_response"]
    if choice == "A":
        return _hash(record["response_a"])
    if choice == "B":
        return _hash(record["response_b"])
    return choice


def response_pair_key(record: dict[str, Any]) -> tuple[str, str]:
    return tuple(sorted((_hash(record["response_a"]), _hash(record["response_b"]))))


def create_dataset(name: str, description: str, actor: str) -> tuple[int, int]:
    if any(not isinstance(value, str) or not value.strip() for value in (name, actor)):
        raise ValueError("Dataset name and curator label are required.")
    if not isinstance(description, str) or len(description) > 4000:
        raise ValueError("Dataset description must be under 4,000 characters.")
    with connection() as conn:
        cursor = conn.execute(
            "INSERT INTO preference_datasets(name,description,created_by) VALUES(?,?,?)",
            (name.strip(), description.strip(), actor.strip()),
        )
        dataset_id = int(cursor.lastrowid)
        version_cursor = conn.execute(
            """INSERT INTO preference_dataset_versions(dataset_id,version_number,created_by)
               VALUES(?,1,?)""",
            (dataset_id, actor.strip()),
        )
        version_id = int(version_cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "preference_dataset", dataset_id, {"version_id": version_id})
        return dataset_id, version_id


def create_version(dataset_id: int, actor: str) -> int:
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("Curator label is required.")
    with connection() as conn:
        dataset = conn.execute("SELECT id FROM preference_datasets WHERE id=?", (dataset_id,)).fetchone()
        if not dataset:
            raise ValueError("Preference dataset was not found.")
        previous = conn.execute(
            "SELECT * FROM preference_dataset_versions WHERE dataset_id=? ORDER BY version_number DESC LIMIT 1",
            (dataset_id,),
        ).fetchone()
        version_number = int(previous["version_number"]) + 1
        cursor = conn.execute(
            """INSERT INTO preference_dataset_versions(dataset_id,version_number,created_by)
               VALUES(?,?,?)""",
            (dataset_id, version_number, actor.strip()),
        )
        version_id = int(cursor.lastrowid)
        if previous:
            conn.execute(
                """INSERT INTO preference_records
                   (version_id,prompt,response_a,response_b,preferred_response,model_a,model_b,reviewer,
                    confidence,rationale,category,provenance_type,provenance_details,qa_status,prompt_hash,
                    pair_hash,split,source_preference_id)
                   SELECT ?,prompt,response_a,response_b,preferred_response,model_a,model_b,reviewer,
                    confidence,rationale,category,provenance_type,provenance_details,qa_status,prompt_hash,
                    pair_hash,split,source_preference_id FROM preference_records WHERE version_id=?""",
                (version_id, previous["id"]),
            )
        audit_in(conn, actor.strip(), "created", "preference_dataset_version", version_id,
                 {"dataset_id": dataset_id, "version_number": version_number,
                  "cloned_from": int(previous["id"]) if previous else None})
        return version_id


def add_record(
    version_id: int,
    prompt: str,
    response_a: str,
    response_b: str,
    preferred_response: str,
    reviewer: str,
    provenance_type: str,
    provenance_details: str,
    *,
    model_a: str = "",
    model_b: str = "",
    confidence: float | None = None,
    rationale: str = "",
    category: str = "",
    source_preference_id: int | None = None,
) -> int:
    text_values = (prompt, response_a, response_b, reviewer, provenance_details)
    if any(not isinstance(value, str) or not value.strip() for value in text_values):
        raise ValueError("Prompt, both responses, reviewer, and provenance details are required.")
    if _hash(response_a) == _hash(response_b):
        raise ValueError("A preference pair must contain two distinct responses.")
    if preferred_response not in {"A", "B", "Tie", "Neither"}:
        raise ValueError("Preference must be A, B, Tie, or Neither.")
    if provenance_type not in PROVENANCE_TYPES:
        raise ValueError("Choose a supported preference provenance type.")
    if any(len(value) > limit for value, limit in ((prompt, 20000), (response_a, 50000), (response_b, 50000),
                                                  (provenance_details, 4000), (rationale, 4000))):
        raise ValueError("Preference text exceeds the supported field size.")
    if confidence is not None and (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1):
        raise ValueError("Confidence must be a number between zero and one.")
    for model in (model_a, model_b):
        if not isinstance(model, str) or len(model) > 200:
            raise ValueError("Model identifiers must be text under 200 characters.")
    if not isinstance(category, str) or len(category) > 160 or not isinstance(rationale, str):
        raise ValueError("Category or rationale is invalid.")
    prompt_hash = _hash(prompt)
    pair_hash = _pair_hash(prompt, response_a, response_b)
    with connection() as conn:
        version = conn.execute(
            "SELECT status FROM preference_dataset_versions WHERE id=?", (version_id,)
        ).fetchone()
        if not version or version["status"] != "draft":
            raise ValueError("Preferences can only be added to an existing draft dataset version.")
        if source_preference_id is not None and not conn.execute(
            "SELECT 1 FROM preferences WHERE id=?", (source_preference_id,)
        ).fetchone():
            raise ValueError("The linked legacy preference record was not found.")
        cursor = conn.execute(
            """INSERT INTO preference_records
               (version_id,prompt,response_a,response_b,preferred_response,model_a,model_b,reviewer,
                confidence,rationale,category,provenance_type,provenance_details,prompt_hash,pair_hash,
                source_preference_id)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (version_id, prompt.strip(), response_a.strip(), response_b.strip(), preferred_response,
             model_a.strip(), model_b.strip(), reviewer.strip(), confidence, rationale.strip(),
             category.strip(), provenance_type, provenance_details.strip(), prompt_hash, pair_hash,
             source_preference_id),
        )
        record_id = int(cursor.lastrowid)
        audit_in(conn, reviewer.strip(), "created", "preference_record", record_id,
                 {"version_id": version_id, "provenance_type": provenance_type, "pair_hash": pair_hash})
        return record_id


def records(version_id: int) -> list[dict[str, Any]]:
    return rows("SELECT * FROM preference_records WHERE version_id=? ORDER BY id", (version_id,))


def datasets() -> list[dict[str, Any]]:
    return rows(
        """SELECT d.id AS dataset_id,d.name,d.description,d.created_by,
           v.id AS version_id,v.version_number,v.status,v.created_at,
           (SELECT COUNT(*) FROM preference_records r WHERE r.version_id=v.id) AS record_count
           FROM preference_datasets d
           JOIN preference_dataset_versions v ON v.dataset_id=d.id
           AND v.version_number=(SELECT MAX(v2.version_number) FROM preference_dataset_versions v2 WHERE v2.dataset_id=d.id)
           ORDER BY d.id DESC"""
    )


def review_record(version_id: int, record_id: int, status: str, actor: str) -> None:
    if status not in {"pending", "approved", "rejected"} or not isinstance(actor, str) or not actor.strip():
        raise ValueError("Choose a valid QA status and reviewer label.")
    with connection() as conn:
        version = conn.execute("SELECT status FROM preference_dataset_versions WHERE id=?", (version_id,)).fetchone()
        if not version or version["status"] != "draft":
            raise ValueError("Only records in a draft version can be reviewed.")
        record = conn.execute(
            "SELECT reviewer FROM preference_records WHERE id=? AND version_id=?", (record_id, version_id)
        ).fetchone()
        if not record:
            raise ValueError("Preference record was not found in this dataset version.")
        if record["reviewer"].strip().casefold() == actor.strip().casefold():
            raise ValueError("The preference author cannot independently QA-review the same record.")
        cursor = conn.execute("UPDATE preference_records SET qa_status=? WHERE id=? AND version_id=?",
                              (status, record_id, version_id))
        if cursor.rowcount != 1:
            raise ValueError("Preference record was not found in this dataset version.")
        audit_in(conn, actor.strip(), "updated", "preference_record_qa", record_id,
                 {"version_id": version_id, "qa_status": status})


def assign_splits(
    version_id: int,
    actor: str,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 for value in ratios):
        raise ValueError("Train, validation, and test ratios must all be positive.")
    if abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("Split ratios must sum to 1.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not isinstance(actor, str) or not actor.strip():
        raise ValueError("An integer seed and curator label are required.")
    with connection() as conn:
        version = conn.execute("SELECT status FROM preference_dataset_versions WHERE id=?", (version_id,)).fetchone()
        if not version or version["status"] != "draft":
            raise ValueError("Splits can only be assigned to a draft dataset version.")
        prompt_groups: dict[str, list[int]] = {}
        for record in conn.execute(
            "SELECT id,prompt_hash FROM preference_records WHERE version_id=? ORDER BY id", (version_id,)
        ):
            prompt_groups.setdefault(record["prompt_hash"], []).append(record["id"])
        if len(prompt_groups) < 3:
            raise ValueError("At least three distinct prompts are required to create non-empty train, validation, and test splits.")
        group_keys = list(prompt_groups)
        random.Random(seed).shuffle(group_keys)
        group_count = len(group_keys)
        train_count = max(1, round(group_count * train_ratio))
        validation_count = max(1, round(group_count * validation_ratio))
        if train_count + validation_count >= group_count:
            train_count = max(1, group_count - 2)
            validation_count = 1
        assignments: dict[str, str] = {}
        for index, key in enumerate(group_keys):
            assignments[key] = "train" if index < train_count else "validation" if index < train_count + validation_count else "test"
        counts = {split: 0 for split in SPLITS}
        for prompt_hash, ids in prompt_groups.items():
            split = assignments[prompt_hash]
            conn.executemany("UPDATE preference_records SET split=? WHERE id=?", [(split, record_id) for record_id in ids])
            counts[split] += len(ids)
        conn.execute(
            "UPDATE preference_dataset_versions SET split_seed=?,split_ratios_json=? WHERE id=?",
            (seed, json.dumps({"train": train_ratio, "validation": validation_ratio, "test": test_ratio}, sort_keys=True), version_id),
        )
        audit_in(conn, actor.strip(), "assigned", "preference_dataset_splits", version_id,
                 {"seed": seed, "ratios": dict(zip(("train", "validation", "test"), ratios)),
                  "prompt_group_count": group_count})
        return counts


def validate_version(version_id: int) -> dict[str, Any]:
    versions = rows(
        """SELECT v.*,d.name FROM preference_dataset_versions v
           JOIN preference_datasets d ON d.id=v.dataset_id WHERE v.id=?""",
        (version_id,),
    )
    if not versions:
        raise ValueError("Preference dataset version was not found.")
    items = records(version_id)
    errors: list[str] = []
    warnings: list[str] = []
    if not items:
        errors.append("The preference dataset version has no records.")
    if any(not item["provenance_details"].strip() for item in items):
        errors.append("Every record needs traceable provenance details.")
    if any(item["provenance_type"] == "synthetic_demo" for item in items):
        errors.append("Synthetic demo preferences cannot be approved as training or evaluation data.")
    if any(item["qa_status"] != "approved" for item in items):
        errors.append("Every record must pass an explicit human QA review before approval.")
    prompt_splits: dict[str, set[str]] = {}
    pair_labels: dict[str, set[str]] = {}
    for item in items:
        if item["split"]:
            prompt_splits.setdefault(item["prompt_hash"], set()).add(item["split"])
        pair_labels.setdefault(item["pair_hash"], set()).add(item["preferred_response"])
    if any(len(splits) > 1 for splits in prompt_splits.values()):
        errors.append("Prompt leakage detected: records sharing a prompt occur in multiple splits.")
    if any(len(labels) > 1 for labels in pair_labels.values()):
        warnings.append("Some repeated response pairs have conflicting preference labels; inspect inter-rater agreement.")
    split_counts = {split: sum(item["split"] == split for item in items) for split in SPLITS}
    split_prompt_counts = {split: len({item["prompt_hash"] for item in items if item["split"] == split}) for split in SPLITS}
    training_ready = all(split_prompt_counts[split] > 0 for split in SPLITS) and not errors
    if not training_ready:
        warnings.append("DPO preparation requires QA-approved train, validation, and test examples with disjoint prompt groups.")
    category_counts: dict[str, int] = {}
    for item in items:
        key = item["category"] or "Uncategorized"
        category_counts[key] = category_counts.get(key, 0) + 1
    return {
        "version": versions[0], "record_count": len(items), "split_counts": split_counts,
        "distinct_prompts_by_split": split_prompt_counts, "category_counts": category_counts,
        "errors": errors, "warnings": warnings, "training_ready": training_ready,
        "valid": not errors,
    }


def approve_version(version_id: int, actor: str) -> None:
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("Approver label is required.")
    validation = validate_version(version_id)
    if validation["errors"]:
        raise ValueError("Dataset version cannot be approved: " + " ".join(validation["errors"]))
    with connection() as conn:
        cursor = conn.execute(
            "UPDATE preference_dataset_versions SET status='approved',approved_by=? WHERE id=? AND status='draft'",
            (actor.strip(), version_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("Only a draft dataset version can be approved.")
        audit_in(conn, actor.strip(), "approved", "preference_dataset_version", version_id,
                 {"record_count": validation["record_count"], "training_ready": validation["training_ready"]})


def import_legacy_preferences(version_id: int, actor: str) -> int:
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("Importer attribution label is required.")
    with connection() as conn:
        version = conn.execute("SELECT status FROM preference_dataset_versions WHERE id=?", (version_id,)).fetchone()
        if not version or version["status"] != "draft":
            raise ValueError("Legacy records can only be imported into a draft preference dataset version.")
        legacy = conn.execute("SELECT * FROM preferences ORDER BY id").fetchall()
        existing = {
            (item["pair_hash"], item["reviewer"].strip().casefold())
            for item in conn.execute("SELECT pair_hash,reviewer FROM preference_records WHERE version_id=?", (version_id,))
        }
        imported = 0
        skipped_duplicates = 0
        for item in legacy:
            if any(not item[key].strip() for key in ("prompt", "response_a", "response_b", "reviewer")):
                raise ValueError(f"Legacy preference record #{item['id']} has missing required text and was not imported.")
            if _hash(item["response_a"]) == _hash(item["response_b"]):
                raise ValueError(f"Legacy preference record #{item['id']} contains duplicate responses and was not imported.")
            pair_hash = _pair_hash(item["prompt"], item["response_a"], item["response_b"])
            reviewer_key = item["reviewer"].strip().casefold()
            if (pair_hash, reviewer_key) in existing:
                skipped_duplicates += 1
                continue
            cursor = conn.execute(
                """INSERT INTO preference_records
                   (version_id,prompt,response_a,response_b,preferred_response,reviewer,rationale,
                    provenance_type,provenance_details,qa_status,prompt_hash,pair_hash,source_preference_id)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (version_id, item["prompt"], item["response_a"], item["response_b"], item["winner"],
                 item["reviewer"].strip(), item["rationale"], "legacy_import",
                 f"Legacy preference record #{item['id']}; not independently adjudicated.",
                 "pending", _hash(item["prompt"]), pair_hash, item["id"]),
            )
            record_id = int(cursor.lastrowid)
            audit_in(conn, item["reviewer"].strip(), "imported", "preference_record", record_id,
                     {"version_id": version_id, "source_preference_id": item["id"]})
            existing.add((pair_hash, reviewer_key))
            imported += 1
        audit_in(conn, actor.strip(), "imported", "legacy_preferences", version_id,
                 {"imported_count": imported, "skipped_duplicate_count": skipped_duplicates, "source": "preferences"})
    return imported


def dpo_records(version_id: int, split: str) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError("Choose train, validation, or test.")
    with connection() as conn:
        version = conn.execute("SELECT status FROM preference_dataset_versions WHERE id=?", (version_id,)).fetchone()
        if not version or version["status"] != "approved":
            raise ValueError("DPO preparation requires an approved preference dataset version.")
        return [dict(row) for row in conn.execute(
            """SELECT * FROM preference_records WHERE version_id=? AND split=? AND qa_status='approved'
               AND provenance_type!='synthetic_demo' AND preferred_response IN ('A','B') ORDER BY id""",
            (version_id, split),
        )]


def export_jsonl(version_id: int) -> str:
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in records(version_id))


def export_csv(version_id: int) -> str:
    items = records(version_id)
    output = io.StringIO()
    fields = list(items[0]) if items else ["id", "prompt", "response_a", "response_b", "preferred_response", "reviewer", "provenance_type"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in items:
        writer.writerow(csv_safety.safe_csv_row(item))
    return output.getvalue()
