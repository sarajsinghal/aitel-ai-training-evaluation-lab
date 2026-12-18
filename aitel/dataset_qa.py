"""CSV/JSONL dataset import/export, management, and deterministic Hindi-English QA engine."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aitel import language_studio, quality_studio, taxonomy
from aitel.csv_safety import safe_csv_row
from aitel.db import audit_in, connection, rows

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "English",
    "Hindi",
    "Hinglish",
    "Hindi-English mixed",
    "Hindi to English",
    "English to Hindi",
    "Hindi-English mixed-language",
    "Other",
)
_LANG_LOOKUP: dict[str, str] = {lang.casefold(): lang for lang in SUPPORTED_LANGUAGES}

IMPORTABLE_FIELDS: tuple[str, ...] = (
    "example_key",
    "input_text",
    "task_type",
    "language",
    "annotator",
    "primary_label",
    "labels",
    "notes",
    "evidence",
    "error_categories",
    "guideline_id",
    "source_text",
    "candidate_text",
    "corrected_text",
    "direction",
    "style",
    "severity",
    "rationale",
)

_FIELD_SYNONYMS: dict[str, tuple[str, ...]] = {
    "example_key": ("example_key", "id", "record_id", "item_id", "key"),
    "input_text": ("input_text", "text", "input", "prompt", "utterance", "sentence", "content"),
    "task_type": ("task_type", "task", "annotation_type"),
    "language": ("language", "lang", "variety", "language_variety"),
    "annotator": ("annotator", "reviewer", "evaluator", "annotator_id"),
    "primary_label": ("primary_label", "label", "gold_label", "category", "annotation"),
    "labels": ("labels", "labels_json", "structured_labels"),
    "notes": ("notes", "comment", "comments"),
    "evidence": ("evidence", "rationale_evidence", "justification"),
    "error_categories": ("error_categories", "errors", "error_tags", "issues"),
    "guideline_id": ("guideline_id",),
    "source_text": ("source_text", "source", "original_text"),
    "candidate_text": ("candidate_text", "candidate", "translation", "transcript", "target_text"),
    "corrected_text": ("corrected_text", "correction", "preferred_translation"),
    "direction": ("direction", "translation_direction"),
    "style": ("style", "register"),
    "severity": ("severity",),
    "rationale": ("rationale",),
}

_ALLOWED_CONTROL_CHARS = {"\n", "\r", "\t"}
_ZW_JOINERS = {"\u200c", "\u200d"}
_PLACEHOLDER_RE = re.compile(r"(?:\?\?\?+|\[UNK\]|<UNK>|TODO_FIX|TBD_TRANSLATION)", re.IGNORECASE)
_REPEATED_WORD_RE = re.compile(r"\b([^\W\d_]{2,})\s+\1\b", re.IGNORECASE | re.UNICODE)


def _json_load(value: Any, default: Any) -> Any:
    try:
        return json.loads(value) if isinstance(value, str) else default
    except (TypeError, ValueError):
        return default


def normalize_language(raw: str | None) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _LANG_LOOKUP.get(raw.strip().casefold())


# Bounded limits for an 8 GB RAM host when `.streamlit/config.toml` allows 200 MB Video Lab uploads.
MAX_DATASET_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB UTF-8 CSV/JSONL ceiling
MAX_DATASET_ROWS = 25_000  # 25,000 parsed records ceiling per import


def decode_uploaded_bytes(raw: bytes | str) -> tuple[str, str, str]:
    """Decode UTF-8 or UTF-8-with-BOM content with explicit size checks and return (text, encoding, sha256)."""
    if isinstance(raw, str):
        if "\x00" in raw:
            raise ValueError("Uploaded file contains binary NUL bytes and cannot be parsed as UTF-8 text.")
        data_bytes = raw.encode("utf-8")
        if len(data_bytes) > MAX_DATASET_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded dataset exceeds the {MAX_DATASET_UPLOAD_BYTES // (1024 * 1024)} MB safety limit for CSV/JSONL parsing."
            )
        encoding = "utf-8-sig" if raw.startswith("\ufeff") else "utf-8"
        text = raw.lstrip("\ufeff")
    elif isinstance(raw, (bytes, bytearray)):
        data_bytes = bytes(raw)
        if len(data_bytes) > MAX_DATASET_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded dataset exceeds the {MAX_DATASET_UPLOAD_BYTES // (1024 * 1024)} MB safety limit for CSV/JSONL parsing."
            )
        if b"\x00" in data_bytes:
            raise ValueError("Uploaded file contains binary NUL bytes and cannot be parsed as UTF-8 text.")
        if data_bytes.startswith(b"\xef\xbb\xbf"):
            encoding = "utf-8-sig"
            try:
                text = data_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"File is not valid UTF-8 with BOM: {exc}") from None
        else:
            encoding = "utf-8"
            try:
                text = data_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"File must be UTF-8 encoded (or UTF-8 with BOM): {exc}") from None
    else:
        raise ValueError("Uploaded file content must be bytes or text.")
    if not text.strip():
        raise ValueError("Uploaded file is empty.")
    sha256 = hashlib.sha256(data_bytes).hexdigest()
    return text, encoding, sha256


def parse_dataset_bytes(
    raw: bytes | str,
    filename: str,
    file_format: str | None = None,
) -> dict[str, Any]:
    """Parse CSV or JSONL preserving row numbers and reporting malformed structures without dropping rows."""
    safe_name = Path(filename or "").name
    ext = (file_format or Path(safe_name).suffix.lstrip(".")).strip().lower()
    if ext not in {"csv", "jsonl"}:
        raise ValueError("Supported upload formats are CSV (.csv) and JSONL (.jsonl).")
    text, encoding, sha256 = decode_uploaded_bytes(raw)

    parsed_rows: list[dict[str, Any]] = []
    headers: list[str] = []
    header_set: set[str] = set()

    if ext == "csv":
        stream = io.StringIO(text, newline="")
        reader = csv.DictReader(stream)
        if not reader.fieldnames or all(not (h or "").strip() for h in reader.fieldnames):
            raise ValueError("CSV file must include a non-empty header row.")
        headers = [str(h).strip() for h in reader.fieldnames]
        header_set = set(headers)
        if len(header_set) != len(headers):
            raise ValueError("CSV file contains duplicate column headers.")
        for idx, raw_row in enumerate(reader, start=2):
            row_errors: list[dict[str, str]] = []
            extra = raw_row.pop(None, None)
            cleaned_row = {str(k).strip(): ("" if v is None else str(v)) for k, v in raw_row.items() if k is not None}
            if extra is not None:
                row_errors.append(
                    {
                        "field": "__structure__",
                        "rule_code": "csv_column_mismatch",
                        "message": f"Row {idx} has extra unmapped columns: {extra!r}",
                    }
                )
            missing_cols = [h for h in headers if h not in raw_row]
            if missing_cols:
                row_errors.append(
                    {
                        "field": "__structure__",
                        "rule_code": "csv_missing_columns",
                        "message": f"Row {idx} is missing expected CSV column(s): {', '.join(missing_cols)}",
                    }
                )
            if all(not v.strip() for v in cleaned_row.values()) and not row_errors:
                continue
            if len(parsed_rows) >= MAX_DATASET_ROWS:
                raise ValueError(
                    f"Uploaded CSV exceeds the {MAX_DATASET_ROWS:,}-row safety limit per import; split into smaller batches."
                )
            parsed_rows.append({"row_number": idx, "raw": cleaned_row, "parse_errors": row_errors})
    else:
        for idx, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            row_errors = []
            cleaned_row: dict[str, Any] = {}
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    row_errors.append(
                        {
                            "field": "__structure__",
                            "rule_code": "jsonl_non_object",
                            "message": f"Line {idx} must be a JSON object, got {type(obj).__name__}.",
                        }
                    )
                else:
                    cleaned_row = {str(k).strip(): v for k, v in obj.items() if str(k).strip()}
                    for k in cleaned_row:
                        if k not in header_set:
                            headers.append(k)
                            header_set.add(k)
            except json.JSONDecodeError as exc:
                row_errors.append(
                    {
                        "field": "__structure__",
                        "rule_code": "malformed_jsonl",
                        "message": f"Line {idx} is malformed JSON: {exc.msg} (pos {exc.pos}).",
                    }
                )
            if len(parsed_rows) >= MAX_DATASET_ROWS:
                raise ValueError(
                    f"Uploaded JSONL exceeds the {MAX_DATASET_ROWS:,}-row safety limit per import; split into smaller batches."
                )
            parsed_rows.append({"row_number": idx, "raw": cleaned_row, "parse_errors": row_errors})

    if not parsed_rows:
        raise ValueError("Uploaded file contains no data rows.")

    return {
        "file_format": ext,
        "encoding": encoding,
        "file_sha256": sha256,
        "headers": headers,
        "rows": parsed_rows,
    }


def suggest_column_mapping(headers: list[str]) -> dict[str, str]:
    """Suggest AITEL field -> uploaded column mappings without inventing non-existent columns."""
    by_lower = {h.strip().casefold(): h for h in headers if h.strip()}
    mapping: dict[str, str] = {}
    for target, candidates in _FIELD_SYNONYMS.items():
        for alias in candidates:
            if alias in by_lower:
                mapping[target] = by_lower[alias]
                break
    return mapping


def inspect_script_profile(text: str) -> dict[str, Any]:
    """Inspect Unicode script composition and structural anomalies without claiming language ID."""
    if not isinstance(text, str):
        text = ""
    devanagari = 0
    latin = 0
    digits = 0
    unexpected_chars: list[str] = []
    isolated_combining = 0
    prev_was_base = False

    for ch in text:
        code = ord(ch)
        cat = unicodedata.category(ch)
        if 0x0900 <= code <= 0x097F:
            if cat.startswith("M"):
                if not prev_was_base:
                    isolated_combining += 1
                prev_was_base = False
            else:
                devanagari += 1
                prev_was_base = True
        elif cat.startswith("L") and (("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= code <= 0x024F)):
            latin += 1
            prev_was_base = True
        elif cat.startswith("N"):
            digits += 1
            prev_was_base = True
        else:
            prev_was_base = False
            if ch == "\ufffd" or (cat in {"Cc", "Co", "Cs"} and ch not in _ALLOWED_CONTROL_CHARS):
                unexpected_chars.append(f"U+{code:04X}")
            elif cat == "Cf" and ch not in _ZW_JOINERS:
                unexpected_chars.append(f"U+{code:04X}")

    if devanagari and latin:
        script_profile = "mixed_devanagari_latin"
    elif devanagari:
        script_profile = "devanagari_script"
    elif latin:
        script_profile = "latin_script"
    else:
        script_profile = "non_lexical_or_empty"

    lines = text.splitlines()
    empty_segments = [i + 1 for i, ln in enumerate(lines) if len(lines) > 1 and not ln.strip()]
    repeated_words = sorted({m.group(0) for m in _REPEATED_WORD_RE.finditer(text)})
    repeated_lines = [ln.strip() for ln, cnt in Counter(l.strip() for l in lines if l.strip()).items() if cnt > 1]
    placeholders = sorted({m.group(0) for m in _PLACEHOLDER_RE.finditer(text)})
    unbalanced_brackets = any(text.count(o) != text.count(c) for o, c in (("(", ")"), ("[", "]"), ("{", "}")))

    return {
        "script_profile": script_profile,
        "script_is_not_language": True,
        "devanagari_chars": devanagari,
        "latin_chars": latin,
        "digit_chars": digits,
        "unexpected_chars": sorted(set(unexpected_chars)),
        "isolated_combining_marks": isolated_combining,
        "empty_segments": empty_segments,
        "repeated_words": repeated_words,
        "repeated_lines": repeated_lines,
        "placeholders": placeholders,
        "unbalanced_brackets": unbalanced_brackets,
    }


def _parse_labels_field(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    if value is None or value == "":
        return {}, None
    if isinstance(value, dict):
        if len(value) > 100:
            return None, "Structured labels object may contain at most 100 fields."
        return value, None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}, None
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON in labels column: {exc.msg}."
        if not isinstance(obj, dict):
            return None, "Structured labels must be a JSON object."
        if len(obj) > 100:
            return None, "Structured labels object may contain at most 100 fields."
        return obj, None
    return None, "Structured labels must be a JSON object or JSON string."


def _parse_error_categories_field(value: Any) -> tuple[list[str], list[str]]:
    if value is None or value == "":
        return [], []
    if isinstance(value, list):
        items = [str(x).strip() for x in value if str(x).strip()]
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return [], []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    items = [str(x).strip() for x in parsed if str(x).strip()]
                else:
                    return [], [f"Unsupported error_categories value: {text!r}"]
            except json.JSONDecodeError:
                return [], [f"Malformed JSON array in error_categories: {text!r}"]
        else:
            items = [part.strip() for part in re.split(r"[;|,]", text) if part.strip()]
    else:
        return [], [f"Unsupported error_categories value type: {type(value).__name__}"]

    valid: list[str] = []
    invalid: list[str] = []
    for tag in items:
        if tag in quality_studio.ERROR_CATEGORIES or taxonomy.is_supported_error_category(tag):
            valid.append(tag)
        else:
            invalid.append(tag)
    return valid, invalid


def preview_import(
    raw: bytes | str,
    filename: str,
    *,
    default_task_type: str = "Hindi-English code-switching",
    default_language: str = "Hinglish",
    dataset_id: int | None = None,
    guideline_id: int | None = None,
    column_mapping: dict[str, str] | None = None,
    file_format: str | None = None,
) -> dict[str, Any]:
    """Parse and validate every row of a CSV/JSONL upload without mutating the database."""
    if default_task_type not in quality_studio.TASK_TYPES:
        raise ValueError("Choose a supported default annotation task type.")
    norm_default_lang = normalize_language(default_language)
    if not norm_default_lang:
        raise ValueError("Choose a supported default language classification.")

    parsed = parse_dataset_bytes(raw, filename, file_format=file_format)
    suggested = suggest_column_mapping(parsed["headers"])
    applied = {**suggested, **(column_mapping or {})}
    # Ignore empty/unmapped selections cleanly.
    applied = {k: v for k, v in applied.items() if k in IMPORTABLE_FIELDS and isinstance(v, str) and v.strip()}

    existing_keys: set[str] = set()
    existing_tuples: set[tuple[str, str, str]] = set()
    already_imported_file = False
    ds_guideline_id = guideline_id

    if dataset_id is not None:
        ds = rows("SELECT * FROM annotation_datasets WHERE id=?", (dataset_id,))
        if not ds:
            raise ValueError("Target annotation dataset was not found.")
        if ds[0]["is_demo"]:
            raise ValueError("Cannot import user records into a synthetic demo dataset.")
        if ds_guideline_id is None and ds[0]["guideline_id"] is not None:
            ds_guideline_id = int(ds[0]["guideline_id"])
        already_imported_file = bool(
            rows(
                "SELECT 1 FROM dataset_imports WHERE dataset_id=? AND file_sha256=? AND import_status IN ('imported','partial') LIMIT 1",
                (dataset_id, parsed["file_sha256"]),
            )
        )
        for ex in rows("SELECT example_key,input_text,task_type,language FROM quality_examples WHERE dataset_id=?", (dataset_id,)):
            existing_keys.add(ex["example_key"].strip().casefold())
            existing_tuples.add((ex["input_text"].strip().casefold(), ex["task_type"], ex["language"].strip().casefold()))
    else:
        for ex in rows("SELECT example_key FROM quality_examples"):
            existing_keys.add(ex["example_key"].strip().casefold())

    guidelines = {int(g["id"]): g for g in rows("SELECT * FROM annotation_guidelines")}

    seen_keys: set[str] = set()
    seen_tuples: set[tuple[str, str, str]] = set()
    preview_rows: list[dict[str, Any]] = []
    flat_errors: list[dict[str, Any]] = []
    valid_count = 0
    invalid_count = 0
    duplicate_count = 0

    for item in parsed["rows"]:
        rnum = item["row_number"]
        raw_row = item["raw"]
        errors = list(item["parse_errors"])
        warnings: list[dict[str, str]] = []

        def get_val(field: str) -> Any:
            col = applied.get(field)
            return raw_row.get(col) if col else None

        ex_key = str(get_val("example_key") or "").strip()
        raw_input = get_val("input_text")
        src_text = str(get_val("source_text") or "").strip()
        cand_text = str(get_val("candidate_text") or "").strip()
        input_text = str(raw_input or "").strip()
        if not input_text and src_text and cand_text:
            input_text = f"{src_text} -> {cand_text}"

        if not input_text:
            errors.append({"field": "input_text", "rule_code": "missing_required_field", "message": "Missing required input_text (or source_text + candidate_text)."})
        elif len(input_text) > 30000:
            errors.append({"field": "input_text", "rule_code": "max_length_exceeded", "message": "input_text exceeds 30,000 characters."})

        if ex_key and len(ex_key) > 160:
            errors.append({"field": "example_key", "rule_code": "max_length_exceeded", "message": "example_key exceeds 160 characters."})

        raw_tt = str(get_val("task_type") or "").strip()
        task_type = raw_tt or default_task_type
        if task_type not in quality_studio.TASK_TYPES:
            errors.append({"field": "task_type", "rule_code": "invalid_task_type", "message": f"Unsupported task_type {task_type!r}."})

        raw_lang = str(get_val("language") or "").strip()
        language = normalize_language(raw_lang) if raw_lang else norm_default_lang
        if raw_lang and not language:
            errors.append({"field": "language", "rule_code": "invalid_language_identifier", "message": f"Unsupported language identifier {raw_lang!r}."})
        language = language or norm_default_lang

        annotator = " ".join(str(get_val("annotator") or "").strip().split())
        primary_label = str(get_val("primary_label") or "").strip()
        if annotator and not primary_label:
            errors.append({"field": "primary_label", "rule_code": "empty_annotation_label", "message": "primary_label is required when annotator is provided."})
        if primary_label and not annotator:
            warnings.append({"field": "annotator", "rule_code": "missing_annotator", "message": "primary_label supplied without annotator; label will be stored in reference/metadata unless annotator is mapped."})

        labels_obj, labels_err = _parse_labels_field(get_val("labels"))
        if labels_err:
            errors.append({"field": "labels", "rule_code": "invalid_annotation_format", "message": labels_err})

        valid_err_cats, bad_err_cats = _parse_error_categories_field(get_val("error_categories"))
        if bad_err_cats:
            errors.append({"field": "error_categories", "rule_code": "unsupported_error_category", "message": f"Unsupported error categories: {', '.join(bad_err_cats)}."})

        row_gid_raw = get_val("guideline_id")
        row_gid = ds_guideline_id
        if row_gid_raw not in (None, ""):
            try:
                row_gid = int(row_gid_raw)
            except (TypeError, ValueError):
                errors.append({"field": "guideline_id", "rule_code": "invalid_guideline_id", "message": f"Invalid guideline_id {row_gid_raw!r}."})
                row_gid = None

        if row_gid is not None:
            g_row = guidelines.get(row_gid)
            if not g_row:
                errors.append({"field": "guideline_id", "rule_code": "guideline_not_found", "message": f"Guideline #{row_gid} does not exist."})
            elif g_row["task_type"] != task_type:
                errors.append({"field": "guideline_id", "rule_code": "guideline_task_mismatch", "message": f"Guideline #{row_gid} applies to '{g_row['task_type']}', not '{task_type}'."})
            elif primary_label and labels_obj is not None:
                check = quality_studio.validate_annotation_against_guideline(primary_label, labels_obj, g_row)
                if not check["label_in_definitions"]:
                    target_bucket = errors if g_row.get("validation_mode") == "strict" else warnings
                    target_bucket.append({"field": "primary_label", "rule_code": "guideline_label_mismatch", "message": f"Label '{primary_label}' is not in guideline definitions ({', '.join(check['allowed_labels'])})."})
                if check["schema_errors"]:
                    target_bucket = errors if g_row.get("validation_mode") == "strict" else warnings
                    target_bucket.append({"field": "labels", "rule_code": "guideline_schema_mismatch", "message": "; ".join(check["schema_errors"])})

        # Script & Unicode checks (advisory warnings — never misclassify Romanized Hindi as English).
        script_info = inspect_script_profile(input_text)
        if script_info["unexpected_chars"]:
            warnings.append({"field": "input_text", "rule_code": "unexpected_unicode_character", "message": f"Unexpected Unicode codepoints: {', '.join(script_info['unexpected_chars'])}."})
        if script_info["empty_segments"]:
            warnings.append({"field": "input_text", "rule_code": "empty_or_whitespace_segment", "message": f"Empty line segment(s) at line {', '.join(map(str, script_info['empty_segments']))}."})
        if script_info["repeated_words"] or script_info["repeated_lines"] or script_info["placeholders"]:
            warnings.append({"field": "input_text", "rule_code": "repeated_or_malformed_segment", "message": "Detected repeated tokens/lines or placeholder markers; review text quality."})
        if language == "Hindi" and script_info["script_profile"] == "latin_script":
            warnings.append({"field": "language", "rule_code": "script_language_review_needed", "message": "Labeled 'Hindi' with Latin-only script (may be Romanized Hindi/Hinglish or mislabeled English); flagged for human review."})
        elif language == "English" and script_info["devanagari_chars"] > 0:
            warnings.append({"field": "language", "rule_code": "script_language_review_needed", "message": "Labeled 'English' but contains Devanagari characters; flagged for human review."})

        # Duplicate detection (in-file and existing dataset).
        dup_reasons: list[str] = []
        if ex_key:
            key_cf = ex_key.casefold()
            if key_cf in seen_keys or key_cf in existing_keys:
                dup_reasons.append(f"Duplicate example_key '{ex_key}'")
            seen_keys.add(key_cf)
        if input_text:
            tup = (input_text.casefold(), task_type, language.casefold())
            if tup in seen_tuples or tup in existing_tuples:
                dup_reasons.append("Duplicate (input_text, task_type, language) record")
            seen_tuples.add(tup)

        if errors:
            status = "invalid"
            invalid_count += 1
        elif dup_reasons:
            status = "duplicate"
            duplicate_count += 1
            for msg in dup_reasons:
                warnings.append({"field": "input_text", "rule_code": "duplicate_record", "message": msg})
        else:
            status = "valid"
            valid_count += 1

        for err in errors:
            flat_errors.append({"row_number": rnum, **err})

        mapped_cols_used = set(applied.values())
        extra_metadata = {k: v for k, v in raw_row.items() if k not in mapped_cols_used and v not in (None, "")}
        if src_text:
            extra_metadata.setdefault("source_text", src_text)
        if cand_text:
            extra_metadata.setdefault("candidate_text", cand_text)
        for opt_k in ("corrected_text", "direction", "style", "severity", "rationale"):
            ov = get_val(opt_k)
            if ov not in (None, ""):
                extra_metadata.setdefault(opt_k, ov)

        preview_rows.append(
            {
                "row_number": rnum,
                "status": status,
                "raw": raw_row,
                "mapped": {
                    "example_key": ex_key,
                    "input_text": input_text,
                    "task_type": task_type,
                    "language": language,
                    "annotator": annotator,
                    "primary_label": primary_label,
                    "labels": labels_obj if labels_obj is not None else {},
                    "notes": str(get_val("notes") or "").strip(),
                    "evidence": str(get_val("evidence") or "").strip(),
                    "error_categories": valid_err_cats,
                    "guideline_id": row_gid,
                    "item_metadata": extra_metadata,
                },
                "script_profile": script_info["script_profile"],
                "errors": errors,
                "warnings": warnings,
            }
        )

    return {
        "filename": filename,
        "file_format": parsed["file_format"],
        "encoding": parsed["encoding"],
        "file_sha256": parsed["file_sha256"],
        "headers": parsed["headers"],
        "suggested_mapping": suggested,
        "applied_mapping": applied,
        "total_rows": len(preview_rows),
        "valid_rows": valid_count,
        "invalid_rows": invalid_count,
        "duplicate_rows": duplicate_count,
        "already_imported_file": already_imported_file,
        "rows": preview_rows,
        "errors": flat_errors,
    }


def import_dataset(
    raw: bytes | str,
    filename: str,
    creator: str,
    *,
    dataset_id: int | None = None,
    dataset_name: str = "",
    description: str = "",
    language_scope: str = "Hindi-English",
    task_type: str = "Hindi-English code-switching",
    source_name: str = "",
    provenance_type: str = "imported_external",
    guideline_id: int | None = None,
    metadata: dict[str, Any] | None = None,
    column_mapping: dict[str, str] | None = None,
    file_format: str | None = None,
    allow_partial: bool = False,
    skip_duplicates: bool = True,
    prevent_duplicate_file: bool = True,
    run_qa: bool = True,
) -> dict[str, Any]:
    """Validate and atomically import CSV/JSONL rows into an annotation dataset."""
    creator = " ".join(str(creator or "").strip().split())
    if not creator:
        raise ValueError("Creator/importer identity label is required.")
    if dataset_id is None:
        if not dataset_name.strip():
            raise ValueError("Dataset name is required when creating a new dataset.")
        if provenance_type not in quality_studio.DATASET_PROVENANCE or provenance_type == "synthetic_demo":
            raise ValueError("Imported user datasets must use a real provenance type ('imported_external', 'human_curated', or 'adjudicated_reference').")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("Dataset metadata must be a JSON object.")

    preview = preview_import(
        raw,
        filename,
        default_task_type=task_type,
        default_language="Hinglish" if "hinglish" in language_scope.casefold() else "Hindi-English mixed" if "hindi" in language_scope.casefold() else "English",
        dataset_id=dataset_id,
        guideline_id=guideline_id,
        column_mapping=column_mapping,
        file_format=file_format,
    )

    if prevent_duplicate_file and preview["already_imported_file"]:
        raise ValueError("This exact file (SHA-256 match) was already imported into the selected dataset.")
    if preview["invalid_rows"] > 0 and not allow_partial:
        raise ValueError(
            f"Import blocked: {preview['invalid_rows']} invalid row(s) detected. Review validation errors or enable partial import of valid rows."
        )
    if preview["valid_rows"] == 0 and (preview["duplicate_rows"] == 0 or skip_duplicates):
        raise ValueError("No new valid rows are available to import.")

    src_label = (source_name or filename or "").strip()[:300]
    import_status = "partial" if preview["invalid_rows"] > 0 else "imported"
    val_status = "warnings" if (preview["invalid_rows"] > 0 or preview["duplicate_rows"] > 0 or any(r["warnings"] for r in preview["rows"])) else "valid"

    with connection() as c:
        if dataset_id is None:
            if c.execute("SELECT 1 FROM annotation_datasets WHERE lower(trim(name))=lower(trim(?))", (dataset_name.strip(),)).fetchone():
                raise ValueError(f'An annotation dataset named "{dataset_name.strip()}" already exists.')
            if guideline_id is not None:
                g = c.execute("SELECT task_type FROM annotation_guidelines WHERE id=?", (guideline_id,)).fetchone()
                if not g or g["task_type"] != task_type:
                    raise ValueError("Guideline version was not found or does not match the dataset task type.")
            meta_json = json.dumps(metadata or {}, ensure_ascii=False, allow_nan=False)
            cur = c.execute(
                """INSERT INTO annotation_datasets(
                    name,task_type,language_scope,description,provenance_type,is_demo,guideline_id,
                    source_name,import_status,validation_status,metadata_json,created_by
                ) VALUES(?,?,?,?,?,0,?,?,?,?,?,?)""",
                (
                    dataset_name.strip(),
                    task_type,
                    language_scope.strip() or "Hindi-English",
                    str(description or "").strip()[:4000],
                    provenance_type,
                    guideline_id,
                    src_label,
                    import_status,
                    val_status,
                    meta_json,
                    creator,
                ),
            )
            target_dataset_id = int(cur.lastrowid)
            audit_in(c, creator, "created", "annotation_dataset", target_dataset_id, {"name": dataset_name.strip(), "source_name": src_label})
        else:
            ds = c.execute("SELECT * FROM annotation_datasets WHERE id=?", (dataset_id,)).fetchone()
            if not ds or ds["is_demo"]:
                raise ValueError("Target dataset not found or is a synthetic demo dataset.")
            target_dataset_id = int(dataset_id)

        imported_examples = 0
        imported_annotations = 0
        skipped_duplicates = 0

        for r in preview["rows"]:
            if r["status"] == "invalid":
                continue
            if r["status"] == "duplicate":
                if skip_duplicates:
                    skipped_duplicates += 1
                    continue
                raise ValueError(f"Duplicate detected on row {r['row_number']}: enable skip_duplicates or deduplicate the upload.")

            m = r["mapped"]
            ex_key = m["example_key"] or f"imp-{uuid.uuid4().hex[:16]}"
            meta_payload = {**m["item_metadata"], "script_profile": r["script_profile"], "import_row": r["row_number"]}
            ref_labels = {"label": m["primary_label"]} if (m["primary_label"] and not m["annotator"]) else {}
            cur_ex = c.execute(
                """INSERT INTO quality_examples(
                    example_key,input_text,task_type,language,is_demo,expected_annotators,
                    reference_labels_json,dataset_id,item_metadata_json,created_by
                ) VALUES(?,?,?,?,0,2,?,?,?,?)""",
                (
                    ex_key,
                    m["input_text"],
                    m["task_type"],
                    m["language"],
                    json.dumps(ref_labels, ensure_ascii=False),
                    target_dataset_id,
                    json.dumps(meta_payload, ensure_ascii=False),
                    creator,
                ),
            )
            eid = int(cur_ex.lastrowid)
            imported_examples += 1

            if m["annotator"] and m["primary_label"]:
                c.execute(
                    """INSERT INTO quality_annotations(
                        example_id,annotator,version,primary_label,labels_json,notes,evidence,
                        is_ambiguous,error_categories_json,guideline_id,status,qa_status
                    ) VALUES(?,?,?,?,?,?,?,0,?,?, 'complete', 'pending_review')""",
                    (
                        eid,
                        m["annotator"],
                        1,
                        m["primary_label"],
                        json.dumps(m["labels"], ensure_ascii=False),
                        m["notes"],
                        m["evidence"],
                        json.dumps(m["error_categories"], ensure_ascii=False),
                        m["guideline_id"],
                    ),
                )
                imported_annotations += 1

        val_summary = {
            "total_rows": preview["total_rows"],
            "valid_rows": preview["valid_rows"],
            "invalid_rows": preview["invalid_rows"],
            "duplicate_rows": preview["duplicate_rows"],
            "skipped_duplicates": skipped_duplicates,
            "errors": preview["errors"][:200],
        }
        cur_imp = c.execute(
            """INSERT INTO dataset_imports(
                dataset_id,source_filename,file_format,file_sha256,encoding_detected,
                total_rows,valid_rows,invalid_rows,duplicate_rows,imported_rows,
                import_status,validation_status,column_mapping_json,validation_summary_json,imported_by
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                target_dataset_id,
                Path(filename).name[:255],
                preview["file_format"],
                preview["file_sha256"],
                preview["encoding"],
                preview["total_rows"],
                preview["valid_rows"],
                preview["invalid_rows"],
                preview["duplicate_rows"],
                imported_examples,
                import_status,
                val_status,
                json.dumps(preview["applied_mapping"], ensure_ascii=False),
                json.dumps(val_summary, ensure_ascii=False),
                creator,
            ),
        )
        import_id = int(cur_imp.lastrowid)
        c.execute(
            """UPDATE annotation_datasets
               SET source_name=CASE WHEN source_name='' THEN ? ELSE source_name END,
                   import_status=?, validation_status=?, updated_at=CURRENT_TIMESTAMP
               WHERE id=?""",
            (src_label, import_status, val_status, target_dataset_id),
        )
        audit_in(
            c,
            creator,
            "imported_dataset",
            "annotation_dataset",
            target_dataset_id,
            {"import_id": import_id, "filename": Path(filename).name, "imported_examples": imported_examples, "imported_annotations": imported_annotations, "invalid_rows": preview["invalid_rows"]},
        )

    qa_report = run_dataset_qa(target_dataset_id, actor=creator) if run_qa else None
    return {
        "dataset_id": target_dataset_id,
        "import_id": import_id,
        "import_status": import_status,
        "validation_status": val_status,
        "imported_examples": imported_examples,
        "imported_annotations": imported_annotations,
        "skipped_duplicates": skipped_duplicates,
        "invalid_rows": preview["invalid_rows"],
        "qa_summary": qa_report,
    }


def search_datasets(
    *,
    query: str = "",
    language_scope: str | None = None,
    task_type: str | None = None,
    import_status: str | None = None,
    validation_status: str | None = None,
    include_demo: bool = True,
) -> list[dict[str, Any]]:
    items = quality_studio.list_datasets(include_demo=include_demo)
    needle = query.strip().casefold()
    out: list[dict[str, Any]] = []
    for ds in items:
        if needle and not any(needle in str(ds.get(k) or "").casefold() for k in ("name", "description", "source_name", "language_scope")):
            continue
        if language_scope and language_scope != "All" and language_scope.casefold() not in str(ds.get("language_scope") or "").casefold():
            continue
        if task_type and task_type != "All" and ds.get("task_type") != task_type:
            continue
        if import_status and import_status != "All" and ds.get("import_status") != import_status:
            continue
        if validation_status and validation_status != "All" and ds.get("validation_status") != validation_status:
            continue
        out.append(ds)
    return out


def get_dataset(dataset_id: int) -> dict[str, Any] | None:
    items = [d for d in quality_studio.list_datasets(include_demo=True) if int(d["id"]) == int(dataset_id)]
    if not items:
        return None
    ds = items[0]
    ds["imports"] = import_history(dataset_id)
    return ds


def import_history(dataset_id: int | None = None) -> list[dict[str, Any]]:
    q = """SELECT i.*, d.name AS dataset_name
           FROM dataset_imports i JOIN annotation_datasets d ON d.id = i.dataset_id"""
    args: tuple[Any, ...] = ()
    if dataset_id is not None:
        q += " WHERE i.dataset_id=?"
        args = (dataset_id,)
    out = rows(q + " ORDER BY i.id DESC", args)
    for item in out:
        item["column_mapping"] = _json_load(item.pop("column_mapping_json", "{}"), {})
        item["validation_summary"] = _json_load(item.pop("validation_summary_json", "{}"), {})
    return out


def dataset_records(dataset_id: int) -> list[dict[str, Any]]:
    examples = quality_studio.examples(include_demo=True, dataset_id=dataset_id)
    anns_by_ex: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in quality_studio.annotation_history():
        if a.get("dataset_id") == dataset_id:
            anns_by_ex[int(a["example_id"])].append(a)
    findings_by_ex: dict[int, int] = Counter(
        int(f["example_id"])
        for f in rows("SELECT example_id FROM dataset_qa_findings WHERE dataset_id=? AND review_status='open' AND example_id IS NOT NULL", (dataset_id,))
    )
    adjs_by_ex = {
        int(d["example_id"]): d
        for d in rows("SELECT example_id, final_label, adjudicator, adjudication_status FROM quality_adjudications ORDER BY id DESC")
    }
    records: list[dict[str, Any]] = []
    for ex in examples:
        eid = int(ex["id"])
        ex_anns = anns_by_ex.get(eid, [])
        latest = ex_anns[0] if ex_anns else None
        script_info = inspect_script_profile(ex["input_text"])
        records.append(
            {
                "example_id": eid,
                "example_key": ex["example_key"],
                "input_text": ex["input_text"],
                "task_type": ex["task_type"],
                "language": ex["language"],
                "script_profile": script_info["script_profile"],
                "is_demo": bool(ex["is_demo"]),
                "annotation_count": len(ex_anns),
                "latest_annotator": latest["annotator"] if latest else None,
                "latest_label": latest["primary_label"] if latest else None,
                "latest_qa_status": latest["qa_status"] if latest else "unannotated",
                "adjudicated_label": adjs_by_ex[eid]["final_label"] if eid in adjs_by_ex else ex.get("adjudicated_label"),
                "open_findings": findings_by_ex.get(eid, 0),
                "item_metadata": ex.get("item_metadata", {}),
                "created_at": ex["created_at"],
            }
        )
    return records


def _finding(
    dataset_id: int | None,
    target_type: str,
    target_id: int,
    example_id: int | None,
    rule_code: str,
    error_category: str,
    severity: str,
    description: str,
    suggested_correction: str = "",
    *,
    is_demo: bool = False,
) -> tuple[Any, ...]:
    return (
        dataset_id,
        target_type,
        int(target_id),
        example_id,
        rule_code,
        error_category,
        severity,
        description,
        suggested_correction,
        1 if is_demo else 0,
    )


def run_dataset_qa(
    dataset_id: int | None = None,
    *,
    actor: str = "deterministic-qa",
    include_demo: bool = False,
) -> dict[str, Any]:
    """Execute deterministic Python & Hindi-English QA checks without mutating source records."""
    actor = " ".join(str(actor or "").strip().split()) or "deterministic-qa"
    findings: list[tuple[Any, ...]] = []

    ex_clauses = []
    ex_args: list[Any] = []
    if dataset_id is not None:
        ex_clauses.append("dataset_id=?")
        ex_args.append(dataset_id)
    if not include_demo:
        ex_clauses.append("is_demo=0")
    ex_sql = "SELECT * FROM quality_examples" + (" WHERE " + " AND ".join(ex_clauses) if ex_clauses else "")
    example_rows = rows(ex_sql, tuple(ex_args))
    example_ids = {int(ex["id"]) for ex in example_rows}

    # 1, 2, 3, 4 & Step 5 checks on quality_examples
    dup_groups: dict[tuple[int | None, str, str, str], list[int]] = defaultdict(list)
    for ex in example_rows:
        eid = int(ex["id"])
        ds_id = ex["dataset_id"]
        demo = bool(ex["is_demo"])
        text = ex["input_text"] or ""
        if not text.strip():
            findings.append(_finding(ds_id, "quality_example", eid, eid, "missing_required_field", "missing_label", "major", "Example input_text is empty or whitespace-only.", is_demo=demo))
        lang = ex["language"] or ""
        if not normalize_language(lang):
            findings.append(_finding(ds_id, "quality_example", eid, eid, "invalid_language_identifier", "incorrect_language_id", "major", f"Unsupported or empty language identifier: {lang!r}.", is_demo=demo))
        dup_groups[(ds_id, text.strip().casefold(), ex["task_type"], lang.strip().casefold())].append(eid)

        script = inspect_script_profile(text)
        if script["empty_segments"]:
            findings.append(_finding(ds_id, "quality_example", eid, eid, "empty_or_whitespace_segment", "formatting_inconsistency", "minor", f"Text contains empty/whitespace line segment(s) at line(s) {', '.join(map(str, script['empty_segments']))}.", suggested_correction="Remove blank lines or trailing whitespace segments.", is_demo=demo))
        if script["unexpected_chars"] or script["isolated_combining_marks"] > 0:
            findings.append(_finding(ds_id, "quality_example", eid, eid, "unexpected_unicode_character", "formatting_inconsistency", "major", f"Unexpected Unicode characters ({', '.join(script['unexpected_chars']) or 'isolated combining marks'}) detected.", suggested_correction="Clean replacement/control Unicode characters from text.", is_demo=demo))
        if script["repeated_words"] or script["repeated_lines"] or script["placeholders"] or script["unbalanced_brackets"]:
            findings.append(_finding(ds_id, "quality_example", eid, eid, "repeated_or_malformed_segment", "formatting_inconsistency", "minor", "Repeated words/lines, placeholder markers, or unbalanced delimiters detected.", is_demo=demo))
        if lang.strip().casefold() == "hindi" and script["script_profile"] == "latin_script":
            findings.append(_finding(ds_id, "quality_example", eid, eid, "script_language_review_needed", "incorrect_language_id", "minor", "Item is labeled 'Hindi' using Latin script only (may be Romanized Hindi/Hinglish or mislabeled English); review manually.", is_demo=demo))
        elif lang.strip().casefold() == "english" and script["devanagari_chars"] > 0:
            findings.append(_finding(ds_id, "quality_example", eid, eid, "script_language_review_needed", "incorrect_language_id", "major", "Item is labeled 'English' but contains Devanagari characters; review language tag or code-switching.", is_demo=demo))
        elif lang.strip().casefold() in {"hinglish", "hindi-english mixed"} and script["script_profile"] == "non_lexical_or_empty":
            findings.append(_finding(ds_id, "quality_example", eid, eid, "empty_or_whitespace_segment", "missing_label", "major", "Hindi-English item has no lexical Devanagari or Latin characters.", is_demo=demo))

    for (_, _, _, _), ids in dup_groups.items():
        if len(ids) > 1:
            for eid in ids:
                ex = next(x for x in example_rows if int(x["id"]) == eid)
                findings.append(_finding(ex["dataset_id"], "quality_example", eid, eid, "duplicate_record", "guideline_violation", "major", f"Duplicate record shares input, task type, and language with example ID(s): {', '.join(map(str, ids))}.", is_demo=bool(ex["is_demo"])))

    # Annotation-level checks (latest complete per annotator on matching examples)
    guidelines_by_id = {int(g["id"]): g for g in rows("SELECT * FROM annotation_guidelines")}
    ann_rows = rows(
        """SELECT a.*, x.dataset_id, x.is_demo, x.task_type
           FROM quality_annotations a
           JOIN quality_examples x ON x.id = a.example_id
           WHERE a.status='complete'
           AND a.version=(SELECT MAX(a2.version) FROM quality_annotations a2
               WHERE a2.example_id=a.example_id AND lower(trim(a2.annotator))=lower(trim(a.annotator)) AND a2.status='complete')"""
    )
    annotated_example_ids: set[int] = set()
    for a in ann_rows:
        eid = int(a["example_id"])
        if eid not in example_ids:
            continue
        annotated_example_ids.add(eid)
        aid = int(a["id"])
        ds_id = a["dataset_id"]
        demo = bool(a["is_demo"])
        if not (a["primary_label"] or "").strip():
            findings.append(_finding(ds_id, "quality_annotation", aid, eid, "empty_annotation_label", "missing_label", "critical", "Completed annotation has an empty primary label.", is_demo=demo))
        parsed_labels = _json_load(a["labels_json"], None)
        if not isinstance(parsed_labels, dict):
            findings.append(_finding(ds_id, "quality_annotation", aid, eid, "invalid_annotation_format", "formatting_inconsistency", "major", "Structured labels_json is malformed or not a JSON object.", is_demo=demo))
            parsed_labels = {}
        raw_cats = _json_load(a["error_categories_json"], None)
        if not isinstance(raw_cats, list) or any(not (isinstance(t, str) and (t in quality_studio.ERROR_CATEGORIES or taxonomy.is_supported_error_category(t))) for t in raw_cats):
            findings.append(_finding(ds_id, "quality_annotation", aid, eid, "unsupported_error_category", "guideline_violation", "minor", "Annotation contains malformed or unsupported error categories.", is_demo=demo))
        if int(a["is_ambiguous"]) == 1 and not (a["notes"] or "").strip():
            findings.append(_finding(ds_id, "quality_annotation", aid, eid, "missing_ambiguity_notes", "guideline_violation", "minor", "Annotation is flagged ambiguous without explanatory notes.", is_demo=demo))
        if a["guideline_id"] is not None and int(a["guideline_id"]) in guidelines_by_id:
            g = guidelines_by_id[int(a["guideline_id"])]
            check = quality_studio.validate_annotation_against_guideline(a["primary_label"], parsed_labels, g)
            if not check["label_in_definitions"]:
                exact_ci = next((lbl for lbl in check["allowed_labels"] if lbl.casefold() == a["primary_label"].strip().casefold()), "")
                suggestion = f"Use exact guideline label '{exact_ci}'" if exact_ci else f"Allowed labels: {', '.join(check['allowed_labels'][:10])}"
                findings.append(_finding(ds_id, "quality_annotation", aid, eid, "guideline_label_mismatch", "incorrect_label", "major", f"Label '{a['primary_label']}' is not defined in guideline '{g['name']} v{g['version']}'.", suggested_correction=suggestion, is_demo=demo))
            if check["schema_errors"]:
                findings.append(_finding(ds_id, "quality_annotation", aid, eid, "guideline_schema_mismatch", "formatting_inconsistency", "major", f"Structured labels failed guideline schema: {'; '.join(check['schema_errors'])}.", is_demo=demo))

    for ex in example_rows:
        eid = int(ex["id"])
        if eid not in annotated_example_ids:
            findings.append(_finding(ex["dataset_id"], "quality_example", eid, eid, "empty_annotation_label", "missing_label", "minor", "Example has no completed annotation yet.", is_demo=bool(ex["is_demo"])))

    # Language-review deterministic QA checks
    lang_clauses = ["l.status='complete'"]
    lang_args: list[Any] = []
    if dataset_id is not None:
        lang_clauses.append("l.dataset_id=?")
        lang_args.append(dataset_id)
    if not include_demo:
        lang_clauses.append("COALESCE(d.is_demo, ex.is_demo, 0)=0")
    lang_rows = rows(
        f"""SELECT l.*, COALESCE(d.is_demo, ex.is_demo, 0) AS effective_demo
            FROM language_reviews l
            LEFT JOIN annotation_datasets d ON d.id = l.dataset_id
            LEFT JOIN quality_examples ex ON ex.id = l.example_id
            WHERE {' AND '.join(lang_clauses)}""",
        tuple(lang_args),
    )
    lang_dup: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for lr in lang_rows:
        lid = int(lr["id"])
        ds_id = lr["dataset_id"]
        eid = lr["example_id"]
        demo = bool(lr["effective_demo"])
        scores = _json_load(lr["scores_json"], None)
        issues = _json_load(lr["issue_categories_json"], None)
        raw_ev = _json_load(lr["evidence_json"], {})
        meta = raw_ev.get("__meta", {}) if isinstance(raw_ev, dict) else {}
        sev_label = meta.get("severity") or ("Minor" if issues else "None (style difference only)")

        if not (lr["source_text"] or "").strip() or not (lr["candidate_text"] or "").strip() or not (lr["rationale"] or "").strip():
            findings.append(_finding(ds_id, "language_review", lid, eid, "missing_required_field", "missing_label", "major", "Language review is missing source_text, candidate_text, or rationale.", is_demo=demo))
        if not isinstance(scores, dict) or set(scores) != set(language_studio.DIMENSIONS) or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5 for v in scores.values()):
            findings.append(_finding(ds_id, "language_review", lid, eid, "invalid_annotation_format", "formatting_inconsistency", "major", "Language review scores_json does not contain valid 1–5 integer ratings for all 10 core dimensions.", is_demo=demo))
            scores = {}
        if not isinstance(issues, list) or any(not (isinstance(t, str) and (t in language_studio.ISSUES or taxonomy.is_supported_error_category(t))) for t in issues):
            findings.append(_finding(ds_id, "language_review", lid, eid, "unsupported_error_category", "guideline_violation", "minor", "Language review contains unsupported issue categories.", is_demo=demo))
        if sev_label in {"Major", "Critical (meaning change)"} and not (lr["corrected_text"] or "").strip():
            findings.append(_finding(ds_id, "language_review", lid, eid, "missing_severe_correction", "meaning_distortion" if "Critical" in sev_label else "translation_error", "critical" if "Critical" in sev_label else "major", "Major or critical language issue lacks a corrected translation/transcript.", is_demo=demo))
        min_score = min(scores.values()) if scores else 5
        if min_score <= 2 and not issues and sev_label == "None (style difference only)":
            findings.append(_finding(ds_id, "language_review", lid, eid, "inconsistent_language_review", "guideline_violation", "major", "Low dimension rating (<= 2) recorded with zero issue tags and 'None' severity.", is_demo=demo))
        if lr["direction"] in {"Hindi to English", "English to Hindi"} and (lr["source_text"] or "").strip().casefold() == (lr["candidate_text"] or "").strip().casefold():
            findings.append(_finding(ds_id, "language_review", lid, eid, "inconsistent_language_review", "translation_error", "major", f"Candidate text is identical to source text under '{lr['direction']}' translation direction.", is_demo=demo))
        for field_name, txt in (("source_text", lr["source_text"]), ("candidate_text", lr["candidate_text"])):
            sp = inspect_script_profile(txt or "")
            if sp["unexpected_chars"]:
                findings.append(_finding(ds_id, "language_review", lid, eid, "unexpected_unicode_character", "formatting_inconsistency", "major", f"Unexpected Unicode in {field_name}: {', '.join(sp['unexpected_chars'])}.", is_demo=demo))
        if lr["correction_of"] is None:
            lang_dup[(lr["direction"], lr["style"], (lr["source_text"] or "").strip().casefold(), (lr["candidate_text"] or "").strip().casefold())].append(lid)

    for _, ids in lang_dup.items():
        if len(ids) > 1:
            for lid in ids:
                lr = next(x for x in lang_rows if int(x["id"]) == lid)
                findings.append(_finding(lr["dataset_id"], "language_review", lid, lr["example_id"], "duplicate_record", "guideline_violation", "minor", f"Duplicate Hindi-English source/candidate review pair with ID(s): {', '.join(map(str, ids))}.", is_demo=bool(lr["effective_demo"])))

    active_keys = {(f[1], int(f[2]), f[4]) for f in findings}
    upserted = 0
    auto_resolved = 0
    with connection() as c:
        for f in findings:
            c.execute(
                """INSERT INTO dataset_qa_findings(
                    dataset_id,target_type,target_id,example_id,rule_code,error_category,
                    severity,description,suggested_correction,is_demo
                ) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(target_type,target_id,rule_code) DO UPDATE SET
                    dataset_id=excluded.dataset_id,
                    example_id=excluded.example_id,
                    error_category=excluded.error_category,
                    severity=excluded.severity,
                    description=excluded.description,
                    suggested_correction=excluded.suggested_correction,
                    is_demo=excluded.is_demo,
                    review_status=CASE WHEN dataset_qa_findings.review_status='resolved' THEN 'open' ELSE dataset_qa_findings.review_status END,
                    updated_at=CURRENT_TIMESTAMP""",
                f,
            )
            upserted += 1

        scope_clause = "review_status='open'" + (" AND dataset_id=?" if dataset_id is not None else "")
        scope_args = (dataset_id,) if dataset_id is not None else ()
        for stale in c.execute(f"SELECT id,target_type,target_id,rule_code FROM dataset_qa_findings WHERE {scope_clause}", scope_args).fetchall():
            if (stale["target_type"], int(stale["target_id"]), stale["rule_code"]) not in active_keys:
                c.execute("UPDATE dataset_qa_findings SET review_status='resolved',reviewed_by=?,reviewed_at=CURRENT_TIMESTAMP,updated_at=CURRENT_TIMESTAMP WHERE id=?", (actor, stale["id"]))
                auto_resolved += 1

        if dataset_id is not None:
            new_val = "warnings" if findings else "valid"
            c.execute("UPDATE annotation_datasets SET validation_status=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (new_val, dataset_id))
        audit_in(c, actor, "ran_dataset_qa", "annotation_dataset", dataset_id, {"active_findings": len(findings), "auto_resolved": auto_resolved})

    by_severity = Counter(f[6] for f in findings)
    by_category = Counter(f[5] for f in findings)
    return {
        "dataset_id": dataset_id,
        "active_findings": len(findings),
        "upserted": upserted,
        "auto_resolved": auto_resolved,
        "by_severity": dict(by_severity),
        "by_error_category": dict(by_category),
        "demo_excluded": not include_demo,
    }


def list_qa_findings(
    *,
    dataset_id: int | None = None,
    review_status: str | None = None,
    severity: str | None = None,
    error_category: str | None = None,
    include_demo: bool = False,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    if not include_demo:
        clauses.append("f.is_demo=0")
    if dataset_id is not None:
        clauses.append("f.dataset_id=?")
        args.append(dataset_id)
    if review_status and review_status != "All":
        clauses.append("f.review_status=?")
        args.append(review_status)
    if severity and severity != "All":
        clauses.append("f.severity=?")
        args.append(severity)
    if error_category and error_category != "All":
        clauses.append("f.error_category=?")
        args.append(error_category)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    return rows(
        f"""SELECT f.*, d.name AS dataset_name, ex.example_key
            FROM dataset_qa_findings f
            LEFT JOIN annotation_datasets d ON d.id = f.dataset_id
            LEFT JOIN quality_examples ex ON ex.id = f.example_id
            {where}
            ORDER BY CASE f.severity WHEN 'critical' THEN 0 WHEN 'major' THEN 1 ELSE 2 END, f.id DESC""",
        tuple(args),
    )


def update_finding_status(finding_id: int, review_status: str, actor: str) -> None:
    actor = " ".join(str(actor or "").strip().split())
    if review_status not in {"open", "acknowledged", "resolved", "dismissed"} or not actor:
        raise ValueError("Choose a valid finding review status and actor.")
    with connection() as c:
        cur = c.execute(
            "UPDATE dataset_qa_findings SET review_status=?,reviewed_by=?,reviewed_at=CURRENT_TIMESTAMP,updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (review_status, actor, finding_id),
        )
        if cur.rowcount != 1:
            raise ValueError("QA finding not found.")
        audit_in(c, actor, f"finding_{review_status}", "dataset_qa_finding", finding_id, {"review_status": review_status})


# --- Step 6: Exports ---

def _csv_from_dicts(data: list[dict[str, Any]], fallback_fields: list[str]) -> str:
    out = io.StringIO()
    fields = list(data[0]) if data else fallback_fields
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for row in data:
        writer.writerow(
            safe_csv_row({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
        )
    return out.getvalue()


def export_dataset_jsonl(dataset_id: int) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in dataset_records(dataset_id))


def export_dataset_csv(dataset_id: int) -> str:
    data = dataset_records(dataset_id)
    fallback = [
        "example_id", "example_key", "input_text", "task_type", "language", "script_profile",
        "is_demo", "annotation_count", "latest_annotator", "latest_label", "latest_qa_status",
        "adjudicated_label", "open_findings", "item_metadata", "created_at",
    ]
    return _csv_from_dicts(data, fallback)


def export_dataset_metadata_json(dataset_id: int) -> str:
    ds = get_dataset(dataset_id)
    if not ds:
        raise ValueError("Dataset not found.")
    return json.dumps(ds, ensure_ascii=False, indent=2)


def export_dataset_metadata_csv(dataset_id: int) -> str:
    ds = get_dataset(dataset_id)
    if not ds:
        raise ValueError("Dataset not found.")
    row = {k: v for k, v in ds.items() if k != "imports"}
    row["import_count"] = len(ds.get("imports", []))
    return _csv_from_dicts([row], list(row))


def export_qa_findings_jsonl(*, dataset_id: int | None = None, include_demo: bool = False) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in list_qa_findings(dataset_id=dataset_id, include_demo=include_demo))


def export_qa_findings_csv(*, dataset_id: int | None = None, include_demo: bool = False) -> str:
    data = list_qa_findings(dataset_id=dataset_id, include_demo=include_demo)
    fallback = [
        "id", "dataset_id", "dataset_name", "target_type", "target_id", "example_id", "example_key",
        "rule_code", "error_category", "severity", "description", "suggested_correction",
        "review_status", "is_demo", "reviewed_by", "reviewed_at", "created_at", "updated_at",
    ]
    return _csv_from_dicts(data, fallback)


def export_error_taxonomy_json() -> str:
    payload = {
        "canonical_categories": list(taxonomy.CANONICAL_ERROR_TAXONOMY.values()),
        "legacy_quality_tag_mappings": taxonomy.LEGACY_QUALITY_TAG_TO_CANONICAL,
        "legacy_language_issue_mappings": taxonomy.LEGACY_LANGUAGE_ISSUE_TO_CANONICAL,
        "severity_levels": list(taxonomy.SEVERITY_LEVELS),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_error_taxonomy_csv() -> str:
    data = list(taxonomy.CANONICAL_ERROR_TAXONOMY.values())
    return _csv_from_dicts(data, ["code", "label", "domain_group", "default_severity", "error_analysis_type", "description"])


def export_annotation_status_jsonl(*, dataset_id: int | None = None, include_demo: bool = False) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in annotation_status_records(dataset_id=dataset_id, include_demo=include_demo))


def annotation_status_records(*, dataset_id: int | None = None, include_demo: bool = False) -> list[dict[str, Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    if not include_demo:
        clauses.append("x.is_demo=0")
    if dataset_id is not None:
        clauses.append("x.dataset_id=?")
        args.append(dataset_id)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    return rows(
        f"""SELECT x.id AS example_id, x.example_key, x.dataset_id, d.name AS dataset_name,
                   x.task_type, x.language, x.expected_annotators,
                   a.id AS annotation_id, a.annotator, a.version, a.primary_label,
                   COALESCE(a.status, 'unannotated') AS annotation_status,
                   COALESCE(a.qa_status, 'unannotated') AS qa_status,
                   a.qa_reviewed_by, a.qa_reviewed_at,
                   (SELECT q.final_label FROM quality_adjudications q WHERE q.example_id=x.id ORDER BY q.id DESC LIMIT 1) AS adjudicated_label
            FROM quality_examples x
            LEFT JOIN annotation_datasets d ON d.id = x.dataset_id
            LEFT JOIN quality_annotations a ON a.example_id = x.id
            {where}
            ORDER BY x.id DESC, a.version DESC""",
        tuple(args),
    )


def export_annotation_status_csv(*, dataset_id: int | None = None, include_demo: bool = False) -> str:
    data = annotation_status_records(dataset_id=dataset_id, include_demo=include_demo)
    fallback = [
        "example_id", "example_key", "dataset_id", "dataset_name", "task_type", "language",
        "expected_annotators", "annotation_id", "annotator", "version", "primary_label",
        "annotation_status", "qa_status", "qa_reviewed_by", "qa_reviewed_at", "adjudicated_label",
    ]
    return _csv_from_dicts(data, fallback)
