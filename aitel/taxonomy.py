"""Canonical Hindi-English and annotation QA error taxonomy and normalization helpers."""
from __future__ import annotations

from typing import Any

CANONICAL_ERROR_CODES: tuple[str, ...] = (
    "incorrect_label",
    "missing_label",
    "incorrect_language_id",
    "code_switching_error",
    "translation_error",
    "meaning_distortion",
    "grammar_error",
    "spelling_error",
    "formatting_inconsistency",
    "guideline_violation",
)

SEVERITY_LEVELS: tuple[str, ...] = ("minor", "major", "critical")

CANONICAL_ERROR_TAXONOMY: dict[str, dict[str, str]] = {
    "incorrect_label": {
        "code": "incorrect_label",
        "label": "Incorrect label",
        "domain_group": "Annotation Accuracy",
        "default_severity": "major",
        "error_analysis_type": "Incorrect label",
        "description": "Assigned category, sentiment, intent, entity, or safety label is wrong for the input.",
    },
    "missing_label": {
        "code": "missing_label",
        "label": "Missing label",
        "domain_group": "Annotation Completeness",
        "default_severity": "major",
        "error_analysis_type": "Missing label",
        "description": "Required label, span, or sub-annotation is omitted.",
    },
    "incorrect_language_id": {
        "code": "incorrect_language_id",
        "label": "Incorrect language identification",
        "domain_group": "Language Identification",
        "default_severity": "major",
        "error_analysis_type": "Incorrect language identification",
        "description": "Language variety or script (Hindi, English, Hinglish, mixed) is misidentified.",
    },
    "code_switching_error": {
        "code": "code_switching_error",
        "label": "Code-switching error",
        "domain_group": "Hindi-English & Code-Switching",
        "default_severity": "minor",
        "error_analysis_type": "Code-switching errors",
        "description": "Improper handling of Hindi-English switch boundaries, matrix/embedded tokens, or Hinglish nuance.",
    },
    "translation_error": {
        "code": "translation_error",
        "label": "Translation error",
        "domain_group": "Translation Quality",
        "default_severity": "major",
        "error_analysis_type": "Translation errors",
        "description": "Inaccurate translation, register shift, terminology mismatch, or unnatural phrasing.",
    },
    "meaning_distortion": {
        "code": "meaning_distortion",
        "label": "Meaning distortion",
        "domain_group": "Semantic Fidelity",
        "default_severity": "critical",
        "error_analysis_type": "Meaning distortion",
        "description": "Semantic change, omission, addition, or modality inversion that alters core meaning.",
    },
    "grammar_error": {
        "code": "grammar_error",
        "label": "Grammar error",
        "domain_group": "Linguistic Mechanics",
        "default_severity": "minor",
        "error_analysis_type": "Grammar errors",
        "description": "Grammatical, agreement, tense, or syntactic error in Hindi, English, or Hinglish text.",
    },
    "spelling_error": {
        "code": "spelling_error",
        "label": "Spelling / transliteration error",
        "domain_group": "Linguistic Mechanics",
        "default_severity": "minor",
        "error_analysis_type": "Spelling errors",
        "description": "Misspelling or invalid transliteration beyond acceptable regional/dialectal variants.",
    },
    "formatting_inconsistency": {
        "code": "formatting_inconsistency",
        "label": "Formatting inconsistency",
        "domain_group": "Formatting & Structure",
        "default_severity": "minor",
        "error_analysis_type": "Formatting inconsistency",
        "description": "Punctuation, casing, whitespace, or structured output formatting discrepancy.",
    },
    "guideline_violation": {
        "code": "guideline_violation",
        "label": "Guideline violation",
        "domain_group": "Guideline Compliance",
        "default_severity": "major",
        "error_analysis_type": "Guideline violation",
        "description": "Decision violates explicit task instructions, evidence requirements, or schema rules.",
    },
}

LEGACY_QUALITY_TAG_TO_CANONICAL: dict[str, str] = {
    "label-boundary confusion": "incorrect_label",
    "unsupported inference": "guideline_violation",
    "missed detail": "missing_label",
    "scope mismatch": "guideline_violation",
    "language comprehension": "incorrect_language_id",
    "code-switch nuance": "code_switching_error",
    "meaning change": "meaning_distortion",
    "register shift": "translation_error",
    "unsupported factual claim": "guideline_violation",
    "completeness omission": "missing_label",
    "safety intent missed": "incorrect_label",
    "other": "other",
}

LEGACY_LANGUAGE_ISSUE_TO_CANONICAL: dict[str, str] = {
    "Grammar": "grammar_error",
    "Spelling/transliteration": "spelling_error",
    "Meaning omission/addition": "meaning_distortion",
    "Incorrect translation": "translation_error",
    "Awkward phrasing": "translation_error",
    "Register/tone shift": "translation_error",
    "Code-switching mismatch": "code_switching_error",
    "Cultural/context mismatch": "translation_error",
    "Terminology mismatch": "translation_error",
    "Formatting/punctuation": "formatting_inconsistency",
    "Dialect/style preference only": "guideline_violation",
    "Other": "other",
}

_ALL_ALIAS_MAP: dict[str, str] = {
    **{code.casefold(): code for code in CANONICAL_ERROR_CODES},
    **{meta["label"].casefold(): code for code, meta in CANONICAL_ERROR_TAXONOMY.items()},
    **{k.casefold(): v for k, v in LEGACY_QUALITY_TAG_TO_CANONICAL.items()},
    **{k.casefold(): v for k, v in LEGACY_LANGUAGE_ISSUE_TO_CANONICAL.items()},
}

LANGUAGE_SEVERITY_MAP: dict[str, str] = {
    "None (style difference only)": "low",
    "Minor": "minor",
    "Major": "major",
    "Critical (meaning change)": "critical",
}


def normalize_error_category(raw: str) -> str:
    """Normalize a canonical or legacy error tag to its canonical code (or 'other')."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Error category must be a non-empty string.")
    key = raw.strip().casefold()
    if key in _ALL_ALIAS_MAP:
        return _ALL_ALIAS_MAP[key]
    raise ValueError(f"Unsupported error category: {raw!r}")


def is_supported_error_category(raw: str) -> bool:
    """Return True if raw matches a canonical code, label, or supported legacy tag."""
    return isinstance(raw, str) and raw.strip().casefold() in _ALL_ALIAS_MAP


def normalize_error_categories(categories: list[str] | tuple[str, ...]) -> list[str]:
    """Normalize and deduplicate a list of canonical/legacy error tags preserving order."""
    seen: list[str] = []
    for item in categories:
        code = normalize_error_category(item)
        if code not in seen:
            seen.append(code)
    return seen


def map_to_error_analysis_type(raw: str, *, task_type: str = "") -> str:
    """Map a canonical or legacy error tag to an error_analysis category without losing legacy specificity."""
    if not isinstance(raw, str) or not raw.strip():
        return "Other"
    stripped = raw.strip()
    lower = task_type.casefold()
    # Preserve existing Phase 4 task-specific mappings for legacy quality_studio tags.
    legacy_specific: dict[str, str] = {
        "unsupported inference": "Unsupported claims",
        "unsupported factual claim": "Unsupported claims",
        "label-boundary confusion": "Inconsistent annotation",
        "scope mismatch": "Instruction-following failures",
        "completeness omission": "Instruction-following failures",
        "safety intent missed": "Safety classification errors",
    }
    if stripped == "missed detail":
        if "sentiment" in lower:
            return "Incorrect sentiment"
        if "intent" in lower:
            return "Incorrect intent"
        if "entity" in lower:
            return "Entity recognition errors"
        return "Poor justification"
    if stripped in legacy_specific:
        return legacy_specific[stripped]
    code = _ALL_ALIAS_MAP.get(stripped.casefold())
    if code == "other" or code is None:
        return "Other"
    if stripped == "Dialect/style preference only":
        return "Language errors"
    return CANONICAL_ERROR_TAXONOMY[code]["error_analysis_type"]


def map_language_severity(raw: str | None) -> str:
    """Map a language_studio severity label to canonical QA severity/event severity."""
    if not raw:
        return "low"
    return LANGUAGE_SEVERITY_MAP.get(str(raw).strip(), "low")


def normalize_identity(name: str) -> str:
    """Normalize annotator/reviewer identity for consistent case-insensitive matching."""
    return " ".join(str(name or "").strip().casefold().split())


def metadata_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
