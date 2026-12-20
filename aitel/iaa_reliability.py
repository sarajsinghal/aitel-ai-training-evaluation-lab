"""Dedicated Inter-Annotator Agreement (IAA) and annotation reliability statistical engine."""
from __future__ import annotations

import csv
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from numbers import Integral
from typing import Any

from aitel import language_studio, taxonomy
from aitel.csv_safety import safe_csv_row
from aitel.db import rows

VERSION_BASES = ("initial_independent", "latest_eligible")
IDENTITY_DISCLAIMER = (
    "Reviewer and annotator identities are self-reported workspace labels and are not authenticated user accounts."
)
SEVERITY_LEVEL_SCORES: dict[str, int] = {
    label: idx for idx, label in enumerate(language_studio.SEVERITIES)
}


def _json_load(value: Any, default: Any) -> Any:
    try:
        return json.loads(value) if isinstance(value, str) else default
    except (ValueError, TypeError):
        return default


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _safe_float(val: float | None, digits: int = 4) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), digits)


def cohen_kappa_categorical(
    pairs: list[tuple[str, str]],
    *,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute unweighted Cohen's kappa, confusion matrix, and per-class P/R/F1 over discrete nominal pairs."""
    cleaned: list[tuple[str, str]] = [
        (str(a).strip(), str(b).strip())
        for a, b in pairs
        if str(a or "").strip() and str(b or "").strip()
    ]
    n = len(cleaned)
    all_seen = sorted({lbl for a, b in cleaned for lbl in (a, b)}, key=str.casefold)
    axis = list(dict.fromkeys([*(labels or []), *all_seen]))

    counts: dict[str, dict[str, int]] = {r: {c: 0 for c in axis} for r in axis}
    disagreements_counter: Counter[tuple[str, str]] = Counter()
    agree = 0
    for a, b in cleaned:
        counts.setdefault(a, {c: 0 for c in axis})
        for lbl in (a, b):
            if lbl not in counts[a]:
                counts[a][lbl] = 0
        counts[a][b] = counts[a].get(b, 0) + 1
        if _norm_text(a) == _norm_text(b):
            agree += 1
        else:
            disagreements_counter[(a, b)] += 1

    # Ensure square matrix using normalized case-preserving axis when labels differ only by case.
    canon_map: dict[str, str] = {}
    for lbl in axis:
        canon_map.setdefault(_norm_text(lbl), lbl)
    canon_axis = list(dict.fromkeys(canon_map[_norm_text(x)] for x in axis))
    sq_counts: dict[str, dict[str, int]] = {r: {c: 0 for c in canon_axis} for r in canon_axis}
    sq_disagreements: Counter[tuple[str, str]] = Counter()
    for a, b in cleaned:
        ca = canon_map[_norm_text(a)]
        cb = canon_map[_norm_text(b)]
        sq_counts[ca][cb] += 1
        if ca != cb:
            sq_disagreements[(ca, cb)] += 1

    row_norm: dict[str, dict[str, float]] = {}
    row_totals = {r: sum(sq_counts[r].values()) for r in canon_axis}
    col_totals = {c: sum(sq_counts[r][c] for r in canon_axis) for c in canon_axis}
    for r in canon_axis:
        tot = row_totals[r]
        row_norm[r] = {
            c: round(sq_counts[r][c] / tot, 4) if tot else 0.0
            for c in canon_axis
        }

    exact = agree / n if n else None
    kappa: float | None = None
    reason: str | None = None
    expected_agree: float | None = None
    max_prevalence: float | None = None
    bias_index: float | None = None

    if n == 0:
        reason = "No eligible paired annotations are available."
    elif n < 2:
        reason = "Cohen's kappa is unavailable with fewer than two paired examples."
    else:
        p_a = {lbl: row_totals[lbl] / n for lbl in canon_axis}
        p_b = {lbl: col_totals[lbl] / n for lbl in canon_axis}
        expected_agree = sum(p_a[lbl] * p_b[lbl] for lbl in canon_axis)
        denom = 1.0 - expected_agree
        total_decisions = 2 * n
        if total_decisions:
            combined_counts = {lbl: row_totals[lbl] + col_totals[lbl] for lbl in canon_axis}
            max_prevalence = max(combined_counts.values()) / total_decisions
        if canon_axis:
            bias_index = max(abs(p_a[lbl] - p_b[lbl]) for lbl in canon_axis)
        if math.isclose(denom, 0.0, abs_tol=1e-12):
            reason = "Cohen's kappa is undefined because expected agreement is 1.0 (zero expected disagreement)."
        else:
            kappa = (agree / n - expected_agree) / denom

    per_label: dict[str, dict[str, Any]] = {}
    for lbl in canon_axis:
        tp = sq_counts[lbl][lbl]
        sup_a = row_totals[lbl]
        sup_b = col_totals[lbl]
        fn = sup_a - tp
        fp = sup_b - tp
        tn = max(0, n - tp - fp - fn)
        precision = tp / sup_b if sup_b else None
        recall = tp / sup_a if sup_a else None
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision is not None and recall is not None and (precision + recall) > 0)
            else (0.0 if (precision == 0.0 or recall == 0.0) and (sup_a or sup_b) else None)
        )
        # Binary 2x2 kappa for presence vs absence of label `lbl`.
        bin_kappa: float | None = None
        if n >= 2:
            po_bin = (tp + tn) / n
            pa_pos = sup_a / n
            pb_pos = sup_b / n
            pe_bin = pa_pos * pb_pos + (1.0 - pa_pos) * (1.0 - pb_pos)
            if not math.isclose(1.0 - pe_bin, 0.0, abs_tol=1e-12):
                bin_kappa = (po_bin - pe_bin) / (1.0 - pe_bin)
        per_label[lbl] = {
            "support_a": sup_a,
            "support_b": sup_b,
            "total_support": sup_a + sup_b,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": _safe_float(precision),
            "recall": _safe_float(recall),
            "f1": _safe_float(f1),
            "binary_kappa": _safe_float(bin_kappa),
            "binary_agreement": _safe_float((tp + tn) / n if n else None),
        }

    top_disagreements = [
        {"label_a": la, "label_b": lb, "count": cnt}
        for (la, lb), cnt in sq_disagreements.most_common(20)
    ]

    warnings: list[str] = []
    if 0 < n < 10:
        warnings.append("Fewer than 10 eligible pairs: Cohen's kappa and per-class F1 are descriptive only.")
    if max_prevalence is not None and max_prevalence >= 0.8:
        warnings.append("Category prevalence >= 80%: high class imbalance can deflate kappa despite high agreement.")
    if bias_index is not None and bias_index >= 0.25:
        warnings.append("Annotator marginal bias >= 0.25: one reviewer selects labels markedly more often than the peer.")

    return {
        "paired_examples": n,
        "agreement_count": agree,
        "disagreement_count": n - agree,
        "exact_agreement": _safe_float(exact),
        "expected_agreement": _safe_float(expected_agree),
        "cohen_kappa": _safe_float(kappa),
        "kappa_unavailable_reason": reason,
        "max_prevalence": _safe_float(max_prevalence),
        "bias_index": _safe_float(bias_index),
        "confusion_matrix": {
            "row_axis_role": "annotator_a",
            "col_axis_role": "annotator_b",
            "labels": canon_axis,
            "counts": sq_counts,
            "row_normalized": row_norm,
            "support_a": row_totals,
            "support_b": col_totals,
        },
        "per_label": per_label,
        "most_frequent_disagreements": top_disagreements,
        "warnings": warnings,
    }


def weighted_cohen_kappa(
    pairs: list[tuple[int, int]],
    *,
    min_score: int,
    max_score: int,
    weight_scheme: str = "quadratic",
) -> dict[str, Any]:
    """Compute linear or quadratic weighted Cohen's kappa, exact/adjacent agreement, and MAE on ordinal ratings."""
    if weight_scheme not in {"linear", "quadratic"}:
        raise ValueError("Weight scheme must be 'linear' or 'quadratic'.")
    if (isinstance(min_score, bool) or not isinstance(min_score, Integral)
            or isinstance(max_score, bool) or not isinstance(max_score, Integral)):
        raise ValueError("Ordinal range boundaries must be integers.")
    span = max_score - min_score
    if span <= 0:
        raise ValueError("Ordinal range must span at least two distinct values.")
    cleaned: list[tuple[int, int]] = []
    incomplete_pairs = 0
    out_of_range_pairs = 0
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Each ordinal pair must contain exactly two ratings.")
        a, b = pair
        if a is None or b is None:
            incomplete_pairs += 1
            continue
        if (isinstance(a, bool) or not isinstance(a, Integral)
                or isinstance(b, bool) or not isinstance(b, Integral)):
            raise ValueError("Ordinal ratings must be integers or missing.")
        if not min_score <= a <= max_score or not min_score <= b <= max_score:
            out_of_range_pairs += 1
            continue
        cleaned.append((int(a), int(b)))
    n = len(cleaned)
    axis = list(range(min_score, max_score + 1))
    matrix = {r: {c: 0 for c in axis} for r in axis}
    for a, b in cleaned:
        matrix[a][b] += 1

    if n == 0:
        return {
            "paired_items": 0,
            "exact_agreement": None,
            "adjacent_agreement": None,
            "mae": None,
            "weighted_kappa": None,
            "weight_scheme": weight_scheme,
            "unavailable_reason": "No eligible paired ordinal scores are available.",
            "confusion_matrix": matrix,
            "excluded_incomplete_pairs": incomplete_pairs,
            "excluded_out_of_range_pairs": out_of_range_pairs,
        }

    exact = sum(1 for a, b in cleaned if a == b) / n
    adjacent = sum(1 for a, b in cleaned if abs(a - b) <= 1) / n
    mae = sum(abs(a - b) for a, b in cleaned) / n

    if n < 2:
        return {
            "paired_items": n,
            "exact_agreement": _safe_float(exact),
            "adjacent_agreement": _safe_float(adjacent),
            "mae": _safe_float(mae),
            "weighted_kappa": None,
            "weight_scheme": weight_scheme,
            "unavailable_reason": "Weighted kappa requires at least two paired items.",
            "confusion_matrix": matrix,
            "excluded_incomplete_pairs": incomplete_pairs,
            "excluded_out_of_range_pairs": out_of_range_pairs,
        }

    row_tot = Counter(a for a, _ in cleaned)
    col_tot = Counter(b for _, b in cleaned)

    obs_disagree = 0.0
    exp_disagree = 0.0
    for i in axis:
        for j in axis:
            dist = abs(i - j) / span
            w = dist if weight_scheme == "linear" else dist * dist
            o_ij = matrix[i][j] / n
            e_ij = (row_tot[i] / n) * (col_tot[j] / n)
            obs_disagree += w * o_ij
            exp_disagree += w * e_ij

    if math.isclose(exp_disagree, 0.0, abs_tol=1e-12):
        kappa_w = None
        reason = "Weighted kappa is undefined because expected weighted disagreement is zero."
    else:
        kappa_w = 1.0 - (obs_disagree / exp_disagree)
        reason = None

    return {
        "paired_items": n,
        "exact_agreement": _safe_float(exact),
        "adjacent_agreement": _safe_float(adjacent),
        "mae": _safe_float(mae),
        "weighted_kappa": _safe_float(kappa_w),
        "weight_scheme": weight_scheme,
        "unavailable_reason": reason,
        "confusion_matrix": matrix,
        "excluded_incomplete_pairs": incomplete_pairs,
        "excluded_out_of_range_pairs": out_of_range_pairs,
    }


def fleiss_kappa_multi_rater(items_labels: list[list[str]]) -> dict[str, Any]:
    """Compute Fleiss' kappa when all items share a constant rater count >= 2, else report unavailability."""
    valid_items = [[_norm_text(lbl) for lbl in row if _norm_text(lbl)] for row in items_labels]
    valid_items = [row for row in valid_items if len(row) >= 2]
    n_items = len(valid_items)
    if n_items < 2:
        return {
            "item_count": n_items,
            "raters_per_item": valid_items and len(valid_items[0]) or None,
            "fleiss_kappa": None,
            "observed_agreement": None,
            "expected_agreement": None,
            "unavailable_reason": "Fleiss' kappa requires at least two multi-rater items.",
        }
    counts_per_item = {len(row) for row in valid_items}
    if len(counts_per_item) != 1:
        return {
            "item_count": n_items,
            "raters_per_item": None,
            "fleiss_kappa": None,
            "observed_agreement": None,
            "expected_agreement": None,
            "unavailable_reason": "Variable rater count across items; Fleiss' kappa requires an identical number of raters per item.",
        }
    k = next(iter(counts_per_item))
    categories = sorted({lbl for row in valid_items for lbl in row})
    if not categories:
        return {
            "item_count": n_items,
            "raters_per_item": k,
            "fleiss_kappa": None,
            "observed_agreement": None,
            "expected_agreement": None,
            "unavailable_reason": "No valid category labels available.",
        }

    total_assignments = n_items * k
    cat_totals: Counter[str] = Counter(lbl for row in valid_items for lbl in row)
    p_e = sum((cat_totals[c] / total_assignments) ** 2 for c in categories)

    p_i_vals: list[float] = []
    for row in valid_items:
        counts = Counter(row)
        p_i = (sum(cnt * (cnt - 1) for cnt in counts.values())) / (k * (k - 1))
        p_i_vals.append(p_i)
    p_bar = sum(p_i_vals) / n_items
    denom = 1.0 - p_e
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return {
            "item_count": n_items,
            "raters_per_item": k,
            "fleiss_kappa": None,
            "observed_agreement": _safe_float(p_bar),
            "expected_agreement": _safe_float(p_e),
            "unavailable_reason": "Fleiss' kappa is undefined because expected agreement is 1.0 (degenerate class distribution).",
        }
    kappa = (p_bar - p_e) / denom
    return {
        "item_count": n_items,
        "raters_per_item": k,
        "fleiss_kappa": _safe_float(kappa),
        "observed_agreement": _safe_float(p_bar),
        "expected_agreement": _safe_float(p_e),
        "unavailable_reason": None,
    }


def error_set_agreement(paired_sets: list[tuple[set[str], set[str]]], *, universe: list[str] | None = None) -> dict[str, Any]:
    """Compute per-category binary Cohen's kappa and Jaccard similarity on multi-label error tag sets."""
    n = len(paired_sets)
    if n == 0:
        return {
            "paired_items": 0,
            "mean_jaccard": None,
            "mean_jaccard_non_empty": None,
            "exact_set_agreement": None,
            "per_category": {},
            "most_disagreed_categories": [],
        }

    cats = sorted(
        {*(universe or []), *(c for a, b in paired_sets for c in (a | b))}
    )
    jaccards_all: list[float] = []
    jaccards_non_empty: list[float] = []
    exact_sets = 0
    for sa, sb in paired_sets:
        if sa == sb:
            exact_sets += 1
        union = sa | sb
        if not union:
            jaccards_all.append(1.0)
        else:
            jac = len(sa & sb) / len(union)
            jaccards_all.append(jac)
            jaccards_non_empty.append(jac)

    per_category: dict[str, dict[str, Any]] = {}
    disagree_counts: list[tuple[str, int]] = []
    for cat in cats:
        bin_pairs = [("yes" if cat in sa else "no", "yes" if cat in sb else "no") for sa, sb in paired_sets]
        both_yes = sum(1 for a, b in bin_pairs if a == "yes" and b == "yes")
        both_no = sum(1 for a, b in bin_pairs if a == "no" and b == "no")
        only_one = sum(1 for a, b in bin_pairs if a != b)
        raw_acc = (both_yes + both_no) / n
        bin_stats = cohen_kappa_categorical(bin_pairs, labels=["yes", "no"])
        per_category[cat] = {
            "paired_items": n,
            "both_tagged": both_yes,
            "disagreement_count": only_one,
            "agreement_rate": _safe_float(raw_acc),
            "binary_kappa": bin_stats["cohen_kappa"],
            "kappa_unavailable_reason": bin_stats["kappa_unavailable_reason"],
        }
        if only_one > 0:
            disagree_counts.append((cat, only_one))

    disagree_counts.sort(key=lambda x: (-x[1], x[0]))
    return {
        "paired_items": n,
        "mean_jaccard": _safe_float(sum(jaccards_all) / len(jaccards_all)),
        "mean_jaccard_non_empty": _safe_float(
            sum(jaccards_non_empty) / len(jaccards_non_empty) if jaccards_non_empty else None
        ),
        "exact_set_agreement": _safe_float(exact_sets / n),
        "per_category": per_category,
        "most_disagreed_categories": [
            {"category": cat, "disagreement_count": cnt} for cat, cnt in disagree_counts
        ],
    }


def _eligible_annotation_sets(
    *,
    dataset_id: int | None = None,
    task_type: str | None = None,
    guideline_id: int | None = None,
    version_basis: str = "initial_independent",
) -> dict[str, Any]:
    """Select eligible independent human annotation records per example under the selected version basis."""
    if version_basis not in VERSION_BASES:
        raise ValueError(f"Version basis must be one of {VERSION_BASES}.")

    ex_clauses = ["is_demo = 0"]
    ex_args: list[Any] = []
    if dataset_id is not None:
        ex_clauses.append("dataset_id = ?")
        ex_args.append(int(dataset_id))
    if task_type is not None:
        ex_clauses.append("task_type = ?")
        ex_args.append(task_type)

    real_examples = rows(f"SELECT * FROM quality_examples WHERE {' AND '.join(ex_clauses)} ORDER BY id", tuple(ex_args))
    real_example_map = {int(ex["id"]): ex for ex in real_examples}
    demo_excluded = rows("SELECT COUNT(*) AS n FROM quality_examples WHERE is_demo = 1")[0]["n"]

    ann_rows = rows(
        """SELECT a.*, x.example_key, x.task_type, x.language, x.is_demo, x.dataset_id,
                  g.name AS guideline_name, g.version AS guideline_version, g.label_definitions_json
           FROM quality_annotations a
           JOIN quality_examples x ON x.id = a.example_id
           LEFT JOIN annotation_guidelines g ON g.id = a.guideline_id
           ORDER BY a.example_id ASC, a.version ASC, a.id ASC"""
    )

    diagnostics: dict[str, int] = {
        "total_real_examples": len(real_examples),
        "eligible_paired_examples": 0,
        "multi_rater_examples": 0,
        "eligible_all_examples": 0,
        "unpaired_examples": 0,
        "excluded_demo_records": int(demo_excluded),
        "excluded_ai_records": 0,
        "excluded_draft_records": 0,
        "excluded_rejected_records": 0,
        "excluded_invalid_records": 0,
        "excluded_unlinked_guideline_examples": 0,
        "excluded_mismatched_guideline_examples": 0,
        "duplicate_or_ambiguous_identities": 0,
    }

    by_ex_author: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in ann_rows:
        if row["is_demo"]:
            diagnostics["excluded_demo_records"] += 1
            continue
        eid = int(row["example_id"])
        if eid not in real_example_map:
            continue
        if row.get("source_origin", "human") != "human":
            diagnostics["excluded_ai_records"] += 1
            continue
        if row.get("status") != "complete":
            diagnostics["excluded_draft_records"] += 1
            continue
        if not isinstance(row.get("primary_label"), str) or not row["primary_label"].strip():
            diagnostics["excluded_invalid_records"] += 1
            continue
        norm_author = taxonomy.normalize_identity(row["annotator"])
        if not norm_author:
            diagnostics["excluded_invalid_records"] += 1
            continue
        row["norm_annotator"] = norm_author
        row["labels"] = _json_load(row.get("labels_json"), {})
        raw_errors = _json_load(row.get("error_categories_json"), [])
        row["canonical_error_categories"] = taxonomy.normalize_error_categories(
            [str(x) for x in raw_errors if isinstance(x, str) and taxonomy.is_supported_error_category(x)]
        )
        by_ex_author[eid][norm_author].append(row)

    selected_by_example: dict[int, list[dict[str, Any]]] = {}
    for eid, author_map in by_ex_author.items():
        picks: list[dict[str, Any]] = []
        for norm_author, versions in author_map.items():
            # Count repeated whitespace-variant identities or duplicate submissions as resolved collisions.
            raw_distinct = {v["annotator"] for v in versions}
            if len(raw_distinct) > 1:
                diagnostics["duplicate_or_ambiguous_identities"] += len(raw_distinct) - 1

            is_rejected = lambda r: (r.get("review_workflow_status") == "Rejected" or r.get("qa_status") == "rejected")
            if version_basis == "initial_independent":
                # First completed non-rejected submission; draft->complete correction_of does NOT disqualify initial work.
                eligible_versions = [v for v in versions if not is_rejected(v)]
                if not eligible_versions:
                    diagnostics["excluded_rejected_records"] += len(versions)
                    continue
                chosen = eligible_versions[0]
            else:
                # Latest eligible: latest completed non-rejected version; if the latest submission itself was rejected
                # and never corrected afterwards, exclude that annotator's rejected tail.
                latest_v = versions[-1]
                if is_rejected(latest_v):
                    diagnostics["excluded_rejected_records"] += 1
                    continue
                chosen = latest_v

            if guideline_id is not None and chosen.get("guideline_id") != guideline_id:
                continue
            picks.append(chosen)

        if not picks:
            continue
        if len(picks) == 1:
            diagnostics["unpaired_examples"] += 1
            continue
        gids = {p.get("guideline_id") for p in picks}
        if None in gids:
            diagnostics["excluded_unlinked_guideline_examples"] += 1
            continue
        if len(gids) > 1:
            diagnostics["excluded_mismatched_guideline_examples"] += 1
            continue

        picks.sort(key=lambda r: r["norm_annotator"])
        selected_by_example[eid] = picks
        diagnostics["eligible_all_examples"] += 1
        if len(picks) == 2:
            diagnostics["eligible_paired_examples"] += 1
        else:
            diagnostics["multi_rater_examples"] += 1

    return {
        "examples": real_example_map,
        "selected_by_example": selected_by_example,
        "diagnostics": diagnostics,
        "version_basis": version_basis,
    }


def _pair_reliability_breakdown(selected_by_example: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Compute pairwise agreement and Cohen's kappa per distinct annotator pair across 2+ rater items."""
    pair_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    display_names: dict[str, str] = {}
    total_pairs_observed = 0
    for eid, picks in selected_by_example.items():
        for rec in picks:
            display_names.setdefault(rec["norm_annotator"], " ".join(rec["annotator"].strip().split()))
        for a, b in itertools.combinations(picks, 2):
            total_pairs_observed += 1
            pair_buckets[(a["norm_annotator"], b["norm_annotator"])].append(
                {
                    "example_id": eid,
                    "a": a["primary_label"],
                    "b": b["primary_label"],
                    "guideline_id": a["guideline_id"],
                }
            )

    out: list[dict[str, Any]] = []
    for (ka, kb), items in sorted(pair_buckets.items(), key=lambda x: (-len(x[1]), x[0])):
        stats = cohen_kappa_categorical([(x["a"], x["b"]) for x in items])
        share = len(items) / total_pairs_observed if total_pairs_observed else 0.0
        warnings: list[str] = list(stats["warnings"])
        if len(pair_buckets) > 1 and share >= 0.75:
            warnings.append("This reviewer pair accounts for >= 75% of all shared pairs (unequal pair coverage).")
        out.append(
            {
                "annotator_a": display_names.get(ka, ka),
                "annotator_b": display_names.get(kb, kb),
                "shared_examples": stats["paired_examples"],
                "pair_coverage_share": _safe_float(share),
                "exact_agreement": stats["exact_agreement"],
                "cohen_kappa": stats["cohen_kappa"],
                "kappa_unavailable_reason": stats["kappa_unavailable_reason"],
                "disagreement_count": stats["disagreement_count"],
                "warnings": warnings,
                "self_reported_identity_notice": IDENTITY_DISCLAIMER,
            }
        )
    return out


def categorical_iaa_report(
    *,
    dataset_id: int | None = None,
    task_type: str | None = None,
    guideline_id: int | None = None,
    version_basis: str = "initial_independent",
) -> dict[str, Any]:
    """Compute full categorical, multi-rater, error-set, confusion-matrix, and reviewer-pair IAA."""
    eligible = _eligible_annotation_sets(
        dataset_id=dataset_id,
        task_type=task_type,
        guideline_id=guideline_id,
        version_basis=version_basis,
    )
    selected = eligible["selected_by_example"]
    diag = eligible["diagnostics"]

    by_guideline: dict[int, list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    for eid, picks in selected.items():
        by_guideline[int(picks[0]["guideline_id"])].append((eid, picks))

    guideline_groups: dict[str, dict[str, Any]] = {}
    for gid, items in by_guideline.items():
        sample_rec = items[0][1][0]
        defined_labels = list(_json_load(sample_rec.get("label_definitions_json"), {}).keys())
        two_rater_pairs = [(picks[0]["primary_label"], picks[1]["primary_label"]) for _, picks in items if len(picks) == 2]
        cat_stats = cohen_kappa_categorical(two_rater_pairs, labels=defined_labels or None)

        all_item_lists = [[p["primary_label"] for p in picks] for _, picks in items]
        fleiss = fleiss_kappa_multi_rater(all_item_lists)

        # Expanded all-pairs metrics (preserves 3+ rater items even when rater count varies across items).
        all_expanded_pairs = [
            (a["primary_label"], b["primary_label"])
            for _, picks in items
            for a, b in itertools.combinations(picks, 2)
        ]
        all_err_pairs = [
            (set(a["canonical_error_categories"]), set(b["canonical_error_categories"]))
            for _, picks in items
            for a, b in itertools.combinations(picks, 2)
        ]
        err_stats = error_set_agreement(all_err_pairs, universe=list(taxonomy.CANONICAL_ERROR_CODES))
        ambig_pairs = [
            ("yes" if a["is_ambiguous"] else "no", "yes" if b["is_ambiguous"] else "no")
            for _, picks in items
            for a, b in itertools.combinations(picks, 2)
        ]
        ambig_stats = cohen_kappa_categorical(ambig_pairs, labels=["yes", "no"])
        pair_breakdown = _pair_reliability_breakdown({eid: picks for eid, picks in items})
        mean_pair_agree = (
            _safe_float(sum(1 for a, b in all_expanded_pairs if _norm_text(a) == _norm_text(b)) / len(all_expanded_pairs))
            if all_expanded_pairs
            else None
        )
        valid_pair_kappas = [p["cohen_kappa"] for p in pair_breakdown if p["cohen_kappa"] is not None]
        mean_pair_kappa = (
            _safe_float(sum(valid_pair_kappas) / len(valid_pair_kappas))
            if valid_pair_kappas
            else None
        )

        guideline_groups[str(gid)] = {
            "guideline_id": gid,
            "guideline_name": sample_rec.get("guideline_name"),
            "guideline_version": sample_rec.get("guideline_version"),
            "eligible_items": len(items),
            "two_rater_items": len(two_rater_pairs),
            "multi_rater_items": sum(1 for _, picks in items if len(picks) >= 3),
            "total_reviewer_pairs": len(all_expanded_pairs),
            "categorical": cat_stats,
            "multi_rater": {
                **fleiss,
                "mean_pairwise_agreement": mean_pair_agree,
                "mean_pairwise_cohen_kappa": mean_pair_kappa,
                "total_reviewer_pairs": len(all_expanded_pairs),
            },
            "error_categories": err_stats,
            "ambiguity": {
                "exact_agreement": ambig_stats["exact_agreement"],
                "cohen_kappa": ambig_stats["cohen_kappa"],
                "unavailable_reason": ambig_stats["kappa_unavailable_reason"],
            },
            "reviewer_pairs": pair_breakdown,
        }

    # Overall summary ONLY pools Cohen's kappa & confusion matrix when a single guideline version is present.
    if len(guideline_groups) == 1:
        sole = next(iter(guideline_groups.values()))
        overall = dict(sole["categorical"])
        overall["multi_rater"] = sole["multi_rater"]
        overall["error_categories"] = sole["error_categories"]
    else:
        overall = cohen_kappa_categorical([])
        overall["multi_rater"] = fleiss_kappa_multi_rater([])
        overall["error_categories"] = error_set_agreement([])
        if len(guideline_groups) > 1:
            overall["kappa_unavailable_reason"] = (
                "Multiple guideline versions are present; inspect separate per-guideline agreement groups."
            )
        else:
            overall["kappa_unavailable_reason"] = (
                "No eligible human annotation pairs share a matching guideline version."
            )

    global_pairs = _pair_reliability_breakdown(selected)
    warnings: list[str] = list(overall.get("warnings", []))
    if not selected:
        warnings.append("No eligible completed human annotations exist yet; synthetic demos and AI suggestions are excluded.")
    if diag["excluded_mismatched_guideline_examples"]:
        warnings.append(
            f"{diag['excluded_mismatched_guideline_examples']} example(s) excluded due to mismatched guideline versions."
        )
    if diag["excluded_unlinked_guideline_examples"]:
        warnings.append(
            f"{diag['excluded_unlinked_guideline_examples']} example(s) excluded because guideline_id is unlinked."
        )
    if diag["excluded_rejected_records"]:
        warnings.append(
            f"{diag['excluded_rejected_records']} rejected human annotation record(s) excluded."
        )

    return {
        "version_basis": version_basis,
        "filters": {"dataset_id": dataset_id, "task_type": task_type, "guideline_id": guideline_id},
        "diagnostics": diag,
        "overall": overall,
        "by_guideline_version": guideline_groups,
        "reviewer_pairs": global_pairs,
        "warnings": list(dict.fromkeys(warnings)),
        "identity_disclaimer": IDENTITY_DISCLAIMER,
        "demo_excluded": True,
        "ai_excluded": True,
        "adjudications_excluded_from_iaa": True,
    }


def language_review_iaa_report(
    *,
    dataset_id: int | None = None,
    guideline_id: int | None = None,
    version_basis: str = "initial_independent",
) -> dict[str, Any]:
    """Compute ordinal linear/quadratic weighted kappa, MAE, and error-set agreement on Hindi-English reviews."""
    if version_basis not in VERSION_BASES:
        raise ValueError(f"Version basis must be one of {VERSION_BASES}.")

    all_lr = language_studio.history()
    diag: dict[str, int] = {
        "total_records_inspected": len(all_lr),
        "eligible_items": 0,
        "eligible_pairs": 0,
        "unpaired_items": 0,
        "excluded_demo_records": 0,
        "excluded_ai_records": 0,
        "excluded_draft_records": 0,
        "excluded_rejected_records": 0,
        "unlinked_guideline_pairs": 0,
    }

    by_key_author: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in sorted(all_lr, key=lambda r: (int(r["version"]), int(r["id"]))):
        if row.get("is_demo"):
            diag["excluded_demo_records"] += 1
            continue
        if dataset_id is not None and row.get("dataset_id") != dataset_id:
            continue
        if row.get("source_origin", "human") != "human":
            diag["excluded_ai_records"] += 1
            continue
        if row.get("status", "complete") != "complete":
            diag["excluded_draft_records"] += 1
            continue
        if guideline_id is not None and row.get("guideline_id") != guideline_id:
            continue

        norm_eval = taxonomy.normalize_identity(row["evaluator"])
        gid = row.get("guideline_id")
        if row.get("example_id") is not None:
            pair_key: tuple[Any, ...] = ("example", int(row["example_id"]), gid)
        else:
            pair_key = (
                "text",
                row["direction"],
                row["style"],
                gid,
                _norm_text(row["source_text"]),
                _norm_text(row["candidate_text"]),
            )
        row["norm_evaluator"] = norm_eval
        by_key_author[pair_key][norm_eval].append(row)

    paired_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pair_key, author_map in by_key_author.items():
        picks: list[dict[str, Any]] = []
        for _, versions in author_map.items():
            is_rej = lambda r: (r.get("review_workflow_status") == "Rejected" or r.get("qa_status") == "rejected")
            if version_basis == "initial_independent":
                valid = [v for v in versions if not is_rej(v)]
                if not valid:
                    diag["excluded_rejected_records"] += len(versions)
                    continue
                picks.append(valid[0])
            else:
                if is_rej(versions[-1]):
                    diag["excluded_rejected_records"] += 1
                    continue
                picks.append(versions[-1])

        if len(picks) < 2:
            if len(picks) == 1:
                diag["unpaired_items"] += 1
            continue
        picks.sort(key=lambda r: r["norm_evaluator"])
        diag["eligible_items"] += 1
        if picks[0].get("guideline_id") is None:
            diag["unlinked_guideline_pairs"] += 1
        for a, b in itertools.combinations(picks, 2):
            paired_records.append((a, b))
            diag["eligible_pairs"] += 1

    dimensions: dict[str, dict[str, Any]] = {}
    for dim in language_studio.ALL_RUBRIC_DIMENSIONS:
        score_pairs: list[tuple[int, int]] = []
        for a, b in paired_records:
            va = a["scores"].get(dim) if dim in language_studio.DIMENSIONS else a.get("extra_scores", {}).get(dim)
            vb = b["scores"].get(dim) if dim in language_studio.DIMENSIONS else b.get("extra_scores", {}).get(dim)
            if isinstance(va, int) and not isinstance(va, bool) and isinstance(vb, int) and not isinstance(vb, bool):
                score_pairs.append((va, vb))
        if not score_pairs and dim in language_studio.EXTRA_DIMENSIONS:
            continue
        lin = weighted_cohen_kappa(score_pairs, min_score=1, max_score=5, weight_scheme="linear")
        quad = weighted_cohen_kappa(score_pairs, min_score=1, max_score=5, weight_scheme="quadratic")
        dimensions[dim] = {
            "label": language_studio.ALL_LABELS.get(dim, dim),
            "paired_items": quad["paired_items"],
            "exact_agreement": quad["exact_agreement"],
            "adjacent_agreement": quad["adjacent_agreement"],
            "mae": quad["mae"],
            "linear_weighted_kappa": lin["weighted_kappa"],
            "quadratic_weighted_kappa": quad["weighted_kappa"],
            "unavailable_reason": quad["unavailable_reason"],
            "confusion_matrix": quad["confusion_matrix"],
        }

    sev_pairs: list[tuple[int, int]] = []
    for a, b in paired_records:
        sa = SEVERITY_LEVEL_SCORES.get(str(a.get("severity") or ""))
        sb = SEVERITY_LEVEL_SCORES.get(str(b.get("severity") or ""))
        if sa is not None and sb is not None:
            sev_pairs.append((sa, sb))
    sev_lin = weighted_cohen_kappa(sev_pairs, min_score=0, max_score=3, weight_scheme="linear")
    sev_quad = weighted_cohen_kappa(sev_pairs, min_score=0, max_score=3, weight_scheme="quadratic")
    severity_summary = {
        "levels": list(language_studio.SEVERITIES),
        "paired_items": sev_quad["paired_items"],
        "exact_agreement": sev_quad["exact_agreement"],
        "adjacent_agreement": sev_quad["adjacent_agreement"],
        "mae": sev_quad["mae"],
        "linear_weighted_kappa": sev_lin["weighted_kappa"],
        "quadratic_weighted_kappa": sev_quad["weighted_kappa"],
        "unavailable_reason": sev_quad["unavailable_reason"],
        "confusion_matrix": sev_quad["confusion_matrix"],
    }

    issue_sets = [
        (set(a.get("canonical_issue_categories") or []), set(b.get("canonical_issue_categories") or []))
        for a, b in paired_records
    ]
    issue_agreement = error_set_agreement(issue_sets, universe=list(taxonomy.CANONICAL_ERROR_CODES))

    warnings: list[str] = []
    if not paired_records:
        warnings.append("No eligible paired bilingual language reviews are available.")
    if diag["unlinked_guideline_pairs"]:
        warnings.append(
            f"{diag['unlinked_guideline_pairs']} paired language item(s) have no linked guideline_id; interpret agreement carefully."
        )

    return {
        "version_basis": version_basis,
        "diagnostics": diag,
        "dimensions": dimensions,
        "severity": severity_summary,
        "issue_categories": issue_agreement,
        "free_text_excluded": ["rationale", "evidence", "corrected_text", "reviewer_comments"],
        "warnings": warnings,
        "identity_disclaimer": IDENTITY_DISCLAIMER,
    }


def export_iaa_json(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2)


def export_iaa_jsonl(report: dict[str, Any]) -> str:
    records: list[dict[str, Any]] = []
    if "overall" in report:
        records.append(
            {
                "record_type": "categorical_summary",
                "version_basis": report.get("version_basis"),
                "diagnostics": report.get("diagnostics"),
                "exact_agreement": report["overall"].get("exact_agreement"),
                "cohen_kappa": report["overall"].get("cohen_kappa"),
                "warnings": report.get("warnings", []),
            }
        )
        for gid, grp in (report.get("by_guideline_version") or {}).items():
            records.append(
                {
                    "record_type": "guideline_group",
                    "guideline_id": gid,
                    "guideline_name": grp.get("guideline_name"),
                    "guideline_version": grp.get("guideline_version"),
                    "exact_agreement": grp["categorical"].get("exact_agreement"),
                    "cohen_kappa": grp["categorical"].get("cohen_kappa"),
                    "fleiss_kappa": grp["multi_rater"].get("fleiss_kappa"),
                }
            )
        for rp in report.get("reviewer_pairs") or []:
            records.append({"record_type": "reviewer_pair", **rp})
    if "dimensions" in report:
        for dim, dstats in report["dimensions"].items():
            records.append({"record_type": "ordinal_dimension", "dimension": dim, **dstats})
        records.append({"record_type": "ordinal_severity", **report.get("severity", {})})
    return "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records)


def export_iaa_csv(report: dict[str, Any]) -> str:
    """Export flattened, spreadsheet formula-safe IAA metrics to CSV."""
    output = io.StringIO()
    fields = [
        "section",
        "scope",
        "metric_key",
        "paired_items",
        "exact_agreement",
        "adjacent_agreement",
        "mae",
        "cohen_kappa",
        "linear_weighted_kappa",
        "quadratic_weighted_kappa",
        "fleiss_kappa",
        "disagreement_count",
        "notes",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()

    def write_row(data: dict[str, Any]) -> None:
        writer.writerow(safe_csv_row({f: data.get(f, "") for f in fields}))

    if "overall" in report:
        ov = report["overall"]
        write_row(
            {
                "section": "categorical_overall",
                "scope": report.get("version_basis", ""),
                "metric_key": "primary_label",
                "paired_items": ov.get("paired_examples", 0),
                "exact_agreement": ov.get("exact_agreement"),
                "cohen_kappa": ov.get("cohen_kappa"),
                "fleiss_kappa": (ov.get("multi_rater") or {}).get("fleiss_kappa"),
                "disagreement_count": ov.get("disagreement_count", 0),
                "notes": ov.get("kappa_unavailable_reason") or "",
            }
        )
        for rp in report.get("reviewer_pairs") or []:
            write_row(
                {
                    "section": "reviewer_pair",
                    "scope": f"{rp['annotator_a']} vs {rp['annotator_b']}",
                    "metric_key": "primary_label",
                    "paired_items": rp["shared_examples"],
                    "exact_agreement": rp["exact_agreement"],
                    "cohen_kappa": rp["cohen_kappa"],
                    "disagreement_count": rp["disagreement_count"],
                    "notes": rp.get("kappa_unavailable_reason") or "",
                }
            )
    if "dimensions" in report:
        for dim, ds in report["dimensions"].items():
            write_row(
                {
                    "section": "language_ordinal",
                    "scope": dim,
                    "metric_key": ds.get("label", dim),
                    "paired_items": ds.get("paired_items", 0),
                    "exact_agreement": ds.get("exact_agreement"),
                    "adjacent_agreement": ds.get("adjacent_agreement"),
                    "mae": ds.get("mae"),
                    "linear_weighted_kappa": ds.get("linear_weighted_kappa"),
                    "quadratic_weighted_kappa": ds.get("quadratic_weighted_kappa"),
                    "notes": ds.get("unavailable_reason") or "",
                }
            )
        sev = report.get("severity") or {}
        write_row(
            {
                "section": "language_severity",
                "scope": "severity_4_level",
                "metric_key": "severity",
                "paired_items": sev.get("paired_items", 0),
                "exact_agreement": sev.get("exact_agreement"),
                "adjacent_agreement": sev.get("adjacent_agreement"),
                "mae": sev.get("mae"),
                "linear_weighted_kappa": sev.get("linear_weighted_kappa"),
                "quadratic_weighted_kappa": sev.get("quadratic_weighted_kappa"),
                "notes": sev.get("unavailable_reason") or "",
            }
        )
    return output.getvalue()


def export_confusion_matrix_csv(report: dict[str, Any]) -> str:
    """Export confusion matrix counts and row-normalized percentages with CSV formula safety."""
    output = io.StringIO()
    cm = ((report.get("overall") or {}).get("confusion_matrix")) or {}
    labels = cm.get("labels") or []
    counts = cm.get("counts") or {}
    row_norm = cm.get("row_normalized") or {}
    fields = ["actual_label", "predicted_label", "count", "row_percentage"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row_lbl in labels:
        for col_lbl in labels:
            writer.writerow(
                safe_csv_row(
                    {
                        "actual_label": row_lbl,
                        "predicted_label": col_lbl,
                        "count": (counts.get(row_lbl) or {}).get(col_lbl, 0),
                        "row_percentage": (row_norm.get(row_lbl) or {}).get(col_lbl, 0.0),
                    }
                )
            )
    return output.getvalue()


def export_confusion_matrix_json(report: dict[str, Any]) -> str:
    overall = report.get("overall") or {}
    payload = {
        "version_basis": report.get("version_basis"),
        "confusion_matrix": overall.get("confusion_matrix") or {},
        "per_label": overall.get("per_label") or {},
        "most_frequent_disagreements": overall.get("most_frequent_disagreements") or [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_reviewer_pairs_csv(report: dict[str, Any]) -> str:
    """Export reviewer-pair reliability comparisons with CSV formula safety."""
    output = io.StringIO()
    fields = [
        "annotator_a",
        "annotator_b",
        "shared_examples",
        "pair_coverage_share",
        "exact_agreement",
        "cohen_kappa",
        "kappa_unavailable_reason",
        "disagreement_count",
        "warnings",
        "self_reported_identity_notice",
    ]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for rp in report.get("reviewer_pairs") or []:
        writer.writerow(
            safe_csv_row(
                {
                    **rp,
                    "warnings": "; ".join(rp.get("warnings") or []),
                }
            )
        )
    return output.getvalue()


def export_reviewer_pairs_json(report: dict[str, Any]) -> str:
    payload = {
        "version_basis": report.get("version_basis"),
        "identity_disclaimer": report.get("identity_disclaimer", IDENTITY_DISCLAIMER),
        "reviewer_pairs": report.get("reviewer_pairs") or [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
