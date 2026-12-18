"""Blinded calibration exercises, reliability analytics, longitudinal tracking, and cohort comparison."""
from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from typing import Any

from aitel import iaa_reliability, taxonomy, training_ops
from aitel.csv_safety import safe_csv_row
from aitel.db import audit_in, connection, rows


def _canonical(value: Any) -> str:
    if isinstance(value, dict) and set(value) == {"label"}:
        value = value["label"]
    if isinstance(value, str):
        return " ".join(value.strip().casefold().split())
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _display_label(value: Any) -> str:
    if isinstance(value, dict) and set(value) == {"label"}:
        value = value["label"]
    if isinstance(value, str):
        return " ".join(value.strip().split())
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _try_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _load(raw: str | None, default: Any) -> Any:
    try:
        return json.loads(raw) if isinstance(raw, str) else default
    except (TypeError, json.JSONDecodeError):
        return default


def configure_pass_thresholds(
    version_id: int,
    actor: str,
    *,
    accuracy_threshold: float | None = None,
    kappa_threshold: float | None = None,
) -> dict[str, Any]:
    """Configure optional deterministic pass/remediation thresholds for a golden dataset version."""
    operator = " ".join(actor.strip().split()) if isinstance(actor, str) else ""
    if not operator:
        raise ValueError("Operator label is required to update calibration thresholds.")
    for name, val in (("accuracy threshold", accuracy_threshold), ("kappa threshold", kappa_threshold)):
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= float(val) <= 1.0:
                raise ValueError(f"{name.title()} must be between 0.0 and 1.0.")
    with connection() as c:
        ver = c.execute("SELECT id, dataset_id FROM golden_dataset_versions WHERE id=?", (version_id,)).fetchone()
        if not ver:
            raise ValueError("Golden dataset version was not found.")
        c.execute(
            """UPDATE golden_dataset_versions
               SET calibration_pass_threshold = ?, calibration_kappa_threshold = ?
               WHERE id = ?""",
            (
                float(accuracy_threshold) if accuracy_threshold is not None else None,
                float(kappa_threshold) if kappa_threshold is not None else None,
                version_id,
            ),
        )
        audit_in(
            c,
            operator,
            "configured_calibration_thresholds",
            "golden_dataset_version",
            version_id,
            {"accuracy_threshold": accuracy_threshold, "kappa_threshold": kappa_threshold},
        )
    return {
        "version_id": int(version_id),
        "accuracy_threshold": float(accuracy_threshold) if accuracy_threshold is not None else None,
        "kappa_threshold": float(kappa_threshold) if kappa_threshold is not None else None,
    }


def _compute_calibration_metrics(
    targets: list[tuple[Any, Any]],
    *,
    accuracy_threshold: float | None = None,
    kappa_threshold: float | None = None,
    demo_only: bool = False,
) -> dict[str, Any]:
    """Compute accuracy, Cohen's kappa, ordinal weighted kappa, confusion matrix, and macro/weighted F1."""
    total = len(targets)
    if total == 0:
        return {
            "correct_count": 0,
            "total_count": 0,
            "accuracy": None,
            "cohen_kappa": None,
            "kappa_unavailable_reason": "No calibration items submitted.",
            "ordinal_applicable": False,
            "linear_weighted_kappa": None,
            "quadratic_weighted_kappa": None,
            "macro_f1": None,
            "weighted_f1": None,
            "per_reference_label": {},
            "confusion_matrix": {},
            "confusion_matrix_structured": {"labels": [], "counts": {}, "row_normalized": {}},
            "thresholds": {
                "accuracy_threshold": accuracy_threshold,
                "kappa_threshold": kappa_threshold,
                "threshold_configured": accuracy_threshold is not None or kappa_threshold is not None,
                "passed": None,
                "status_label": "Insufficient data",
            },
            "warnings": ["No calibration items available."],
            "demo_only": demo_only,
        }

    pairs_disp: list[tuple[str, str]] = []
    correct = 0
    by_label = defaultdict(lambda: [0, 0])
    confusion = defaultdict(Counter)
    gold_ints: list[int] = []
    pred_ints: list[int] = []
    all_int = True

    for pred_raw, gold_raw in targets:
        g_can = _canonical(gold_raw)
        p_can = _canonical(pred_raw)
        g_disp = _display_label(gold_raw) or g_can
        p_disp = _display_label(pred_raw) or p_can
        is_ok = int(g_can == p_can)
        correct += is_ok
        by_label[g_can][1] += 1
        by_label[g_can][0] += is_ok
        confusion[g_can][p_can] += 1
        pairs_disp.append((g_disp, p_disp))

        gi = _try_int(gold_raw if not (isinstance(gold_raw, dict) and set(gold_raw) == {"label"}) else gold_raw["label"])
        pi = _try_int(pred_raw if not (isinstance(pred_raw, dict) and set(pred_raw) == {"label"}) else pred_raw["label"])
        if gi is not None and pi is not None:
            gold_ints.append(gi)
            pred_ints.append(pi)
        else:
            all_int = False

    accuracy = correct / total
    cat = iaa_reliability.cohen_kappa_categorical(pairs_disp)

    # Macro & Weighted F1 across gold classes present (support_a > 0).
    gold_classes = [stats for stats in cat["per_label"].values() if stats["support_a"] > 0]
    f1_values = [stats["f1"] for stats in gold_classes if stats["f1"] is not None]
    macro_f1 = round(sum(f1_values) / len(gold_classes), 4) if len(gold_classes) == len(f1_values) and gold_classes else None
    total_gold_support = sum(stats["support_a"] for stats in gold_classes)
    weighted_f1 = (
        round(
            sum(float(stats["f1"]) * stats["support_a"] for stats in gold_classes if stats["f1"] is not None) / total_gold_support,
            4,
        )
        if total_gold_support and all(stats["f1"] is not None for stats in gold_classes)
        else None
    )

    # Weighted kappa when all gold & prediction labels sit on an ordinal integer range.
    ordinal_applicable = False
    lin_kw: float | None = None
    quad_kw: float | None = None
    if all_int and gold_ints and len(gold_ints) == total:
        lo = min(min(gold_ints), min(pred_ints))
        hi = max(max(gold_ints), max(pred_ints))
        if hi > lo:
            ordinal_applicable = True
            ordinal_pairs = list(zip(gold_ints, pred_ints))
            lin_kw = iaa_reliability.weighted_cohen_kappa(ordinal_pairs, min_score=lo, max_score=hi, weight_scheme="linear")["weighted_kappa"]
            quad_kw = iaa_reliability.weighted_cohen_kappa(ordinal_pairs, min_score=lo, max_score=hi, weight_scheme="quadratic")["weighted_kappa"]

    # Configurable pass thresholds (deterministic evaluation; never AI-determined).
    has_acc_thr = accuracy_threshold is not None
    has_kap_thr = kappa_threshold is not None
    passed: bool | None = None
    status_label = "No threshold configured"
    if has_acc_thr or has_kap_thr:
        if has_kap_thr and cat["cohen_kappa"] is None:
            passed = None
            status_label = "Pending (kappa undefined / insufficient data)"
        else:
            acc_ok = True if not has_acc_thr else (accuracy >= float(accuracy_threshold))
            kap_ok = True if not has_kap_thr else (float(cat["cohen_kappa"]) >= float(kappa_threshold))
            passed = bool(acc_ok and kap_ok)
            status_label = "Pass" if passed else "Needs Remediation"

    per_ref_enriched: dict[str, dict[str, Any]] = {}
    for g_can, vals in by_label.items():
        # Match enriched precision/recall/F1 from categorical summary.
        matched = next(
            (st for lbl, st in cat["per_label"].items() if _canonical(lbl) == g_can),
            {},
        )
        per_ref_enriched[g_can] = {
            "correct": vals[0],
            "total": vals[1],
            "accuracy": vals[0] / vals[1] if vals[1] else None,
            "precision": matched.get("precision"),
            "recall": matched.get("recall"),
            "f1": matched.get("f1"),
        }

    warnings = list(cat["warnings"])
    if demo_only:
        warnings.append("Demo-only golden version (approved_demo): excluded from production evaluator metrics.")

    return {
        "correct_count": correct,
        "total_count": total,
        "accuracy": round(accuracy, 4),
        "cohen_kappa": cat["cohen_kappa"],
        "kappa_unavailable_reason": cat["kappa_unavailable_reason"],
        "ordinal_applicable": ordinal_applicable,
        "linear_weighted_kappa": lin_kw,
        "quadratic_weighted_kappa": quad_kw,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_reference_label": per_ref_enriched,
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "confusion_matrix_structured": cat["confusion_matrix"],
        "thresholds": {
            "accuracy_threshold": accuracy_threshold,
            "kappa_threshold": kappa_threshold,
            "threshold_configured": has_acc_thr or has_kap_thr,
            "passed": passed,
            "status_label": status_label,
        },
        "warnings": list(dict.fromkeys(warnings)),
        "demo_only": demo_only,
    }


def start_attempt(evaluator_name: str, version_id: int, identity_type: str = "named_label") -> int:
    with connection() as c:
        version = c.execute("SELECT * FROM golden_dataset_versions WHERE id=?", (version_id,)).fetchone()
        if not version or version["status"] not in {"approved", "approved_demo"}:
            raise ValueError("Calibration requires an approved dataset version.")
        examples = c.execute(
            "SELECT id FROM golden_version_examples WHERE version_id=? ORDER BY example_key",
            (version_id,),
        ).fetchall()
        if not examples:
            raise ValueError("Calibration version contains no examples.")
        unlabeled = c.execute(
            "SELECT COUNT(*) FROM golden_version_examples WHERE version_id=? AND json_type(reference_label_json)='null'",
            (version_id,),
        ).fetchone()[0]
        if unlabeled:
            raise ValueError("Calibration requires reference labels for every example; benchmark cases may have optional references.")
        evaluator_id = training_ops._ensure(c, evaluator_name, identity_type)
        number = int(
            c.execute(
                "SELECT COALESCE(MAX(attempt_number),0)+1 FROM calibration_attempts WHERE evaluator_id=? AND version_id=?",
                (evaluator_id, version_id),
            ).fetchone()[0]
        )
        cur = c.execute(
            "INSERT INTO calibration_attempts(evaluator_id,version_id,attempt_number) VALUES(?,?,?)",
            (evaluator_id, version_id, number),
        )
        aid = int(cur.lastrowid)
        for example in examples:
            c.execute(
                "INSERT INTO calibration_responses(attempt_id,version_example_id) VALUES(?,?)",
                (aid, int(example["id"])),
            )
        audit_in(c, evaluator_name.strip(), "started", "calibration_attempt", aid, {"version_id": version_id, "attempt_number": number})
    return aid


def _base(attempt_id: int) -> dict[str, Any] | None:
    data = rows(
        """SELECT a.*, e.display_name AS evaluator_name, e.evaluator_key,
                  v.version_number, v.status AS version_status, v.guideline_text, v.label_schema_json,
                  v.calibration_pass_threshold, v.calibration_kappa_threshold,
                  d.name AS dataset_name, d.category, d.id AS dataset_id
           FROM calibration_attempts a
           JOIN evaluator_profiles e ON e.id = a.evaluator_id
           JOIN golden_dataset_versions v ON v.id = a.version_id
           JOIN golden_datasets d ON d.id = v.dataset_id
           WHERE a.id = ?""",
        (attempt_id,),
    )
    if not data:
        return None
    x = data[0]
    x["score"] = _load(x.pop("score_json"), {})
    x["label_schema"] = _load(x.pop("label_schema_json"), {})
    return x


def attempt(attempt_id: int, *, show_feedback: bool = False, record_review: bool = False) -> dict[str, Any] | None:
    base = _base(attempt_id)
    if not base:
        return None
    if show_feedback and base["status"] == "in_progress":
        raise ValueError("Reference labels remain hidden until all answers are submitted.")
    if show_feedback and record_review and base["status"] == "submitted":
        with connection() as c:
            c.execute("UPDATE calibration_attempts SET status='reviewed' WHERE id=? AND status='submitted'", (attempt_id,))
            audit_in(c, base["evaluator_name"], "reviewed_feedback", "calibration_attempt", attempt_id, {"version_id": base["version_id"]})
        base = _base(attempt_id)
    data = rows(
        """SELECT r.id AS response_id, r.answer_json, r.notes, r.submitted_at,
                  e.id AS version_example_id, e.example_key, e.input_text, e.reference_label_json,
                  e.evidence, e.explanation, e.provenance_type, e.provenance_details
           FROM calibration_responses r
           JOIN golden_version_examples e ON e.id = r.version_example_id
           WHERE r.attempt_id = ?
           ORDER BY e.example_key""",
        (attempt_id,),
    )
    examples = []
    for x in data:
        row = {k: x[k] for k in ("response_id", "answer_json", "notes", "submitted_at", "version_example_id", "example_key", "input_text")}
        row["answer"] = _load(row.pop("answer_json"), None)
        if show_feedback:
            ref_val = _load(x["reference_label_json"], None)
            row.update(
                {
                    "reference_label": ref_val,
                    "evidence": x["evidence"],
                    "reference_explanation": x["explanation"],
                    "provenance_type": x["provenance_type"],
                    "provenance_details": x["provenance_details"],
                    "correct": (_canonical(row["answer"]) == _canonical(ref_val)) if row["answer"] is not None else False,
                }
            )
        examples.append(row)
    base["examples"] = examples
    return base


def submit(
    attempt_id: int,
    answers: dict[int, dict[str, str]],
    *,
    accuracy_threshold: float | None = None,
    kappa_threshold: float | None = None,
) -> dict[str, Any]:
    base = _base(attempt_id)
    if not base or base["status"] != "in_progress":
        raise ValueError("Calibration attempt is not accepting answers.")
    required = {x["response_id"] for x in attempt(attempt_id)["examples"]}
    if not isinstance(answers, dict) or set(answers) != required:
        raise ValueError("Submit exactly one answer for every calibration example.")
    normalized = {}
    for rid, payload in answers.items():
        answer = payload.get("answer") if isinstance(payload, dict) else None
        note = payload.get("notes", "") if isinstance(payload, dict) else ""
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 10000:
            raise ValueError("Each calibration label is required and must be under 10,000 characters.")
        try:
            value = json.loads(answer)
        except json.JSONDecodeError:
            value = answer.strip()
        normalized[rid] = (json.dumps(value, ensure_ascii=False, sort_keys=True), str(note or "").strip()[:5000])

    eff_acc_thr = accuracy_threshold if accuracy_threshold is not None else base.get("calibration_pass_threshold")
    eff_kap_thr = kappa_threshold if kappa_threshold is not None else base.get("calibration_kappa_threshold")

    with connection() as c:
        for rid, (answer, note) in normalized.items():
            c.execute(
                "UPDATE calibration_responses SET answer_json=?, notes=?, submitted_at=CURRENT_TIMESTAMP WHERE id=? AND attempt_id=?",
                (answer, note, rid, attempt_id),
            )
        targets = c.execute(
            """SELECT r.answer_json, e.reference_label_json
               FROM calibration_responses r
               JOIN golden_version_examples e ON e.id = r.version_example_id
               WHERE r.attempt_id = ?
               ORDER BY e.example_key""",
            (attempt_id,),
        ).fetchall()
        parsed_targets = [(_load(x["answer_json"], None), _load(x["reference_label_json"], None)) for x in targets]
        result = _compute_calibration_metrics(
            parsed_targets,
            accuracy_threshold=eff_acc_thr,
            kappa_threshold=eff_kap_thr,
            demo_only=(base["version_status"] == "approved_demo"),
        )
        c.execute(
            "UPDATE calibration_attempts SET status='submitted', score_json=?, submitted_at=CURRENT_TIMESTAMP WHERE id=? AND status='in_progress'",
            (json.dumps(result, ensure_ascii=False), attempt_id),
        )
        audit_in(
            c,
            base["evaluator_name"],
            "submitted",
            "calibration_attempt",
            attempt_id,
            {
                "version_id": base["version_id"],
                "correct_count": result["correct_count"],
                "total_count": result["total_count"],
                "accuracy": result["accuracy"],
                "cohen_kappa": result["cohen_kappa"],
                "macro_f1": result["macro_f1"],
                "demo_only": result["demo_only"],
            },
        )
    return {
        "attempt_id": attempt_id,
        "score": result,
        "dataset_version": base["version_number"],
        "dataset_name": base["dataset_name"],
        "dataset_status": base["version_status"],
    }


def history(evaluator_id: int | None = None, *, include_demo: bool = True) -> list[dict[str, Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    if evaluator_id is not None:
        clauses.append("a.evaluator_id = ?")
        args.append(evaluator_id)
    if not include_demo:
        clauses.append("v.status = 'approved'")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    q = f"""SELECT a.*, e.display_name, e.evaluator_key, v.version_number, v.status AS version_status,
                   v.calibration_pass_threshold, v.calibration_kappa_threshold,
                   d.name AS dataset_name, d.category
            FROM calibration_attempts a
            JOIN evaluator_profiles e ON e.id = a.evaluator_id
            JOIN golden_dataset_versions v ON v.id = a.version_id
            JOIN golden_datasets d ON d.id = v.dataset_id
            {where}
            ORDER BY a.id DESC"""
    data = rows(q, tuple(args))
    for x in data:
        x["score"] = _load(x.pop("score_json"), {})
    return data


def report(attempt_id: int, *, reveal: bool = True) -> dict[str, Any]:
    item = attempt(attempt_id, show_feedback=reveal)
    if not item:
        raise ValueError("Calibration attempt not found.")
    return item


def longitudinal_progress(
    evaluator_name: str,
    version_id: int | None = None,
    *,
    include_demo: bool = True,
) -> dict[str, Any]:
    """Return ordered attempt history and score deltas across repeated calibration exercises."""
    key = taxonomy.normalize_identity(evaluator_name)
    if not key:
        raise ValueError("Evaluator label is required.")
    clauses = ["e.evaluator_key = ?", "a.status IN ('submitted', 'reviewed')"]
    args: list[Any] = [key]
    if version_id is not None:
        clauses.append("a.version_id = ?")
        args.append(int(version_id))
    if not include_demo:
        clauses.append("v.status = 'approved'")

    attempts = rows(
        f"""SELECT a.*, e.display_name, v.version_number, v.status AS version_status, d.name AS dataset_name
            FROM calibration_attempts a
            JOIN evaluator_profiles e ON e.id = a.evaluator_id
            JOIN golden_dataset_versions v ON v.id = a.version_id
            JOIN golden_datasets d ON d.id = v.dataset_id
            WHERE {' AND '.join(clauses)}
            ORDER BY a.version_id ASC, a.attempt_number ASC, a.id ASC""",
        tuple(args),
    )

    prev_by_ver: dict[int, dict[str, Any]] = {}
    timeline: list[dict[str, Any]] = []
    for row in attempts:
        sc = _load(row.pop("score_json"), {})
        vid = int(row["version_id"])
        acc = sc.get("accuracy")
        kap = sc.get("cohen_kappa")
        mf1 = sc.get("macro_f1")
        prev = prev_by_ver.get(vid)
        acc_delta = round(acc - prev["accuracy"], 4) if (prev and acc is not None and prev.get("accuracy") is not None) else None
        kap_delta = round(kap - prev["cohen_kappa"], 4) if (prev and kap is not None and prev.get("cohen_kappa") is not None) else None
        f1_delta = round(mf1 - prev["macro_f1"], 4) if (prev and mf1 is not None and prev.get("macro_f1") is not None) else None
        entry = {
            "attempt_id": int(row["id"]),
            "version_id": vid,
            "dataset_name": row["dataset_name"],
            "version_number": int(row["version_number"]),
            "version_status": row["version_status"],
            "demo_only": row["version_status"] == "approved_demo",
            "attempt_number": int(row["attempt_number"]),
            "submitted_at": row["submitted_at"],
            "accuracy": acc,
            "cohen_kappa": kap,
            "macro_f1": mf1,
            "weighted_f1": sc.get("weighted_f1"),
            "passed": (sc.get("thresholds") or {}).get("passed"),
            "status_label": (sc.get("thresholds") or {}).get("status_label"),
            "accuracy_delta": acc_delta,
            "kappa_delta": kap_delta,
            "macro_f1_delta": f1_delta,
        }
        prev_by_ver[vid] = entry
        timeline.append(entry)

    return {
        "evaluator": attempts[0]["display_name"] if attempts else " ".join(evaluator_name.strip().split()),
        "attempt_count": len(timeline),
        "attempts": timeline,
        "demo_excluded": not include_demo,
    }


def evaluator_cohort_comparison(version_id: int) -> dict[str, Any]:
    """Compare evaluators who completed the exact same approved dataset version."""
    ver_rows = rows(
        """SELECT v.*, d.name AS dataset_name, d.category
           FROM golden_dataset_versions v
           JOIN golden_datasets d ON d.id = v.dataset_id
           WHERE v.id = ?""",
        (version_id,),
    )
    if not ver_rows:
        raise ValueError("Golden dataset version was not found.")
    ver = ver_rows[0]
    if ver["status"] not in {"approved", "approved_demo"}:
        raise ValueError("Cohort comparison requires an approved immutable dataset version.")

    submitted = rows(
        """SELECT a.*, e.display_name, e.evaluator_key
           FROM calibration_attempts a
           JOIN evaluator_profiles e ON e.id = a.evaluator_id
           WHERE a.version_id = ? AND a.status IN ('submitted', 'reviewed')
           ORDER BY a.attempt_number DESC, a.id DESC""",
        (version_id,),
    )
    latest_by_eval: dict[str, dict[str, Any]] = {}
    first_by_eval: dict[str, dict[str, Any]] = {}
    counts_by_eval: Counter[str] = Counter()
    for row in submitted:
        key = row["evaluator_key"]
        counts_by_eval[key] += 1
        latest_by_eval.setdefault(key, row)
        first_by_eval[key] = row  # reverse order -> last visited is attempt #1

    evaluators_summary: list[dict[str, Any]] = []
    # Also gather latest submitted answers per example across evaluators to assess cohort peer consistency.
    answers_by_example: dict[int, list[str]] = defaultdict(list)
    for key, row in sorted(latest_by_eval.items(), key=lambda x: x[1]["display_name"].casefold()):
        sc = _load(row.get("score_json"), {})
        first_sc = _load(first_by_eval[key].get("score_json"), {})
        resp_rows = rows(
            "SELECT version_example_id, answer_json FROM calibration_responses WHERE attempt_id=?",
            (int(row["id"]),),
        )
        for rr in resp_rows:
            ans = _display_label(_load(rr["answer_json"], ""))
            if ans:
                answers_by_example[int(rr["version_example_id"])].append(ans)
        evaluators_summary.append(
            {
                "evaluator": row["display_name"],
                "latest_attempt_id": int(row["id"]),
                "attempt_count": counts_by_eval[key],
                "latest_accuracy": sc.get("accuracy"),
                "latest_cohen_kappa": sc.get("cohen_kappa"),
                "latest_macro_f1": sc.get("macro_f1"),
                "latest_weighted_f1": sc.get("weighted_f1"),
                "initial_accuracy": first_sc.get("accuracy"),
                "passed": (sc.get("thresholds") or {}).get("passed"),
                "status_label": (sc.get("thresholds") or {}).get("status_label"),
            }
        )

    cohort_fleiss = (
        iaa_reliability.fleiss_kappa_multi_rater(list(answers_by_example.values()))
        if len(latest_by_eval) >= 2
        else {"fleiss_kappa": None, "unavailable_reason": "At least two evaluators are required for cohort agreement."}
    )
    return {
        "version_id": int(version_id),
        "dataset_name": ver["dataset_name"],
        "version_number": int(ver["version_number"]),
        "version_status": ver["status"],
        "demo_only": ver["status"] == "approved_demo",
        "accuracy_threshold": ver.get("calibration_pass_threshold"),
        "kappa_threshold": ver.get("calibration_kappa_threshold"),
        "evaluator_count": len(evaluators_summary),
        "evaluators": evaluators_summary,
        "cohort_fleiss_kappa": cohort_fleiss.get("fleiss_kappa"),
        "cohort_agreement_reason": cohort_fleiss.get("unavailable_reason"),
    }


def export_calibration_csv(*, include_demo: bool = True) -> str:
    """Export calibration attempts and summary metrics with CSV formula safety."""
    items = history(include_demo=include_demo)
    output = io.StringIO()
    fields = [
        "attempt_id",
        "evaluator",
        "dataset_name",
        "version_number",
        "version_status",
        "attempt_number",
        "status",
        "correct_count",
        "total_count",
        "accuracy",
        "cohen_kappa",
        "macro_f1",
        "weighted_f1",
        "threshold_status",
        "submitted_at",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for x in items:
        sc = x.get("score") or {}
        thr = sc.get("thresholds") or {}
        writer.writerow(
            safe_csv_row(
                {
                    "attempt_id": x["id"],
                    "evaluator": x["display_name"],
                    "dataset_name": x["dataset_name"],
                    "version_number": x["version_number"],
                    "version_status": x["version_status"],
                    "attempt_number": x["attempt_number"],
                    "status": x["status"],
                    "correct_count": sc.get("correct_count", ""),
                    "total_count": sc.get("total_count", ""),
                    "accuracy": sc.get("accuracy", ""),
                    "cohen_kappa": sc.get("cohen_kappa", ""),
                    "macro_f1": sc.get("macro_f1", ""),
                    "weighted_f1": sc.get("weighted_f1", ""),
                    "threshold_status": thr.get("status_label", ""),
                    "submitted_at": x.get("submitted_at") or "",
                }
            )
        )
    return output.getvalue()


def export_calibration_json(*, include_demo: bool = True) -> str:
    return json.dumps(history(include_demo=include_demo), ensure_ascii=False, indent=2)
