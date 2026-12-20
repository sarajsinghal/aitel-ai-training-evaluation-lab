"""Inter-rater and exploratory Bradley-Terry analysis for preference datasets."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from aitel import iaa_reliability, preference_datasets
from aitel.db import rows

MIN_DECISIVE_COMPARISONS = 10


def _bradley_terry(records: list[dict[str, Any]], min_comparisons: int) -> dict[str, Any]:
    wins: dict[str, float] = defaultdict(float)
    pair_counts: dict[tuple[str, str], float] = defaultdict(float)
    decisive = 0
    for record in records:
        if record["qa_status"] == "rejected" or record["provenance_type"] == "synthetic_demo":
            continue
        model_a, model_b = record["model_a"].strip(), record["model_b"].strip()
        if not model_a or not model_b or model_a == model_b:
            continue
        if record["preferred_response"] not in {"A", "B"}:
            continue
        pair = tuple(sorted((model_a, model_b)))
        pair_counts[pair] += 1
        wins[model_a if record["preferred_response"] == "A" else model_b] += 1
        decisive += 1
    models = sorted({model for pair in pair_counts for model in pair})
    if decisive < min_comparisons or len(models) < 2:
        return {"status": "insufficient_data", "decisive_comparisons": decisive, "rankings": [],
                "warning": f"At least {min_comparisons} decisive, model-identified comparisons are required."}
    adjacency = {model: set() for model in models}
    for left, right in pair_counts:
        adjacency[left].add(right)
        adjacency[right].add(left)
    reached = set()
    stack = [models[0]]
    while stack:
        current = stack.pop()
        if current in reached:
            continue
        reached.add(current)
        stack.extend(adjacency[current] - reached)
    if len(reached) != len(models):
        return {"status": "disconnected_comparison_graph", "decisive_comparisons": decisive,
                "rankings": [], "warning": "Model comparisons do not form one connected graph; a global ranking is not identifiable."}

    # Half-win smoothing avoids zero-strength boundary estimates for undefeated or winless models.
    smoothed_wins = {model: wins[model] + 0.5 for model in models}
    smoothed_counts = {pair: count + 1.0 for pair, count in pair_counts.items()}
    abilities = {model: 1.0 for model in models}
    for _ in range(10000):
        updated: dict[str, float] = {}
        for model in models:
            denominator = 0.0
            for other in models:
                if model == other:
                    continue
                pair = tuple(sorted((model, other)))
                games = smoothed_counts.get(pair, 0.0)
                if games:
                    denominator += games / (abilities[model] + abilities[other])
            updated[model] = smoothed_wins[model] / denominator if denominator else abilities[model]
        scale = math.exp(sum(math.log(max(value, 1e-12)) for value in updated.values()) / len(updated))
        updated = {model: value / scale for model, value in updated.items()}
        change = max(abs(updated[model] - abilities[model]) for model in models)
        abilities = updated
        if change < 1e-10:
            break
    ranked = sorted(
        ({"model": model, "strength": abilities[model], "wins": int(wins[model])} for model in models),
        key=lambda item: (-item["strength"], item["model"]),
    )
    for index, result in enumerate(ranked, start=1):
        result["rank"] = index
    return {
        "status": "exploratory",
        "method": "Bradley-Terry minorization-maximization with 0.5 pseudo-win smoothing",
        "decisive_comparisons": decisive,
        "rankings": ranked,
        "warning": "Exploratory ranking only: no uncertainty intervals are estimated; human preferences are not a validated reward signal.",
    }


def analyze(version_id: int, *, min_comparisons: int = MIN_DECISIVE_COMPARISONS) -> dict[str, Any]:
    if isinstance(min_comparisons, bool) or not isinstance(min_comparisons, int) or min_comparisons < 2:
        raise ValueError("At least two decisive comparisons are required for an exploratory ranking.")
    validation = preference_datasets.validate_version(version_id)
    records = preference_datasets.records(version_id)
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_pair[record["pair_hash"]].append(record)
    fixed_reviewer_pairs: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    item_votes: list[list[str]] = []
    eligible_items = 0
    for grouped in by_pair.values():
        voters: dict[str, str] = {}
        pair_key = preference_datasets.response_pair_key(grouped[0])
        for record in grouped:
            if record["qa_status"] not in {"approved", "pending"}:
                continue
            normalized = preference_datasets.normalized_choice(record)
            if normalized in pair_key:
                normalized = "response_1" if normalized == pair_key[0] else "response_2"
            voters[record["reviewer"]] = normalized
        if len(voters) < 2:
            continue
        eligible_items += 1
        votes = list(voters.values())
        item_votes.append(votes)
        reviewer_names = sorted(voters)
        for index, reviewer_a in enumerate(reviewer_names):
            for reviewer_b in reviewer_names[index + 1:]:
                fixed_reviewer_pairs[(reviewer_a, reviewer_b)].append(
                    (voters[reviewer_a], voters[reviewer_b])
                )
    fixed_pair_reports: dict[str, dict[str, Any]] = {}
    all_fixed_pairs: list[tuple[str, str]] = []
    for pair_key, pairs in sorted(fixed_reviewer_pairs.items()):
        all_fixed_pairs.extend(pairs)
        fixed_pair_reports[f"{pair_key[0]} vs {pair_key[1]}"] = (
            iaa_reliability.cohen_kappa_categorical(pairs)
        )
    cohen = (
        iaa_reliability.cohen_kappa_categorical(all_fixed_pairs)
        if len(all_fixed_pairs) >= 2
        else None
    )
    fleiss = iaa_reliability.fleiss_kappa_multi_rater(item_votes) if item_votes else None
    return {
        "validation": validation,
        "reviewed_record_count": sum(record["qa_status"] != "rejected" for record in records),
        "pair_count": len(by_pair),
        "items_with_multiple_reviewers": eligible_items,
        "reviewer_pair_count": len(all_fixed_pairs),
        "fixed_reviewer_pair_reports": fixed_pair_reports,
        "cohen_kappa": cohen,
        "fleiss_kappa": fleiss,
        "bradley_terry": _bradley_terry(records, min_comparisons),
        "cohen_caveat": "Cohen's kappa is reported for fixed reviewer pairs only; changing reviewer identities are not pooled as interchangeable rater pairs.",
        "caveat": "Preference agreement and rankings describe the supplied human judgments only. They are not proof of reward-model quality, policy alignment, or deployment safety.",
    }
