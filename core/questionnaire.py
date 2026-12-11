"""Layer 2: 0-4 uniform scoring, reverse scoring for positive statements, and domain-wise Low/Moderate/High/Very High classification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from config import QUESTIONNAIRE_PATH


def classify_domain_score(percentage: float) -> str:
    """Classify a 0-100 domain percentage into Low, Moderate, High, or Very High."""
    if percentage <= 25.0:
        return "Low"
    if percentage <= 50.0:
        return "Moderate"
    if percentage <= 75.0:
        return "High"
    return "Very High"


@dataclass
class ProcessedQuestionnaire:
    """Validated, reverse-scored, and domain-classified output for a 48-statement submission."""

    raw_answers: dict[str, int | None]
    cleaned_answers: dict[str, float]
    scored_vector: list[float]
    subscale_scores: dict[str, float]
    domain_summary: list[dict[str, Any]]
    domain_categories: dict[str, str]
    reverse_scored_items: list[str]
    safety_raw: dict[str, int]
    missing_count: int
    imputed_items: list[str]
    total_raw_score: float
    max_possible_score: int
    total_distress_index: float
    overall_category: str


@lru_cache(maxsize=1)
def load_questionnaire() -> dict[str, Any]:
    """Load and cache the 48-statement schema (Domains A-F) from JSON."""
    with QUESTIONNAIRE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_domain_labels() -> dict[str, str]:
    """Return mapping of domain_id -> concise domain label."""
    schema = load_questionnaire()
    return {s["id"]: s.get("short_name", s["name"]) for s in schema["subscales"]}


def get_questions_by_subscale() -> list[dict[str, Any]]:
    """Return Domains A-F grouped with their ordered statements for form rendering."""
    schema = load_questionnaire()
    grouped: list[dict[str, Any]] = []
    for sub in schema["subscales"]:
        items = [q for q in schema["questions"] if q["subscale"] == sub["id"]]
        grouped.append(
            {
                "id": sub["id"],
                "code": sub.get("code", ""),
                "name": sub["name"],
                "short_name": sub.get("short_name", sub["name"]),
                "description": sub["description"],
                "questions": items,
            }
        )
    return grouped


def validate_and_score_responses(raw_input: dict[str, Any]) -> ProcessedQuestionnaire:
    """Validate 0-4 responses, apply reverse scoring (4 - raw) on positive statements, and classify domains.

    Scoring scale:
        Never = 0, Rarely = 1, Occasionally = 2, Often = 3, Always = 4
    Reverse scoring (positive statements):
        adjusted_score = 4 - raw_score
    Domain classification (0-100%):
        0-25% = Low, >25-50% = Moderate, >50-75% = High, >75-100% = Very High
    """
    schema = load_questionnaire()
    questions = schema["questions"]
    scale_min = int(schema["scale"]["min"])
    scale_max = int(schema["scale"]["max"])

    raw_answers: dict[str, int | None] = {}
    errors: list[str] = []

    for q in questions:
        q_id = q["id"]
        val = raw_input.get(q_id)
        if val is None or str(val).strip() == "":
            raw_answers[q_id] = None
            if q["is_safety"]:
                errors.append(
                    f"Safety screening statement {q_id} is mandatory and cannot be left blank."
                )
            continue

        try:
            parsed = int(float(str(val).strip()))
        except ValueError:
            errors.append(f"Invalid response value for {q_id}.")
            continue

        if parsed < scale_min or parsed > scale_max:
            errors.append(f"Response for {q_id} must be between {scale_min} and {scale_max}.")
            continue

        raw_answers[q_id] = parsed

    if errors:
        raise ValueError(" ".join(errors))

    # Group non-safety statements per domain for missing-answer validation and safe mean imputation
    domain_non_safety: dict[str, list[dict[str, Any]]] = {}
    for q in questions:
        if not q["is_safety"]:
            domain_non_safety.setdefault(q["subscale"], []).append(q)

    cleaned_answers: dict[str, float] = {}
    imputed_items: list[str] = []

    for dom_id, items in domain_non_safety.items():
        missing = [q["id"] for q in items if raw_answers[q["id"]] is None]
        max_allowed_missing = max(1, int(len(items) * 0.25))
        if len(missing) > max_allowed_missing:
            dom_name = next(s["name"] for s in schema["subscales"] if s["id"] == dom_id)
            raise ValueError(
                f"Too many unanswered items in '{dom_name}' ({len(missing)} missing). "
                f"Please answer at least {len(items) - max_allowed_missing} of {len(items)} items."
            )

        # Compute aligned distress mean among answered items in this domain before imputing
        aligned_observed: list[float] = []
        for q in items:
            raw_val = raw_answers[q["id"]]
            if raw_val is not None:
                aligned = (scale_max - raw_val) if q["reverse"] else float(raw_val)
                aligned_observed.append(aligned)

        dom_mean_aligned = sum(aligned_observed) / len(aligned_observed) if aligned_observed else 0.0

        for q in items:
            q_id = q["id"]
            raw_val = raw_answers[q_id]
            if raw_val is None:
                imputed_raw = (scale_max - dom_mean_aligned) if q["reverse"] else dom_mean_aligned
                cleaned_answers[q_id] = round(imputed_raw, 2)
                imputed_items.append(q_id)
            else:
                cleaned_answers[q_id] = float(raw_val)

    safety_raw: dict[str, int] = {}
    for q in questions:
        if q["is_safety"]:
            val = int(raw_answers[q["id"]])  # type: ignore[arg-type]
            cleaned_answers[q["id"]] = float(val)
            safety_raw[q["id"]] = val

    # Apply reverse scoring (4 - raw) to positive statements and compute domain-wise totals & categories
    scored_vector: list[float] = []
    reverse_scored_items: list[str] = []
    domain_buckets: dict[str, list[float]] = {s["id"]: [] for s in schema["subscales"]}
    domain_rev_counts: dict[str, int] = {s["id"]: 0 for s in schema["subscales"]}

    for q in questions:
        q_id = q["id"]
        raw_val = cleaned_answers[q_id]
        if q["reverse"]:
            adjusted = float(scale_max) - raw_val
            reverse_scored_items.append(q_id)
            domain_rev_counts[q["subscale"]] += 1
        else:
            adjusted = raw_val

        scored_vector.append(round(adjusted, 3))
        domain_buckets[q["subscale"]].append(adjusted)

    subscale_scores: dict[str, float] = {}
    domain_categories: dict[str, str] = {}
    domain_summary: list[dict[str, Any]] = []

    for sub in schema["subscales"]:
        dom_id = sub["id"]
        vals = domain_buckets[dom_id]
        raw_sum = round(sum(vals), 2)
        max_dom = len(vals) * scale_max
        pct = round((raw_sum / max_dom) * 100.0, 2) if max_dom else 0.0
        cat = classify_domain_score(pct)

        subscale_scores[dom_id] = pct
        domain_categories[dom_id] = cat
        domain_summary.append(
            {
                "id": dom_id,
                "code": sub.get("code", ""),
                "name": sub["name"],
                "short_name": sub.get("short_name", sub["name"]),
                "item_count": len(vals),
                "raw_score": raw_sum,
                "max_score": max_dom,
                "percentage": pct,
                "category": cat,
                "reverse_count": domain_rev_counts[dom_id],
            }
        )

    total_raw_score = round(sum(scored_vector), 2)
    max_possible_score = len(scored_vector) * scale_max
    total_distress_index = round((total_raw_score / max_possible_score) * 100.0, 2)
    overall_category = classify_domain_score(total_distress_index)

    return ProcessedQuestionnaire(
        raw_answers=raw_answers,
        cleaned_answers=cleaned_answers,
        scored_vector=scored_vector,
        subscale_scores=subscale_scores,
        domain_summary=domain_summary,
        domain_categories=domain_categories,
        reverse_scored_items=reverse_scored_items,
        safety_raw=safety_raw,
        missing_count=len(imputed_items),
        imputed_items=imputed_items,
        total_raw_score=total_raw_score,
        max_possible_score=max_possible_score,
        total_distress_index=total_distress_index,
        overall_category=overall_category,
    )
