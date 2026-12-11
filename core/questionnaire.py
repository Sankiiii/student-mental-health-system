"""Layer 2: 48-question intake loader, validation, missing-answer handling, and subscale scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from config import QUESTIONNAIRE_PATH


@dataclass
class ProcessedQuestionnaire:
    """Validated and scored output for a single 48-question submission."""

    raw_answers: dict[str, int | None]
    cleaned_answers: dict[str, float]
    scored_vector: list[float]
    subscale_scores: dict[str, float]
    coping_deficit_score: float
    safety_raw: dict[str, int]
    missing_count: int
    imputed_items: list[str]
    total_distress_index: float


@lru_cache(maxsize=1)
def load_questionnaire() -> dict[str, Any]:
    """Load and cache the 48-question schema from JSON."""
    with QUESTIONNAIRE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_questions_by_subscale() -> list[dict[str, Any]]:
    """Return subscales grouped with their ordered questions for form rendering."""
    schema = load_questionnaire()
    grouped: list[dict[str, Any]] = []
    for sub in schema["subscales"]:
        items = [q for q in schema["questions"] if q["subscale"] == sub["id"]]
        grouped.append(
            {
                "id": sub["id"],
                "name": sub["name"],
                "description": sub["description"],
                "questions": items,
            }
        )
    return grouped


def validate_and_score_responses(raw_input: dict[str, Any]) -> ProcessedQuestionnaire:
    """Validate 48-question responses, handle missing values, and compute 0-100 subscales.

    Rules:
    - All 4 urgent safety items (Q45-Q48) are mandatory and cannot be imputed.
    - Non-safety subscales allow up to 25% missing items (at most 2 per 8-item block,
      or 1 for the 4-item coping block), imputed using the student's own subscale mean.
    - Values must lie in the 0..4 Likert scale.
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
                    f"Safety screening item {q_id} is required and cannot be left blank."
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

    # Group non-safety questions for per-subscale missing-answer validation and mean imputation
    subscale_groups: dict[str, list[dict[str, Any]]] = {}
    for q in questions:
        if q["is_safety"]:
            continue
        subscale_groups.setdefault(q["subscale"], []).append(q)

    cleaned_answers: dict[str, float] = {}
    imputed_items: list[str] = []

    for sub_id, items in subscale_groups.items():
        observed = [raw_answers[q["id"]] for q in items if raw_answers[q["id"]] is not None]
        missing = [q["id"] for q in items if raw_answers[q["id"]] is None]

        max_allowed_missing = max(1, int(len(items) * 0.25))
        if len(missing) > max_allowed_missing:
            sub_name = next(s["name"] for s in schema["subscales"] if s["id"] == sub_id)
            raise ValueError(
                f"Too many unanswered items in '{sub_name}' ({len(missing)} missing). "
                f"Please answer at least {len(items) - max_allowed_missing} of {len(items)} questions."
            )

        # Compute mean in aligned (distress) orientation before imputing
        aligned_observed: list[float] = []
        for q in items:
            raw_val = raw_answers[q["id"]]
            if raw_val is not None:
                aligned = (scale_max - raw_val) if q["reverse"] else float(raw_val)
                aligned_observed.append(aligned)

        sub_mean_aligned = sum(aligned_observed) / len(aligned_observed) if aligned_observed else 0.0

        for q in items:
            q_id = q["id"]
            raw_val = raw_answers[q_id]
            if raw_val is None:
                imputed_raw = (scale_max - sub_mean_aligned) if q["reverse"] else sub_mean_aligned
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

    # Build aligned 48-item vector (0..4 where higher = higher risk/distress) and 0..100 subscales
    scored_vector: list[float] = []
    subscale_buckets: dict[str, list[float]] = {s["id"]: [] for s in schema["subscales"]}
    coping_only_scores: list[float] = []

    for q in questions:
        q_id = q["id"]
        val = cleaned_answers[q_id]
        aligned = (scale_max - val) if q["reverse"] else val
        scored_vector.append(round(aligned, 3))
        subscale_buckets[q["subscale"]].append(aligned)
        if q["subscale"] == "coping_safety" and not q["is_safety"]:
            coping_only_scores.append(aligned)

    subscale_scores: dict[str, float] = {}
    for sub_id, vals in subscale_buckets.items():
        pct = (sum(vals) / (len(vals) * scale_max)) * 100.0
        subscale_scores[sub_id] = round(pct, 2)

    coping_deficit_score = round(
        (sum(coping_only_scores) / (len(coping_only_scores) * scale_max)) * 100.0, 2
    )
    total_distress_index = round(
        (sum(scored_vector) / (len(scored_vector) * scale_max)) * 100.0, 2
    )

    return ProcessedQuestionnaire(
        raw_answers=raw_answers,
        cleaned_answers=cleaned_answers,
        scored_vector=scored_vector,
        subscale_scores=subscale_scores,
        coping_deficit_score=coping_deficit_score,
        safety_raw=safety_raw,
        missing_count=len(imputed_items),
        imputed_items=imputed_items,
        total_distress_index=total_distress_index,
    )
