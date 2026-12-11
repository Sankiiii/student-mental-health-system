"""Layer 3d: Unified Explainability Module summarizing factors behind each assessment result."""

from __future__ import annotations

from typing import Any

from core.mamdani_fuzzy import SUBSCALE_LABELS
from core.questionnaire import load_questionnaire


def _severity_label(score: float) -> str:
    if score >= 70.0:
        return "High"
    if score >= 40.0:
        return "Moderate"
    return "Low"


def build_explanation(
    subscale_scores: dict[str, float],
    scored_vector: list[float],
    fuzzy_result: dict[str, Any],
    kernel_ml_result: dict[str, Any],
    safety_result: dict[str, Any],
    final_tier: str,
) -> dict[str, Any]:
    """Assemble transparent factor explanations for both students and counselors."""
    schema = load_questionnaire()
    questions = schema["questions"]

    # 1. Ranked subscale breakdown
    subscale_breakdown = []
    for sub_id, score in subscale_scores.items():
        subscale_breakdown.append(
            {
                "id": sub_id,
                "label": SUBSCALE_LABELS.get(sub_id, sub_id),
                "score": score,
                "level": _severity_label(score),
            }
        )
    subscale_breakdown.sort(key=lambda item: item["score"], reverse=True)

    # 2. Top individual contributing questionnaire factors
    item_contribs = kernel_ml_result.get("item_contributions", [0.0] * len(questions))
    ranked_items = []
    for idx, q in enumerate(questions):
        if scored_vector[idx] >= 2.0:
            ranked_items.append(
                {
                    "id": q["id"],
                    "subscale": SUBSCALE_LABELS.get(q["subscale"], q["subscale"]),
                    "text": q["text"],
                    "aligned_score": round(scored_vector[idx], 2),
                    "weight": round(float(item_contribs[idx]) * 100.0, 2),
                    "is_safety": bool(q["is_safety"]),
                }
            )
    ranked_items.sort(key=lambda item: (item["is_safety"], item["weight"], item["aligned_score"]), reverse=True)
    top_factors = ranked_items[:6]

    # 3. Plain-language summary tailored to the final tier
    top_two_domains = [item["label"] for item in subscale_breakdown[:2]]
    nearest_proto = kernel_ml_result["nearest_hilbert_prototype"]
    nearest_dist = kernel_ml_result["hilbert_distances"][nearest_proto]

    if safety_result["highest_classification"] == "CLASS_A_CRITICAL":
        summary = (
            "The Safety Rule Engine detected urgent crisis indicators and prioritized this assessment "
            "as an Urgent Safety Concern for immediate human support."
        )
    elif final_tier == "High Concern":
        summary = (
            f"Elevated scores in {top_two_domains[0]} and {top_two_domains[1]}—supported by both "
            f"Mamdani fuzzy rules and RBF-kernel profile similarity (nearest Hilbert prototype: "
            f"{nearest_proto}, distance {nearest_dist:.3f})—indicate a high level of current strain."
        )
    elif final_tier == "Needs Further Assessment":
        summary = (
            f"Sub-threshold distress patterns were identified primarily in {top_two_domains[0]} "
            f"and {top_two_domains[1]}. Early stress management and a follow-up review are recommended "
            "before symptoms intensify."
        )
    else:
        summary = (
            "Overall distress indicators remain within a manageable range, with stable coping capacity. "
            "Maintaining healthy routines and periodic self-check-ins is encouraged."
        )

    return {
        "summary": summary,
        "subscale_breakdown": subscale_breakdown,
        "top_factors": top_factors,
        "top_fuzzy_rules": fuzzy_result["fired_rules"][:5],
        "hilbert_nearest_prototype": nearest_proto,
        "hilbert_distances": kernel_ml_result["hilbert_distances"],
        "safety_notes": [r["reason"] for r in safety_result["triggered_rules"]],
    }
