"""Layer 3d: Unified Explainability Module summarizing domain classifications and AI prediction factors."""

from __future__ import annotations

from typing import Any

from core.mamdani_fuzzy import SUBSCALE_LABELS
from core.questionnaire import load_questionnaire


def build_explanation(
    domain_summary: list[dict[str, Any]],
    scored_vector: list[float],
    fuzzy_result: dict[str, Any],
    kernel_ml_result: dict[str, Any],
    safety_result: dict[str, Any],
    final_tier: str,
) -> dict[str, Any]:
    """Assemble transparent factor explanations for both students and counselors."""
    schema = load_questionnaire()
    questions = schema["questions"]

    # 1. Ranked domain breakdown with exact Low / Moderate / High / Very High classification
    subscale_breakdown = sorted(
        [
            {
                "id": d["id"],
                "code": d["code"],
                "label": d["short_name"],
                "full_name": d["name"],
                "raw_score": d["raw_score"],
                "max_score": d["max_score"],
                "score": d["percentage"],
                "level": d["category"],
                "reverse_count": d["reverse_count"],
            }
            for d in domain_summary
        ],
        key=lambda item: item["score"],
        reverse=True,
    )

    # 2. Top individual contributing statements (using reverse-scored distress orientation)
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
                    "reverse": bool(q["reverse"]),
                }
            )
    ranked_items.sort(key=lambda item: (item["is_safety"], item["weight"], item["aligned_score"]), reverse=True)
    top_factors = ranked_items[:6]

    top_two = subscale_breakdown[:2]
    nearest_proto = kernel_ml_result["nearest_hilbert_prototype"]
    nearest_dist = kernel_ml_result["hilbert_distances"][nearest_proto]

    if safety_result["highest_classification"] == "CLASS_A_CRITICAL":
        summary = (
            "The Safety Rule Engine detected urgent crisis indicators and prioritized this assessment "
            "as an Urgent Safety Concern for immediate human support."
        )
    elif final_tier == "High Concern":
        summary = (
            f"{top_two[0]['level']} scores in {top_two[0]['label']} ({top_two[0]['score']:.1f}%) and "
            f"{top_two[1]['label']} ({top_two[1]['score']:.1f}%)—reinforced by Mamdani fuzzy rules and "
            f"RBF-kernel profile alignment (nearest Hilbert prototype: {nearest_proto}, distance {nearest_dist:.3f})—"
            "indicate a high level of current strain."
        )
    elif final_tier == "Needs Further Assessment":
        summary = (
            f"Sub-threshold patterns were identified primarily in {top_two[0]['label']} ({top_two[0]['level']}) "
            f"and {top_two[1]['label']} ({top_two[1]['level']}). Early stress management and a follow-up check-in "
            "are recommended before symptoms intensify."
        )
    else:
        summary = (
            "All six well-being domains remain within manageable levels, supported by healthy protective factors. "
            "Maintaining steady sleep, physical activity, and periodic self-check-ins is encouraged."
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
