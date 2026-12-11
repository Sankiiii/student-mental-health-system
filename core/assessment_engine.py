"""Layer 3 & Layer 4 Orchestrator: runs validation, Fuzzy FIS, RBF/Hilbert ML, Safety Engine, and Stratification."""

from __future__ import annotations

from typing import Any

from config import RISK_TIERS
from core.explainability import build_explanation
from core.interventions import build_intervention_plan
from core.kernel_hilbert import evaluate_kernel_and_ml
from core.mamdani_fuzzy import SUBSCALE_LABELS, evaluate_mamdani_fuzzy
from core.questionnaire import validate_and_score_responses
from core.safety_rules import evaluate_safety_rules

TIER_RANK = {tier: idx for idx, tier in enumerate(RISK_TIERS)}


def _score_to_tier(score: float) -> str:
    if score >= 82.0:
        return "Urgent Safety Concern"
    if score >= 58.0:
        return "High Concern"
    if score >= 33.0:
        return "Needs Further Assessment"
    return "Lower Concern"


def run_full_assessment(raw_answers: dict[str, Any]) -> dict[str, Any]:
    """Execute the full Layer 2 -> Layer 3 -> Layer 4 -> Layer 5 pipeline for one student."""
    # Layer 2: Validation, missing-answer handling, and subscale scoring
    processed = validate_and_score_responses(raw_answers)

    # Layer 3a: Mamdani Fuzzy Inference System (Gaussian MF + Centroid Defuzzification)
    fuzzy_result = evaluate_mamdani_fuzzy(processed.subscale_scores)

    # Layer 3b: Gaussian RBF Kernel, Hilbert Space Distance, and Validated ML Risk Estimation
    kernel_ml_result = evaluate_kernel_and_ml(processed.scored_vector)

    # Layer 3c: Deterministic Safety Rule Engine
    safety_result = evaluate_safety_rules(processed.safety_raw, processed.subscale_scores)

    # Layer 4: Risk Stratification (weighted fusion + strict upward safety override)
    composite_score = round(
        0.50 * fuzzy_result["fuzzy_score"]
        + 0.35 * kernel_ml_result["ml_risk_score"]
        + 0.15 * kernel_ml_result["hilbert_risk_score"],
        2,
    )
    computed_tier = _score_to_tier(composite_score)

    override_tier = safety_result["override_tier"]
    if override_tier is not None and TIER_RANK[override_tier] > TIER_RANK[computed_tier]:
        final_tier = override_tier
        if final_tier == "Urgent Safety Concern":
            composite_score = max(composite_score, 90.0)
        elif final_tier == "High Concern":
            composite_score = max(composite_score, 68.0)
    else:
        final_tier = computed_tier

    # Layer 3d: Explainability
    explanation = build_explanation(
        subscale_scores=processed.subscale_scores,
        scored_vector=processed.scored_vector,
        fuzzy_result=fuzzy_result,
        kernel_ml_result=kernel_ml_result,
        safety_result=safety_result,
        final_tier=final_tier,
    )

    # Layer 5: Intervention and Referral Plan
    interventions = build_intervention_plan(
        final_tier=final_tier,
        subscale_scores=processed.subscale_scores,
        safety_result=safety_result,
    )

    # Output Graph data structure for Layer 4 visualization
    output_graph = {
        "subscale_labels": [SUBSCALE_LABELS[k] for k in processed.subscale_scores],
        "subscale_values": list(processed.subscale_scores.values()),
        "fuzzy_output_curve": fuzzy_result["output_curve"],
        "fuzzy_centroid": fuzzy_result["fuzzy_score"],
        "hilbert_distances": kernel_ml_result["hilbert_distances"],
        "ml_probabilities": kernel_ml_result["class_probabilities"],
        "score_breakdown": {
            "Mamdani Fuzzy": fuzzy_result["fuzzy_score"],
            "RBF-SVM ML Risk": kernel_ml_result["ml_risk_score"],
            "Hilbert Proximity": kernel_ml_result["hilbert_risk_score"],
            "Composite Risk": composite_score,
        },
    }

    return {
        "composite_score": composite_score,
        "final_tier": final_tier,
        "subscale_scores": processed.subscale_scores,
        "coping_deficit_score": processed.coping_deficit_score,
        "total_distress_index": processed.total_distress_index,
        "missing_count": processed.missing_count,
        "imputed_items": processed.imputed_items,
        "cleaned_answers": processed.cleaned_answers,
        "fuzzy": fuzzy_result,
        "kernel_ml": kernel_ml_result,
        "safety": safety_result,
        "explanation": explanation,
        "interventions": interventions,
        "output_graph": output_graph,
    }
