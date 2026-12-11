"""Layer 3 & Layer 4 Orchestrator: 0-4 scoring, domain classification, Fuzzy FIS, RBF/Hilbert ML, Safety Engine."""

from __future__ import annotations

from typing import Any

from config import RISK_TIERS
from core.explainability import build_explanation
from core.interventions import build_intervention_plan
from core.kernel_hilbert import evaluate_kernel_and_ml
from core.mamdani_fuzzy import evaluate_mamdani_fuzzy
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
    # Layer 2: 0-4 uniform scoring, reverse scoring on positive statements, and domain Low/Moderate/High/Very High classification
    processed = validate_and_score_responses(raw_answers)

    # Layer 3a: Mamdani Fuzzy Inference System (4-level Gaussian MFs across Domains A-F)
    fuzzy_result = evaluate_mamdani_fuzzy(processed.subscale_scores)

    # Layer 3b: Gaussian RBF Kernel, Hilbert Space Distance, and ML Prediction using final scores
    kernel_ml_result = evaluate_kernel_and_ml(processed.scored_vector, processed.subscale_scores)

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
        domain_summary=processed.domain_summary,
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
        "subscale_labels": [d["short_name"] for d in processed.domain_summary],
        "subscale_values": [d["percentage"] for d in processed.domain_summary],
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
        "total_raw_score": processed.total_raw_score,
        "max_possible_score": processed.max_possible_score,
        "total_distress_index": processed.total_distress_index,
        "overall_category": processed.overall_category,
        "subscale_scores": processed.subscale_scores,
        "domain_summary": processed.domain_summary,
        "domain_categories": processed.domain_categories,
        "reverse_scored_items": processed.reverse_scored_items,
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
