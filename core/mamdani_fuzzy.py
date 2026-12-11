"""Layer 3a: Mamdani Fuzzy Inference System (4-level Low/Moderate/High/Very High Gaussian MFs across Domains A-F)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FuzzyRule:
    """Single interpretable Mamdani IF-THEN rule."""

    rule_id: str
    conditions: tuple[tuple[str, str], ...]
    operator: str  # "AND" or "OR"
    consequent: str
    rationale: str


# Four Gaussian membership functions aligned with Low (0-25), Moderate (25-50), High (50-75), Very High (75-100)
INPUT_MF_PARAMS: dict[str, tuple[float, float]] = {
    "Low": (12.5, 14.0),
    "Moderate": (37.5, 14.0),
    "High": (62.5, 14.0),
    "Very High": (87.5, 14.0),
}

# Gaussian output membership functions on the 0..100 risk universe
OUTPUT_MF_PARAMS: dict[str, tuple[float, float]] = {
    "Lower Concern": (15.0, 11.0),
    "Needs Further Assessment": (42.0, 11.5),
    "High Concern": (70.0, 11.5),
    "Urgent Safety Concern": (93.0, 7.5),
}

VALID_INPUT_SUBSCALES = (
    "stress_anxiety",
    "sleep_disorder",
    "social_connectedness",
    "depression",
    "physical_wellbeing",
    "areas_of_distress",
)

SUBSCALE_LABELS = {
    "stress_anxiety": "Stress & Anxiety",
    "sleep_disorder": "Sleep Disorder",
    "social_connectedness": "Social Connectedness",
    "depression": "Depression",
    "physical_wellbeing": "Physical State",
    "areas_of_distress": "Areas of Distress",
}


def gaussian_mf(x: np.ndarray | float, center: float, sigma: float) -> np.ndarray | float:
    """Evaluate Gaussian membership function: exp(-((x - c)^2) / (2 * sigma^2))."""
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def generate_rule_base() -> list[FuzzyRule]:
    """Generate the structured 26-rule Mamdani IF-THEN rule base across Domains A-F."""
    return [
        # Urgent Safety Concern rules
        FuzzyRule(
            "R01",
            (("depression", "Very High"), ("areas_of_distress", "Very High")),
            "AND",
            "Urgent Safety Concern",
            "Very high depression paired with very high academic/emotional crisis distress.",
        ),
        FuzzyRule(
            "R02",
            (("depression", "Very High"), ("social_connectedness", "Very High")),
            "AND",
            "Urgent Safety Concern",
            "Very high depressive burden combined with severe social isolation and low support.",
        ),
        FuzzyRule(
            "R03",
            (("depression", "Very High"), ("stress_anxiety", "Very High")),
            "AND",
            "Urgent Safety Concern",
            "Co-occurring very high depression and very high emotional stress/anxiety.",
        ),
        FuzzyRule(
            "R04",
            (("areas_of_distress", "Very High"), ("stress_anxiety", "Very High"), ("sleep_disorder", "Very High")),
            "AND",
            "Urgent Safety Concern",
            "Severe multi-domain breakdown across distress, anxiety, and sleep.",
        ),
        # High Concern rules
        FuzzyRule(
            "R05",
            (("depression", "Very High"),),
            "AND",
            "High Concern",
            "Very high depressive domain score requires prompt clinical counseling review.",
        ),
        FuzzyRule(
            "R06",
            (("stress_anxiety", "High"), ("depression", "High")),
            "AND",
            "High Concern",
            "Co-occurring high stress/anxiety and high depressive symptoms.",
        ),
        FuzzyRule(
            "R07",
            (("areas_of_distress", "High"), ("depression", "High")),
            "AND",
            "High Concern",
            "High academic/functional distress reinforcing depressive mood.",
        ),
        FuzzyRule(
            "R08",
            (("stress_anxiety", "High"), ("sleep_disorder", "High")),
            "AND",
            "High Concern",
            "High emotional stress coupled with marked sleep disorder.",
        ),
        FuzzyRule(
            "R09",
            (("depression", "High"), ("physical_wellbeing", "High")),
            "AND",
            "High Concern",
            "High depressive mood compounded by poor physical well-being and somatic symptoms.",
        ),
        FuzzyRule(
            "R10",
            (("depression", "High"), ("social_connectedness", "High")),
            "AND",
            "High Concern",
            "High depressive symptoms with strong social isolation and stigma barriers.",
        ),
        FuzzyRule(
            "R11",
            (("areas_of_distress", "Very High"), ("stress_anxiety", "High")),
            "AND",
            "High Concern",
            "Very high academic/trauma distress paired with high emotional tension.",
        ),
        FuzzyRule(
            "R12",
            (("sleep_disorder", "Very High"), ("physical_wellbeing", "High")),
            "AND",
            "High Concern",
            "Severe sleep disruption accompanied by physical exhaustion and somatic strain.",
        ),
        FuzzyRule(
            "R13",
            (("stress_anxiety", "Very High"),),
            "AND",
            "High Concern",
            "Very high stress and anxiety alone warrants structured counselor support.",
        ),
        FuzzyRule(
            "R14",
            (("areas_of_distress", "High"), ("sleep_disorder", "High"), ("physical_wellbeing", "High")),
            "AND",
            "High Concern",
            "High academic distress combined with poor sleep and physical strain.",
        ),
        # Needs Further Assessment (sub-threshold / moderate-to-emerging high) rules
        FuzzyRule(
            "R15",
            (("stress_anxiety", "Moderate"), ("areas_of_distress", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Moderate emotional stress and emerging academic distress warrant early intervention.",
        ),
        FuzzyRule(
            "R16",
            (("stress_anxiety", "High"), ("depression", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "High stress beginning to spill into moderate depressive symptoms.",
        ),
        FuzzyRule(
            "R17",
            (("sleep_disorder", "Moderate"), ("physical_wellbeing", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Moderate sleep and physical well-being disruption affecting campus functioning.",
        ),
        FuzzyRule(
            "R18",
            (("depression", "Moderate"), ("social_connectedness", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Moderate low mood paired with reduced peer connectedness.",
        ),
        FuzzyRule(
            "R19",
            (("sleep_disorder", "High"), ("stress_anxiety", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Marked sleep disturbance under moderate emotional pressure.",
        ),
        FuzzyRule(
            "R20",
            (("areas_of_distress", "High"), ("depression", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "High academic/distress impact alongside emerging low mood.",
        ),
        FuzzyRule(
            "R21",
            (("physical_wellbeing", "High"), ("stress_anxiety", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Somatic symptoms and reduced physical activity under moderate stress.",
        ),
        FuzzyRule(
            "R22",
            (("social_connectedness", "High"), ("stress_anxiety", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "High social disconnection/stigma with moderate anxiety requires outreach.",
        ),
        # Lower Concern rules
        FuzzyRule(
            "R23",
            (("stress_anxiety", "Low"), ("depression", "Low"), ("areas_of_distress", "Low")),
            "AND",
            "Lower Concern",
            "Low emotional stress, low depressive indicators, and stable academic functioning.",
        ),
        FuzzyRule(
            "R24",
            (("sleep_disorder", "Low"), ("physical_wellbeing", "Low"), ("depression", "Low")),
            "AND",
            "Lower Concern",
            "Healthy sleep nature, active physical state, and stable mood.",
        ),
        FuzzyRule(
            "R25",
            (("social_connectedness", "Low"), ("stress_anxiety", "Low"), ("sleep_disorder", "Low")),
            "AND",
            "Lower Concern",
            "Strong social belonging with low anxiety and regular rest.",
        ),
        FuzzyRule(
            "R26",
            (("areas_of_distress", "Moderate"), ("depression", "Low"), ("stress_anxiety", "Low")),
            "AND",
            "Lower Concern",
            "Routine semester workload without emotional or depressive impairment.",
        ),
    ]


def validate_rule_base(rules: list[FuzzyRule] | None = None) -> dict[str, Any]:
    """Validate structural integrity, non-contradiction, and input-space coverage of fuzzy rules."""
    rule_list = rules if rules is not None else generate_rule_base()
    issues: list[str] = []
    seen_antecedents: dict[tuple[str, tuple[tuple[str, str], ...]], str] = {}

    for rule in rule_list:
        if rule.consequent not in OUTPUT_MF_PARAMS:
            issues.append(f"{rule.rule_id}: invalid consequent '{rule.consequent}'.")
        if rule.operator not in ("AND", "OR"):
            issues.append(f"{rule.rule_id}: unsupported operator '{rule.operator}'.")
        for sub, term in rule.conditions:
            if sub not in VALID_INPUT_SUBSCALES:
                issues.append(f"{rule.rule_id}: unknown domain '{sub}'.")
            if term not in INPUT_MF_PARAMS:
                issues.append(f"{rule.rule_id}: unknown linguistic term '{term}'.")

        signature = (rule.operator, tuple(sorted(rule.conditions)))
        if signature in seen_antecedents and seen_antecedents[signature] != rule.consequent:
            issues.append(f"{rule.rule_id}: contradictory rule signature detected.")
        seen_antecedents[signature] = rule.consequent

    probe_levels = [12.0, 38.0, 62.0, 88.0]
    covered = 0
    total_probes = 0
    for stress in probe_levels:
        for dep in probe_levels:
            for dist in probe_levels:
                sample = {
                    "stress_anxiety": stress,
                    "sleep_disorder": (stress + dist) / 2.0,
                    "social_connectedness": (dep + stress) / 2.0,
                    "depression": dep,
                    "physical_wellbeing": (stress + dep) / 2.0,
                    "areas_of_distress": dist,
                }
                strengths = [_rule_firing_strength(r, _fuzzify(sample)) for r in rule_list]
                if max(strengths) >= 0.10:
                    covered += 1
                total_probes += 1

    coverage_pct = round((covered / total_probes) * 100.0, 1) if total_probes else 0.0
    consequent_counts = {tier: 0 for tier in OUTPUT_MF_PARAMS}
    for r in rule_list:
        consequent_counts[r.consequent] += 1

    return {
        "valid": len(issues) == 0 and coverage_pct >= 95.0,
        "total_rules": len(rule_list),
        "issues": issues,
        "coverage_percent": coverage_pct,
        "consequent_distribution": consequent_counts,
    }


def _fuzzify(subscale_scores: dict[str, float]) -> dict[str, dict[str, float]]:
    memberships: dict[str, dict[str, float]] = {}
    for sub_id in VALID_INPUT_SUBSCALES:
        score = float(subscale_scores.get(sub_id, 0.0))
        memberships[sub_id] = {
            term: round(float(gaussian_mf(score, center, sigma)), 4)
            for term, (center, sigma) in INPUT_MF_PARAMS.items()
        }
    return memberships


def _rule_firing_strength(rule: FuzzyRule, memberships: dict[str, dict[str, float]]) -> float:
    degrees = [memberships[sub][term] for sub, term in rule.conditions]
    if not degrees:
        return 0.0
    return float(min(degrees)) if rule.operator == "AND" else float(max(degrees))


def _format_rule_text(rule: FuzzyRule) -> str:
    joiner = f" {rule.operator} "
    cond_str = joiner.join(
        f"{SUBSCALE_LABELS.get(sub, sub)} is {term}" for sub, term in rule.conditions
    )
    return f"IF {cond_str} THEN {rule.consequent}"


def evaluate_mamdani_fuzzy(subscale_scores: dict[str, float]) -> dict[str, Any]:
    """Run Mamdani fuzzification, rule inference, aggregation, and centroid defuzzification."""
    rules = generate_rule_base()
    memberships = _fuzzify(subscale_scores)

    universe = np.linspace(0.0, 100.0, 401)
    aggregated = np.zeros_like(universe)
    fired_rules: list[dict[str, Any]] = []

    for rule in rules:
        strength = _rule_firing_strength(rule, memberships)
        if strength <= 0.01:
            continue
        center, sigma = OUTPUT_MF_PARAMS[rule.consequent]
        consequent_curve = gaussian_mf(universe, center, sigma)
        clipped = np.minimum(strength, consequent_curve)
        aggregated = np.maximum(aggregated, clipped)

        if strength >= 0.12:
            fired_rules.append(
                {
                    "rule_id": rule.rule_id,
                    "strength": round(strength, 3),
                    "consequent": rule.consequent,
                    "statement": _format_rule_text(rule),
                    "rationale": rule.rationale,
                }
            )

    area = float(np.sum(aggregated))
    if area > 1e-9:
        crisp_score = float(np.sum(universe * aggregated) / area)
    else:
        crisp_score = float(np.mean(list(subscale_scores.values())))

    crisp_score = round(float(np.clip(crisp_score, 0.0, 100.0)), 2)

    if crisp_score >= 82.0:
        fuzzy_tier = "Urgent Safety Concern"
    elif crisp_score >= 58.0:
        fuzzy_tier = "High Concern"
    elif crisp_score >= 33.0:
        fuzzy_tier = "Needs Further Assessment"
    else:
        fuzzy_tier = "Lower Concern"

    fired_rules.sort(key=lambda item: item["strength"], reverse=True)

    sample_idx = np.linspace(0, len(universe) - 1, 51, dtype=int)
    output_curve = [
        {"x": round(float(universe[i]), 1), "mu": round(float(aggregated[i]), 3)}
        for i in sample_idx
    ]

    return {
        "fuzzy_score": crisp_score,
        "fuzzy_tier": fuzzy_tier,
        "subscale_memberships": memberships,
        "fired_rules": fired_rules[:8],
        "total_rules_fired": len(fired_rules),
        "output_curve": output_curve,
    }
