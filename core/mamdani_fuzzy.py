"""Layer 3a: Mamdani Fuzzy Inference System with Gaussian membership functions and rule validation."""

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


# Gaussian parameters (center, sigma) on a 0..100 normalized subscale domain
INPUT_MF_PARAMS: dict[str, tuple[float, float]] = {
    "Low": (15.0, 18.0),
    "Moderate": (50.0, 16.0),
    "High": (85.0, 18.0),
}

# Gaussian parameters (center, sigma) on the 0..100 output risk universe
OUTPUT_MF_PARAMS: dict[str, tuple[float, float]] = {
    "Lower Concern": (16.0, 11.0),
    "Needs Further Assessment": (43.0, 11.5),
    "High Concern": (71.0, 11.5),
    "Urgent Safety Concern": (93.0, 7.5),
}

VALID_INPUT_SUBSCALES = (
    "academic_stress",
    "anxiety_distress",
    "depressive_mood",
    "lifestyle_disruption",
    "social_stigma",
    "coping_safety",
)

SUBSCALE_LABELS = {
    "academic_stress": "Academic Pressure",
    "anxiety_distress": "Anxiety & Distress",
    "depressive_mood": "Depressive Mood",
    "lifestyle_disruption": "Sleep & Lifestyle Disruption",
    "social_stigma": "Social Isolation & Stigma",
    "coping_safety": "Coping Deficit & Safety",
}


def gaussian_mf(x: np.ndarray | float, center: float, sigma: float) -> np.ndarray | float:
    """Evaluate Gaussian membership function: exp(-((x - c)^2) / (2 * sigma^2))."""
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def generate_rule_base() -> list[FuzzyRule]:
    """Generate the structured Mamdani IF-THEN rule base across all six subscales."""
    return [
        # Urgent / acute combinations
        FuzzyRule(
            "R01",
            (("coping_safety", "High"), ("depressive_mood", "High")),
            "AND",
            "Urgent Safety Concern",
            "Severe depressive mood combined with acute coping/safety vulnerability.",
        ),
        FuzzyRule(
            "R02",
            (("coping_safety", "High"), ("anxiety_distress", "High")),
            "AND",
            "Urgent Safety Concern",
            "Severe anxiety distress with critically depleted coping or safety flags.",
        ),
        FuzzyRule(
            "R03",
            (("coping_safety", "High"), ("social_stigma", "High")),
            "AND",
            "Urgent Safety Concern",
            "High safety/coping strain paired with strong social isolation.",
        ),
        # High concern combinations
        FuzzyRule(
            "R04",
            (("depressive_mood", "High"), ("anxiety_distress", "High")),
            "AND",
            "High Concern",
            "Co-occurring high depressive mood and high anxiety symptoms.",
        ),
        FuzzyRule(
            "R05",
            (("academic_stress", "High"), ("depressive_mood", "High")),
            "AND",
            "High Concern",
            "Severe academic burnout reinforcing depressive mood.",
        ),
        FuzzyRule(
            "R06",
            (("academic_stress", "High"), ("anxiety_distress", "High")),
            "AND",
            "High Concern",
            "High academic pressure driving sustained anxiety and tension.",
        ),
        FuzzyRule(
            "R07",
            (("depressive_mood", "High"), ("lifestyle_disruption", "High")),
            "AND",
            "High Concern",
            "Depressive mood compounded by severe sleep, eating, and physical-activity disruption.",
        ),
        FuzzyRule(
            "R08",
            (("depressive_mood", "High"), ("social_stigma", "High")),
            "AND",
            "High Concern",
            "High depressive distress with high isolation and barriers to help-seeking.",
        ),
        FuzzyRule(
            "R09",
            (("anxiety_distress", "High"), ("lifestyle_disruption", "High")),
            "AND",
            "High Concern",
            "Persistent anxiety coupled with disrupted sleep and lifestyle habits.",
        ),
        FuzzyRule(
            "R10",
            (("academic_stress", "High"), ("coping_safety", "Moderate"), ("social_stigma", "High")),
            "AND",
            "High Concern",
            "High academic strain without adequate social support or coping buffer.",
        ),
        FuzzyRule(
            "R11",
            (("depressive_mood", "High"),),
            "AND",
            "High Concern",
            "Elevated depressive mood alone warrants structured clinical assessment.",
        ),
        FuzzyRule(
            "R12",
            (("coping_safety", "High"),),
            "AND",
            "High Concern",
            "High coping deficit or safety burden requires timely counselor review.",
        ),
        # Sub-threshold / "Needs Further Assessment" combinations
        FuzzyRule(
            "R13",
            (("academic_stress", "High"), ("lifestyle_disruption", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "High academic pressure beginning to disrupt sleep and daily habits.",
        ),
        FuzzyRule(
            "R14",
            (("academic_stress", "Moderate"), ("anxiety_distress", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Sub-threshold academic stress and moderate anxiety warrant early intervention.",
        ),
        FuzzyRule(
            "R15",
            (("depressive_mood", "Moderate"), ("lifestyle_disruption", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Moderate low mood paired with irregular sleep/eating patterns.",
        ),
        FuzzyRule(
            "R16",
            (("anxiety_distress", "Moderate"), ("social_stigma", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Moderate emotional distress with reluctance to reach out for support.",
        ),
        FuzzyRule(
            "R17",
            (("lifestyle_disruption", "High"), ("academic_stress", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Marked sleep/lifestyle disruption under ongoing academic demands.",
        ),
        FuzzyRule(
            "R18",
            (("social_stigma", "High"), ("depressive_mood", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Strong isolation and stigma barriers alongside emerging mood symptoms.",
        ),
        FuzzyRule(
            "R19",
            (("coping_safety", "Moderate"), ("anxiety_distress", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Reduced coping flexibility during moderate anxiety.",
        ),
        FuzzyRule(
            "R20",
            (("academic_stress", "Moderate"), ("depressive_mood", "Moderate")),
            "AND",
            "Needs Further Assessment",
            "Co-occurring moderate academic pressure and emerging low mood.",
        ),
        # Lower concern combinations
        FuzzyRule(
            "R21",
            (
                ("academic_stress", "Low"),
                ("anxiety_distress", "Low"),
                ("depressive_mood", "Low"),
            ),
            "AND",
            "Lower Concern",
            "Low core academic, anxiety, and depressive distress indicators.",
        ),
        FuzzyRule(
            "R22",
            (
                ("depressive_mood", "Low"),
                ("lifestyle_disruption", "Low"),
                ("coping_safety", "Low"),
            ),
            "AND",
            "Lower Concern",
            "Healthy lifestyle stability and intact coping resilience.",
        ),
        FuzzyRule(
            "R23",
            (
                ("anxiety_distress", "Low"),
                ("social_stigma", "Low"),
                ("coping_safety", "Low"),
            ),
            "AND",
            "Lower Concern",
            "Low anxiety with supportive social connections and steady coping.",
        ),
        FuzzyRule(
            "R24",
            (("academic_stress", "Moderate"), ("depressive_mood", "Low"), ("anxiety_distress", "Low")),
            "AND",
            "Lower Concern",
            "Manageable semester stress without broader emotional impairment.",
        ),
    ]


def validate_rule_base(rules: list[FuzzyRule] | None = None) -> dict[str, Any]:
    """Validate structural integrity, consistency, and input-space coverage of fuzzy rules."""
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
                issues.append(f"{rule.rule_id}: unknown subscale '{sub}'.")
            if term not in INPUT_MF_PARAMS:
                issues.append(f"{rule.rule_id}: unknown term '{term}'.")

        signature = (rule.operator, tuple(sorted(rule.conditions)))
        if signature in seen_antecedents and seen_antecedents[signature] != rule.consequent:
            issues.append(f"{rule.rule_id}: contradictory rule signature detected.")
        seen_antecedents[signature] = rule.consequent

    # Coverage check across representative points spanning low, sub-threshold, high, and severe profiles
    probe_levels = [10.0, 35.0, 55.0, 80.0, 95.0]
    covered = 0
    total_probes = 0
    for acad in probe_levels:
        for mood in probe_levels:
            for anx in (15.0, 50.0, 85.0):
                sample = {
                    "academic_stress": acad,
                    "anxiety_distress": anx,
                    "depressive_mood": mood,
                    "lifestyle_disruption": (acad + mood) / 2.0,
                    "social_stigma": (anx + mood) / 2.0,
                    "coping_safety": max(10.0, mood * 0.85),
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
    """Run complete Mamdani fuzzification, rule inference, aggregation, and centroid defuzzification."""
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

    # Downsample aggregated output membership curve to 51 points for frontend plotting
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
