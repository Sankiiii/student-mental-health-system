"""Layer 3c: Deterministic Safety Rule Engine with rule classification and hard alert overrides."""

from __future__ import annotations

from typing import Any


def evaluate_safety_rules(
    safety_raw: dict[str, int],
    subscale_scores: dict[str, float],
) -> dict[str, Any]:
    """Run urgent risk checks across safety screening statements and classify rules deterministically.

    Safety statements (Domains D & F):
    - Q31: Life feels not worth living
    - Q32: Unable to keep self safe when overwhelmed by emotional pain
    - Q47: Trapped in severe emotional distress with no healthy way to cope
    - Q48: Immediate emotional crisis needing urgent support right now
    """
    q31 = int(safety_raw.get("Q31", 0))
    q32 = int(safety_raw.get("Q32", 0))
    q47 = int(safety_raw.get("Q47", 0))
    q48 = int(safety_raw.get("Q48", 0))
    safety_vals = [int(v) for v in safety_raw.values()]
    safety_total = sum(safety_vals)
    depression_pct = float(subscale_scores.get("depression", 0.0))

    triggered_rules: list[dict[str, str]] = []

    # Class A — Critical Immediate Override Rules
    if q48 >= 2:
        triggered_rules.append(
            {
                "rule_id": "SR-A1",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "Student indicated an immediate emotional crisis requiring urgent support (Q48 >= 2).",
            }
        )
    if q32 >= 2:
        triggered_rules.append(
            {
                "rule_id": "SR-A2",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "Student reported difficulty staying safe during emotional overwhelm (Q32 >= 2).",
            }
        )
    if q31 >= 3 or q47 >= 3 or safety_total >= 5:
        triggered_rules.append(
            {
                "rule_id": "SR-A3",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "High composite safety burden or frequent hopelessness about life (Q31/Q47 >= 3 or safety sum >= 5).",
            }
        )

    # Class B — High Priority Counselor Review Rules
    if not triggered_rules and (
        q31 == 2 or q47 == 2 or (max(safety_vals, default=0) == 1 and depression_pct >= 62.5)
    ):
        triggered_rules.append(
            {
                "rule_id": "SR-B1",
                "classification": "CLASS_B_HIGH_PRIORITY",
                "action": "Priority Counselor Review",
                "reason": "Elevated safety screening item paired with depressive distress requires prompt human clinical review.",
            }
        )
    elif not triggered_rules and safety_total >= 2 and depression_pct >= 50.0:
        triggered_rules.append(
            {
                "rule_id": "SR-B2",
                "classification": "CLASS_B_HIGH_PRIORITY",
                "action": "Priority Counselor Review",
                "reason": "Multiple low-level safety indicators alongside High depression domain score.",
            }
        )

    # Class C — Monitoring Watch Rules
    if not triggered_rules and safety_total == 1:
        triggered_rules.append(
            {
                "rule_id": "SR-C1",
                "classification": "CLASS_C_MONITORING",
                "action": "Scheduled Follow-up Check",
                "reason": "Single rare safety indicator recorded; scheduled for routine counselor monitoring.",
            }
        )

    has_critical = any(r["classification"] == "CLASS_A_CRITICAL" for r in triggered_rules)
    has_high_priority = any(r["classification"] == "CLASS_B_HIGH_PRIORITY" for r in triggered_rules)

    if has_critical:
        highest_class = "CLASS_A_CRITICAL"
        override_tier: str | None = "Urgent Safety Concern"
        trigger_alert = True
        human_review_required = True
    elif has_high_priority:
        highest_class = "CLASS_B_HIGH_PRIORITY"
        override_tier = "High Concern"
        trigger_alert = True
        human_review_required = True
    elif triggered_rules:
        highest_class = "CLASS_C_MONITORING"
        override_tier = None
        trigger_alert = False
        human_review_required = False
    else:
        highest_class = "CLEAR"
        override_tier = None
        trigger_alert = False
        human_review_required = False

    return {
        "highest_classification": highest_class,
        "trigger_alert": trigger_alert,
        "human_review_required": human_review_required,
        "override_tier": override_tier,
        "safety_total": safety_total,
        "triggered_rules": triggered_rules,
    }
