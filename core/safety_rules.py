"""Layer 3c: Deterministic Safety Rule Engine with rule classification and hard alert overrides."""

from __future__ import annotations

from typing import Any


def evaluate_safety_rules(
    safety_raw: dict[str, int],
    subscale_scores: dict[str, float],
) -> dict[str, Any]:
    """Run urgent risk checks and classify safety rules deterministically.

    Rule Classifications:
    - CLASS_A_CRITICAL: Immediate self-harm/crisis risk -> forces Urgent Safety Concern + alert trigger.
    - CLASS_B_HIGH_PRIORITY: Elevated passive ideation or hopelessness -> requires human counselor review
      and enforces a minimum tier of High Concern.
    - CLASS_C_MONITORING: Mild passive distress indicator -> logged for routine follow-up.
    """
    q45 = int(safety_raw.get("Q45", 0))  # life not worth living
    q46 = int(safety_raw.get("Q46", 0))  # self-harm thoughts
    q47 = int(safety_raw.get("Q47", 0))  # unable to stay safe
    q48 = int(safety_raw.get("Q48", 0))  # acute crisis right now
    safety_total = q45 + q46 + q47 + q48
    depressive_mood = float(subscale_scores.get("depressive_mood", 0.0))

    triggered_rules: list[dict[str, str]] = []

    # Class A — Critical Immediate Override Rules
    if q48 >= 2:
        triggered_rules.append(
            {
                "rule_id": "SR-A1",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "Student reported active acute emotional crisis requiring urgent help (Q48 >= 2).",
            }
        )
    if q47 >= 2:
        triggered_rules.append(
            {
                "rule_id": "SR-A2",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "Student reported difficulty staying safe when overwhelmed (Q47 >= 2).",
            }
        )
    if q46 >= 2:
        triggered_rules.append(
            {
                "rule_id": "SR-A3",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "Student reported recurrent self-harm thoughts (Q46 >= 2).",
            }
        )
    if q45 >= 3 or safety_total >= 5:
        triggered_rules.append(
            {
                "rule_id": "SR-A4",
                "classification": "CLASS_A_CRITICAL",
                "action": "Immediate Crisis Escalation",
                "reason": "Elevated composite safety burden or frequent hopelessness about life (Q45 >= 3 or safety sum >= 5).",
            }
        )

    # Class B — High Priority Counselor Review Rules
    if not triggered_rules and (q45 == 2 or (max(q46, q47, q48) == 1 and depressive_mood >= 65.0)):
        triggered_rules.append(
            {
                "rule_id": "SR-B1",
                "classification": "CLASS_B_HIGH_PRIORITY",
                "action": "Priority Counselor Review",
                "reason": "Passive safety indicator combined with elevated depressive mood requires human clinical review.",
            }
        )
    elif not triggered_rules and safety_total >= 2 and depressive_mood >= 55.0:
        triggered_rules.append(
            {
                "rule_id": "SR-B2",
                "classification": "CLASS_B_HIGH_PRIORITY",
                "action": "Priority Counselor Review",
                "reason": "Multiple low-level safety responses with moderate-to-high depressive mood.",
            }
        )

    # Class C — Monitoring Watch Rules
    if not triggered_rules and safety_total == 1:
        triggered_rules.append(
            {
                "rule_id": "SR-C1",
                "classification": "CLASS_C_MONITORING",
                "action": "Scheduled Follow-up Check",
                "reason": "Single rare safety response recorded; flagged for gentle follow-up check-in.",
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
