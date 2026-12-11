"""Layer 5: Tiered Intervention, Psychoeducation, Self-Help, and Referral Engine."""

from __future__ import annotations

from typing import Any


def build_intervention_plan(
    final_tier: str,
    subscale_scores: dict[str, float],
    safety_result: dict[str, Any],
) -> dict[str, Any]:
    """Generate personalized, non-stigmatizing recommendations aligned with Layer 5."""
    stress_release: list[dict[str, str]] = [
        {
            "title": "4-7-8 Paced Breathing (5 minutes)",
            "detail": "Inhale for 4 seconds, hold for 7 seconds, exhale slowly for 8 seconds to lower acute nervous system tension before exams or sleep.",
        },
        {
            "title": "Guided Body-Scan Meditation (10 minutes)",
            "detail": "Practice brief daily mindfulness focusing on posture and muscle release to interrupt repetitive worry and rumination.",
        },
        {
            "title": "Moderate Physical Activity (25-30 minutes, 4x/week)",
            "detail": "Brisk campus walking, jogging, yoga, or sports—evidence shows regular movement buffers academic stress and low mood.",
        },
    ]

    psychoeducation: list[dict[str, str]] = [
        {
            "title": "Understanding Sub-Threshold Stress",
            "detail": "Feeling worn down before reaching a clinical diagnosis is common among university students; addressing strain early prevents burnout.",
        },
        {
            "title": "Separating Help-Seeking from Weakness",
            "detail": "Seeking confidential counseling does not harm academic standing—research shows early support improves focus and semester completion.",
        },
    ]

    self_help: list[dict[str, str]] = [
        {
            "title": "Structured Study-Rest Blocks",
            "detail": "Break large assignments into 45-minute focus blocks with 10-minute screen-free breaks to reduce avoidance and fatigue.",
        },
        {
            "title": "Sleep & Meal Consistency Check",
            "detail": "Keep a fixed wake time, reduce late-night phone scrolling 45 minutes before bed, and avoid skipping meals during exam weeks.",
        },
    ]

    # Targeted domain-specific additions
    if subscale_scores.get("lifestyle_disruption", 0.0) >= 50.0:
        self_help.insert(
            0,
            {
                "title": "Sleep Hygiene & Balanced Eating Reset",
                "detail": "Limit caffeine after 3 PM, schedule regular meals, and add 20 minutes of daylight walking to stabilize energy and mood.",
            },
        )
    if subscale_scores.get("social_stigma", 0.0) >= 50.0:
        psychoeducation.insert(
            0,
            {
                "title": "Confidential Support Without Judgment",
                "detail": "Campus counseling records are confidential and separate from academic transcripts. Talking with one trusted peer or counselor reduces isolation.",
            },
        )

    # Tier-specific referral, human review, and urgent support actions
    if final_tier == "Urgent Safety Concern" or safety_result.get("highest_classification") == "CLASS_A_CRITICAL":
        referral_level = "Immediate Human Crisis Intervention"
        follow_up_days = 1
        primary_action = (
            "Please connect with urgent crisis support right away. Your case has been prioritized "
            "for immediate counselor review—you do not have to carry this alone."
        )
        urgent_contacts = [
            {
                "name": "Tele-MANAS (24x7 National Mental Health Helpline - India)",
                "contact": "Call 14416 or 1-800-891-4416",
                "note": "Free, confidential, 24/7 multilingual mental health crisis support.",
            },
            {
                "name": "KIRAN Mental Health Rehabilitation Helpline",
                "contact": "Call 1800-599-0019",
                "note": "24/7 psychological crisis counseling and guidance.",
            },
            {
                "name": "University Counseling & Emergency Desk",
                "contact": "Contact Campus Wellness Center / Warden / Duty Counselor Immediately",
                "note": "An automated priority alert has been logged on the Counselor Dashboard.",
            },
        ]
        professional_referral = [
            "Immediate same-day counselor or clinical psychologist contact.",
            "Stay with a trusted friend, family member, or campus staff member until connected.",
            "Mandatory 24-hour safety follow-up by the counseling team.",
        ]
    elif final_tier == "High Concern":
        referral_level = "Priority Professional Referral & Human Review"
        follow_up_days = 7
        primary_action = (
            "Your responses reflect sustained emotional or academic distress. We strongly recommend "
            "scheduling a confidential one-on-one session with a campus counselor this week."
        )
        urgent_contacts = [
            {
                "name": "Tele-MANAS Helpline (24x7)",
                "contact": "14416 / 1-800-891-4416",
                "note": "Available anytime if distress feels overwhelming before your appointment.",
            }
        ]
        professional_referral = [
            "Book a confidential campus counseling intake within 3-5 days.",
            "Flagged for Counselor Dashboard human review and personalized care planning.",
            "Re-assessment follow-up scheduled in 7 days to track progress.",
        ]
    elif final_tier == "Needs Further Assessment":
        referral_level = "Guided Self-Help & Early Check-In"
        follow_up_days = 14
        primary_action = (
            "You are experiencing moderate/sub-threshold pressure. Starting structured stress-release "
            "habits now and checking in with a peer mentor or counselor can prevent escalation."
        )
        urgent_contacts = []
        professional_referral = [
            "Optional drop-in consultation at the University Student Wellness Cell.",
            "Consider joining a campus stress-management or mindfulness group session.",
            "Follow-up check-in scheduled in 14 days to monitor changes.",
        ]
    else:
        referral_level = "Preventive Self-Care & Periodic Monitoring"
        follow_up_days = 30
        primary_action = (
            "Your screening indicates lower current concern. Continue protective habits—sleep, "
            "movement, and social connection—and retake this check-in before exam periods."
        )
        urgent_contacts = []
        professional_referral = [
            "No urgent clinical referral required at this time.",
            "Campus counseling remains open anytime as a proactive resource.",
            "Routine wellness check-in suggested in 30 days.",
        ]

    return {
        "referral_level": referral_level,
        "follow_up_days": follow_up_days,
        "primary_action": primary_action,
        "stress_release": stress_release,
        "psychoeducation": psychoeducation,
        "self_help": self_help,
        "professional_referral": professional_referral,
        "urgent_contacts": urgent_contacts,
    }
