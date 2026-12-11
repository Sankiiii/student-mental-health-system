"""Layer 5: Tiered Intervention, Psychoeducation, Self-Help, and Referral Engine for Domains A-F."""

from __future__ import annotations

from typing import Any


def build_intervention_plan(
    final_tier: str,
    subscale_scores: dict[str, float],
    safety_result: dict[str, Any],
) -> dict[str, Any]:
    """Generate personalized, non-stigmatizing recommendations aligned with Domains A-F."""
    stress_release: list[dict[str, str]] = [
        {
            "title": "4-7-8 Paced Breathing (5 minutes)",
            "detail": "Inhale for 4 seconds, hold for 7 seconds, exhale slowly for 8 seconds to settle rapid heartbeat and nervous tension.",
        },
        {
            "title": "Guided Body-Scan Meditation (10 minutes)",
            "detail": "Brief daily mindfulness to release muscle tension and interrupt repetitive worrying thoughts.",
        },
        {
            "title": "Physical Workout & Movement (30 minutes, 4-5x/week)",
            "detail": "Regular brisk walking, jogging, yoga, or campus sports—consistent movement strengthens both physical state and mood.",
        },
    ]

    psychoeducation: list[dict[str, str]] = [
        {
            "title": "Understanding Domain-Level Stress Signals",
            "detail": "Moderate or High scores in sleep, anxiety, or academic distress are early signals—addressing them early prevents burnout.",
        },
        {
            "title": "Confidential Help Without Stigma",
            "detail": "Seeking campus counseling is confidential and separate from academic evaluation; early support improves semester focus.",
        },
    ]

    self_help: list[dict[str, str]] = [
        {
            "title": "Structured Study & Assignment Blocks",
            "detail": "Break coursework into 45-minute focus blocks with 10-minute screen-free breaks to protect concentration and attendance.",
        },
        {
            "title": "Healthy Coping Over Avoidance",
            "detail": "Replace late-night caffeine, smoking/vaping, or skipped meals with short recovery walks and scheduled rest.",
        },
    ]

    # Targeted domain-specific additions when any domain reaches High / Very High (> 50%)
    if subscale_scores.get("sleep_disorder", 0.0) > 50.0:
        self_help.insert(
            0,
            {
                "title": "Domain B — Sleep Hygiene Reset",
                "detail": "Keep a consistent wake time, avoid caffeine after 3 PM, and disconnect from screens 45 minutes before sleep.",
            },
        )
    if subscale_scores.get("social_connectedness", 0.0) > 50.0:
        psychoeducation.insert(
            0,
            {
                "title": "Domain C — Rebuilding Campus Belonging",
                "detail": "Reach out to one trusted classmate, mentor, or campus counselor—sharing pressure early reduces isolation and stigma.",
            },
        )
    if subscale_scores.get("physical_wellbeing", 0.0) > 50.0:
        stress_release.insert(
            0,
            {
                "title": "Domain E — Somatic & Physical Well-Being Reset",
                "detail": "Schedule at least 30 minutes of moderate physical activity beyond academic routine and check persistent physical pain with campus health services.",
            },
        )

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
            "Multiple domains reflect High or Very High strain. We strongly recommend scheduling "
            "a confidential one-on-one session with a campus counselor this week."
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
            "Re-assessment follow-up scheduled in 7 days to track domain recovery.",
        ]
    elif final_tier == "Needs Further Assessment":
        referral_level = "Guided Self-Help & Early Check-In"
        follow_up_days = 14
        primary_action = (
            "You are showing Moderate/sub-threshold strain in key well-being domains. Starting structured "
            "stress-release habits now and checking in early can prevent escalation."
        )
        urgent_contacts = []
        professional_referral = [
            "Optional drop-in consultation at the University Student Wellness Cell.",
            "Consider joining a campus mindfulness, sleep, or peer support workshop.",
            "Follow-up check-in scheduled in 14 days to monitor changes.",
        ]
    else:
        referral_level = "Preventive Self-Care & Periodic Monitoring"
        follow_up_days = 30
        primary_action = (
            "Your domain scores indicate lower current concern. Continue protective habits—rest, "
            "exercise, and social connection—and retake this check-in before exam periods."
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
