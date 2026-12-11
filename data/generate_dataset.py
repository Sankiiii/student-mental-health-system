"""Generate a realistic 600-student university survey dataset for model training and validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from config import DATASET_PATH, QUESTIONNAIRE_PATH


def generate_student_dataset(
    n_samples: int = 600,
    seed: int = 42,
    output_path: Path = DATASET_PATH,
) -> Path:
    """Create a reproducible synthetic university survey dataset across 4 risk tiers.

    The tier distribution reflects university screening epidemiology reported in
    literature (substantial sub-threshold group, moderate high-concern group,
    and smaller urgent-safety group).
    """
    rng = np.random.default_rng(seed)

    with QUESTIONNAIRE_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    questions = schema["questions"]

    # Class distribution: Lower (36%), Needs Further Assessment (34%), High (22%), Urgent (8%)
    tier_counts = [
        ("Lower Concern", int(n_samples * 0.36)),
        ("Needs Further Assessment", int(n_samples * 0.34)),
        ("High Concern", int(n_samples * 0.22)),
    ]
    assigned = sum(count for _, count in tier_counts)
    tier_counts.append(("Urgent Safety Concern", n_samples - assigned))

    # Mean latent distress profile (0..4 scale) per subscale for each risk tier
    tier_profiles = {
        "Lower Concern": {
            "academic_stress": 1.15,
            "anxiety_distress": 0.85,
            "depressive_mood": 0.65,
            "lifestyle_disruption": 1.10,
            "social_stigma": 0.90,
            "coping_resilience": 3.10,  # high raw score before reverse-scoring
            "safety": 0.03,
        },
        "Needs Further Assessment": {
            "academic_stress": 2.35,
            "anxiety_distress": 2.05,
            "depressive_mood": 1.75,
            "lifestyle_disruption": 2.25,
            "social_stigma": 1.90,
            "coping_resilience": 2.05,
            "safety": 0.12,
        },
        "High Concern": {
            "academic_stress": 3.20,
            "anxiety_distress": 3.10,
            "depressive_mood": 2.95,
            "lifestyle_disruption": 2.95,
            "social_stigma": 2.85,
            "coping_resilience": 1.05,
            "safety": 0.45,
        },
        "Urgent Safety Concern": {
            "academic_stress": 3.45,
            "anxiety_distress": 3.45,
            "depressive_mood": 3.55,
            "lifestyle_disruption": 3.25,
            "social_stigma": 3.30,
            "coping_resilience": 0.65,
            "safety": 2.65,
        },
    }

    departments = ["MCA", "B.Tech CSE", "MBA", "B.Sc Data Science", "B.Com", "M.Sc Psychology"]
    semesters = [1, 2, 3, 4, 5, 6]

    rows: list[dict[str, object]] = []
    student_idx = 1

    for tier_name, count in tier_counts:
        profile = tier_profiles[tier_name]
        for _ in range(count):
            # Add individual student baseline shift to create realistic overlap across tiers
            person_noise = rng.normal(0.0, 0.35)
            row: dict[str, object] = {
                "student_code": f"STU{student_idx:04d}",
                "department": str(rng.choice(departments)),
                "semester": int(rng.choice(semesters)),
            }

            for q in questions:
                q_id = q["id"]
                subscale = q["subscale"]
                if q["is_safety"]:
                    if tier_name == "Urgent Safety Concern":
                        mean = profile["safety"] + rng.normal(0.0, 0.55)
                        val = int(np.clip(np.round(mean), 1, 4))
                    else:
                        # Rarely non-zero for non-urgent tiers; capped at 1 so labels stay consistent
                        prob_one = 0.03 if tier_name == "Lower Concern" else (
                            0.08 if tier_name == "Needs Further Assessment" else 0.18
                        )
                        val = 1 if rng.random() < prob_one else 0
                elif subscale == "coping_safety" and q["reverse"]:
                    mean = profile["coping_resilience"] - 0.5 * person_noise
                    val = int(np.clip(np.round(rng.normal(mean, 0.72)), 0, 4))
                else:
                    mean = profile[subscale] + person_noise
                    val = int(np.clip(np.round(rng.normal(mean, 0.72)), 0, 4))

                row[q_id] = val

            # Ensure Urgent Safety Concern rows always have at least one clear safety flag (>= 2)
            if tier_name == "Urgent Safety Concern":
                safety_vals = [int(row["Q45"]), int(row["Q46"]), int(row["Q47"]), int(row["Q48"])]
                if max(safety_vals) < 2:
                    flag_q = str(rng.choice(["Q45", "Q46", "Q47", "Q48"]))
                    row[flag_q] = int(rng.integers(2, 5))

            row["risk_tier"] = tier_name
            rows.append(row)
            student_idx += 1

    rng.shuffle(rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["student_code", "department", "semester"] + [q["id"] for q in questions] + ["risk_tier"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


if __name__ == "__main__":
    path = generate_student_dataset()
    print(f"Generated dataset at: {path}")
