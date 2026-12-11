"""Generate a realistic 600-student university survey dataset for Domains A-F (0-4 uniform scale)."""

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
    """Create a reproducible 600-student dataset across Domains A-F and 4 risk tiers.

    Positive statements ('reverse': true) are generated in raw response orientation
    (higher raw score = healthier/more positive) so reverse scoring (4 - raw) is
    exercised identically during training and live student inference.
    """
    rng = np.random.default_rng(seed)

    with QUESTIONNAIRE_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    questions = schema["questions"]

    tier_counts = [
        ("Lower Concern", int(n_samples * 0.36)),
        ("Needs Further Assessment", int(n_samples * 0.34)),
        ("High Concern", int(n_samples * 0.22)),
    ]
    assigned = sum(count for _, count in tier_counts)
    tier_counts.append(("Urgent Safety Concern", n_samples - assigned))

    # Latent distress intensity (0..4 scale, higher = more distress) per domain
    tier_profiles = {
        "Lower Concern": {
            "stress_anxiety": 0.90,
            "sleep_disorder": 0.85,
            "social_connectedness": 0.75,
            "depression": 0.60,
            "physical_wellbeing": 0.85,
            "areas_of_distress": 0.95,
            "safety": 0.03,
        },
        "Needs Further Assessment": {
            "stress_anxiety": 2.05,
            "sleep_disorder": 1.95,
            "social_connectedness": 1.75,
            "depression": 1.65,
            "physical_wellbeing": 1.90,
            "areas_of_distress": 2.15,
            "safety": 0.12,
        },
        "High Concern": {
            "stress_anxiety": 3.05,
            "sleep_disorder": 2.95,
            "social_connectedness": 2.80,
            "depression": 2.90,
            "physical_wellbeing": 2.85,
            "areas_of_distress": 3.10,
            "safety": 0.45,
        },
        "Urgent Safety Concern": {
            "stress_anxiety": 3.45,
            "sleep_disorder": 3.35,
            "social_connectedness": 3.25,
            "depression": 3.55,
            "physical_wellbeing": 3.20,
            "areas_of_distress": 3.50,
            "safety": 2.75,
        },
    }

    departments = ["MCA", "B.Tech CSE", "MBA", "B.Sc Data Science", "B.Com", "M.Sc Psychology"]
    semesters = [1, 2, 3, 4, 5, 6]
    safety_ids = [q["id"] for q in questions if q["is_safety"]]

    rows: list[dict[str, object]] = []
    student_idx = 1

    for tier_name, count in tier_counts:
        profile = tier_profiles[tier_name]
        for _ in range(count):
            person_noise = rng.normal(0.0, 0.34)
            row: dict[str, object] = {
                "student_code": f"STU{student_idx:04d}",
                "department": str(rng.choice(departments)),
                "semester": int(rng.choice(semesters)),
            }

            for q in questions:
                q_id = q["id"]
                dom = q["subscale"]
                if q["is_safety"]:
                    if tier_name == "Urgent Safety Concern":
                        val = int(np.clip(np.round(profile["safety"] + rng.normal(0.0, 0.55)), 1, 4))
                    else:
                        prob_one = 0.03 if tier_name == "Lower Concern" else (
                            0.08 if tier_name == "Needs Further Assessment" else 0.18
                        )
                        val = 1 if rng.random() < prob_one else 0
                else:
                    distress_val = float(np.clip(np.round(rng.normal(profile[dom] + person_noise, 0.72)), 0, 4))
                    # Convert positive statements into raw orientation so 4 - raw = distress_val
                    val = int(4 - distress_val) if q["reverse"] else int(distress_val)

                row[q_id] = val

            if tier_name == "Urgent Safety Concern":
                if max(int(row[sid]) for sid in safety_ids) < 2:
                    flag_q = str(rng.choice(safety_ids))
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
