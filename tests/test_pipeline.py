"""End-to-end automated test suite covering Layers 1-6, math invariants, safety overrides, and routes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import create_app
from backend.database import (
    authenticate_user,
    create_user,
    get_open_safety_alerts,
    init_database,
    record_consent,
    save_assessment,
)
from core.assessment_engine import run_full_assessment
from core.kernel_hilbert import gaussian_rbf_kernel, hilbert_space_distance, load_model_bundle
from core.mamdani_fuzzy import evaluate_mamdani_fuzzy, gaussian_mf, validate_rule_base
from core.questionnaire import load_questionnaire, validate_and_score_responses
from core.safety_rules import evaluate_safety_rules


def _make_answers(default_val: int = 1, coping_val: int = 3, safety_vals: list[int] | None = None) -> dict[str, int]:
    safety = safety_vals or [0, 0, 0, 0]
    ans: dict[str, int] = {}
    for i in range(1, 41):
        ans[f"Q{i:02d}"] = default_val
    for i in range(41, 45):
        ans[f"Q{i:02d}"] = coping_val
    for idx, q_num in enumerate(range(45, 49)):
        ans[f"Q{q_num:02d}"] = safety[idx]
    return ans


class TestMentalHealthSystem(unittest.TestCase):
    def test_questionnaire_schema_has_48_items(self) -> None:
        schema = load_questionnaire()
        self.assertEqual(len(schema["questions"]), 48)
        self.assertEqual(len(schema["subscales"]), 6)
        safety_items = [q for q in schema["questions"] if q["is_safety"]]
        self.assertEqual(len(safety_items), 4)

    def test_missing_answer_imputation_and_safety_enforcement(self) -> None:
        answers = _make_answers(default_val=2, coping_val=2, safety_vals=[0, 0, 0, 0])
        answers["Q03"] = ""  # type: ignore[assignment]
        answers["Q12"] = None  # type: ignore[assignment]
        processed = validate_and_score_responses(answers)
        self.assertEqual(processed.missing_count, 2)
        self.assertIn("Q03", processed.imputed_items)
        self.assertIn("Q12", processed.imputed_items)

        # Missing safety item must raise ValueError
        bad = _make_answers()
        bad["Q46"] = ""  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            validate_and_score_responses(bad)

    def test_mamdani_fuzzy_validation_and_monotonicity(self) -> None:
        validation = validate_rule_base()
        self.assertTrue(validation["valid"])
        self.assertGreaterEqual(validation["coverage_percent"], 95.0)
        self.assertEqual(validation["issues"], [])

        # Gaussian membership peaks at center
        self.assertAlmostEqual(float(gaussian_mf(50.0, 50.0, 16.0)), 1.0, places=6)

        low_res = evaluate_mamdani_fuzzy(
            {
                "academic_stress": 15.0,
                "anxiety_distress": 15.0,
                "depressive_mood": 10.0,
                "lifestyle_disruption": 15.0,
                "social_stigma": 10.0,
                "coping_safety": 10.0,
            }
        )
        high_res = evaluate_mamdani_fuzzy(
            {
                "academic_stress": 85.0,
                "anxiety_distress": 85.0,
                "depressive_mood": 85.0,
                "lifestyle_disruption": 80.0,
                "social_stigma": 80.0,
                "coping_safety": 75.0,
            }
        )
        self.assertLess(low_res["fuzzy_score"], high_res["fuzzy_score"])
        self.assertEqual(low_res["fuzzy_tier"], "Lower Concern")
        self.assertIn(high_res["fuzzy_tier"], ("High Concern", "Urgent Safety Concern"))

    def test_gaussian_rbf_and_hilbert_space_distance_properties(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 3.0, 4.0])
        gamma = 0.1

        # Identity: K(x, x) = 1 and d_H(x, x) = 0
        self.assertAlmostEqual(gaussian_rbf_kernel(x, x, gamma), 1.0, places=7)
        self.assertAlmostEqual(hilbert_space_distance(x, x, gamma), 0.0, places=7)

        # Symmetry & bounds: 0 < d_H(x, y) <= sqrt(2)
        d_xy = hilbert_space_distance(x, y, gamma)
        d_yx = hilbert_space_distance(y, x, gamma)
        self.assertAlmostEqual(d_xy, d_yx, places=7)
        self.assertGreater(d_xy, 0.0)
        self.assertLessEqual(d_xy, np.sqrt(2.0) + 1e-7)

        bundle = load_model_bundle()
        self.assertIn("rbf_svm", bundle)
        self.assertIn("prototypes", bundle)

    def test_safety_rule_engine_overrides_low_subscales(self) -> None:
        # Even if other subscales are low, Q46=3 must trigger CLASS_A_CRITICAL override
        answers = _make_answers(default_val=0, coping_val=4, safety_vals=[0, 3, 0, 0])
        res = run_full_assessment(answers)
        self.assertEqual(res["safety"]["highest_classification"], "CLASS_A_CRITICAL")
        self.assertTrue(res["safety"]["trigger_alert"])
        self.assertEqual(res["final_tier"], "Urgent Safety Concern")

        clear = evaluate_safety_rules({"Q45": 0, "Q46": 0, "Q47": 0, "Q48": 0}, {"depressive_mood": 20.0})
        self.assertEqual(clear["highest_classification"], "CLEAR")
        self.assertFalse(clear["trigger_alert"])

    def test_database_persistence_and_alert_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            init_database(db_path=db_path, seed=False)
            uid = create_user("teststudent", "Test Student", "secret123", "student", "MCA", 2, db_path=db_path)
            auth = authenticate_user("teststudent", "secret123", db_path=db_path)
            self.assertIsNotNone(auth)
            record_consent(uid, "teststudent", db_path=db_path)

            urgent_res = run_full_assessment(_make_answers(default_val=3, coping_val=0, safety_vals=[3, 3, 2, 2]))
            save_assessment(uid, "teststudent", urgent_res, db_path=db_path)

            alerts = get_open_safety_alerts(db_path=db_path)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["severity"], "Critical")

    def test_flask_web_and_api_routes(self) -> None:
        app = create_app(seed_db=True)
        app.config["TESTING"] = True
        client = app.test_client()

        # Public & API routes
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/api/model/metrics").status_code, 200)

        api_resp = client.post("/api/assess", json=_make_answers(default_val=2, coping_val=2, safety_vals=[0, 0, 0, 0]))
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()
        self.assertIn("final_tier", data)
        self.assertIn("output_graph", data)

        # Counselor login & dashboard access
        resp = client.post("/login", data={"username": "counselor", "password": "counselor123"}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Counselor Triage", resp.data)
        self.assertEqual(client.get("/counselor/governance").status_code, 200)

        # Student login & history/assessment access
        client.get("/logout")
        resp_s = client.post("/login", data={"username": "student1", "password": "student123"}, follow_redirects=True)
        self.assertEqual(resp_s.status_code, 200)
        self.assertIn(b"My Wellness", resp_s.data)
        self.assertEqual(client.get("/student/assessment").status_code, 200)


if __name__ == "__main__":
    unittest.main()
