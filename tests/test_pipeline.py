"""End-to-end automated test suite covering 0-4 uniform scoring, reverse scoring, Domains A-F, AI engines, and routes."""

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
from config import LIKERT_LABELS
from core.assessment_engine import run_full_assessment
from core.kernel_hilbert import gaussian_rbf_kernel, hilbert_space_distance, load_model_bundle
from core.mamdani_fuzzy import evaluate_mamdani_fuzzy, gaussian_mf, validate_rule_base
from core.questionnaire import classify_domain_score, load_questionnaire, validate_and_score_responses
from core.safety_rules import evaluate_safety_rules


def _make_answers(distress_val: int = 1, safety_vals: list[int] | None = None) -> dict[str, int]:
    """Generate 0-4 raw answers where positive statements are set to (4 - distress_val)."""
    schema = load_questionnaire()
    safety = safety_vals or [0, 0, 0, 0]
    ans: dict[str, int] = {}
    s_idx = 0
    for q in schema["questions"]:
        q_id = q["id"]
        if q["is_safety"]:
            ans[q_id] = safety[s_idx]
            s_idx += 1
        else:
            ans[q_id] = (4 - distress_val) if q["reverse"] else distress_val
    return ans


class TestMentalHealthSystem(unittest.TestCase):
    def test_uniform_0_to_4_scale_and_48_statements_across_6_domains(self) -> None:
        self.assertEqual(
            LIKERT_LABELS,
            {0: "Never", 1: "Rarely", 2: "Occasionally", 3: "Often", 4: "Always"},
        )
        schema = load_questionnaire()
        self.assertEqual(len(schema["questions"]), 48)
        self.assertEqual(len(schema["subscales"]), 6)
        self.assertEqual([s["code"] for s in schema["subscales"]], ["A", "B", "C", "D", "E", "F"])
        safety_items = [q for q in schema["questions"] if q["is_safety"]]
        self.assertEqual(len(safety_items), 4)
        reverse_items = [q for q in schema["questions"] if q["reverse"]]
        self.assertGreaterEqual(len(reverse_items), 6)

    def test_reverse_scoring_and_four_domain_categories(self) -> None:
        # Verify exact Low / Moderate / High / Very High classification boundaries
        self.assertEqual(classify_domain_score(0.0), "Low")
        self.assertEqual(classify_domain_score(25.0), "Low")
        self.assertEqual(classify_domain_score(25.1), "Moderate")
        self.assertEqual(classify_domain_score(50.0), "Moderate")
        self.assertEqual(classify_domain_score(50.1), "High")
        self.assertEqual(classify_domain_score(75.0), "High")
        self.assertEqual(classify_domain_score(75.1), "Very High")
        self.assertEqual(classify_domain_score(100.0), "Very High")

        # All distress=0 (positive statements answered Always=4 -> reverse scored to 0) => Low across all domains
        low_proc = validate_and_score_responses(_make_answers(distress_val=0, safety_vals=[0, 0, 0, 0]))
        self.assertEqual(low_proc.total_raw_score, 0.0)
        self.assertEqual(low_proc.overall_category, "Low")
        for dom in low_proc.domain_summary:
            self.assertEqual(dom["category"], "Low")

        # All distress=4 (positive statements answered Never=0 -> reverse scored to 4) => Very High across all domains
        vh_proc = validate_and_score_responses(_make_answers(distress_val=4, safety_vals=[4, 4, 4, 4]))
        self.assertEqual(vh_proc.total_raw_score, 192.0)
        self.assertEqual(vh_proc.overall_category, "Very High")
        for dom in vh_proc.domain_summary:
            self.assertEqual(dom["category"], "Very High")

    def test_missing_answer_imputation_and_safety_enforcement(self) -> None:
        answers = _make_answers(distress_val=2, safety_vals=[0, 0, 0, 0])
        answers["Q03"] = ""  # type: ignore[assignment]
        answers["Q12"] = None  # type: ignore[assignment]
        processed = validate_and_score_responses(answers)
        self.assertEqual(processed.missing_count, 2)
        self.assertIn("Q03", processed.imputed_items)
        self.assertIn("Q12", processed.imputed_items)

        # Missing safety item (Q31) must raise ValueError
        bad = _make_answers()
        bad["Q31"] = ""  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            validate_and_score_responses(bad)

    def test_mamdani_fuzzy_validation_and_monotonicity(self) -> None:
        validation = validate_rule_base()
        self.assertTrue(validation["valid"])
        self.assertGreaterEqual(validation["coverage_percent"], 95.0)
        self.assertEqual(validation["issues"], [])

        self.assertAlmostEqual(float(gaussian_mf(62.5, 62.5, 14.0)), 1.0, places=6)

        low_res = evaluate_mamdani_fuzzy(
            {
                "stress_anxiety": 12.0,
                "sleep_disorder": 12.0,
                "social_connectedness": 12.0,
                "depression": 10.0,
                "physical_wellbeing": 12.0,
                "areas_of_distress": 12.0,
            }
        )
        high_res = evaluate_mamdani_fuzzy(
            {
                "stress_anxiety": 88.0,
                "sleep_disorder": 85.0,
                "social_connectedness": 85.0,
                "depression": 90.0,
                "physical_wellbeing": 82.0,
                "areas_of_distress": 90.0,
            }
        )
        self.assertLess(low_res["fuzzy_score"], high_res["fuzzy_score"])
        self.assertEqual(low_res["fuzzy_tier"], "Lower Concern")
        self.assertIn(high_res["fuzzy_tier"], ("High Concern", "Urgent Safety Concern"))

    def test_gaussian_rbf_and_hilbert_space_distance_properties(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 3.0, 4.0])
        gamma = 0.1

        self.assertAlmostEqual(gaussian_rbf_kernel(x, x, gamma), 1.0, places=7)
        self.assertAlmostEqual(hilbert_space_distance(x, x, gamma), 0.0, places=7)

        d_xy = hilbert_space_distance(x, y, gamma)
        d_yx = hilbert_space_distance(y, x, gamma)
        self.assertAlmostEqual(d_xy, d_yx, places=7)
        self.assertGreater(d_xy, 0.0)
        self.assertLessEqual(d_xy, np.sqrt(2.0) + 1e-7)

        bundle = load_model_bundle()
        self.assertIn("rbf_svm", bundle)
        self.assertEqual(bundle["validation_report"]["num_features"], 54)

    def test_safety_rule_engine_overrides_low_domains(self) -> None:
        answers = _make_answers(distress_val=0, safety_vals=[0, 3, 0, 0])
        res = run_full_assessment(answers)
        self.assertEqual(res["safety"]["highest_classification"], "CLASS_A_CRITICAL")
        self.assertTrue(res["safety"]["trigger_alert"])
        self.assertEqual(res["final_tier"], "Urgent Safety Concern")

        clear = evaluate_safety_rules({"Q31": 0, "Q32": 0, "Q47": 0, "Q48": 0}, {"depression": 15.0})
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

            urgent_res = run_full_assessment(_make_answers(distress_val=3, safety_vals=[3, 3, 2, 2]))
            save_assessment(uid, "teststudent", urgent_res, db_path=db_path)

            alerts = get_open_safety_alerts(db_path=db_path)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["severity"], "Critical")

    def test_flask_web_and_api_routes(self) -> None:
        app = create_app(seed_db=True)
        app.config["TESTING"] = True
        client = app.test_client()

        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/api/model/metrics").status_code, 200)

        api_resp = client.post("/api/assess", json=_make_answers(distress_val=2, safety_vals=[0, 0, 0, 0]))
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()
        self.assertIn("domain_summary", data)
        self.assertEqual(len(data["domain_summary"]), 6)
        self.assertIn("domain_categories", data)

        resp = client.post("/login", data={"username": "counselor", "password": "counselor123"}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Counselor Triage", resp.data)
        self.assertEqual(client.get("/counselor/governance").status_code, 200)

        client.get("/logout")
        resp_s = client.post("/login", data={"username": "student1", "password": "student123"}, follow_redirects=True)
        self.assertEqual(resp_s.status_code, 200)
        self.assertIn(b"My Wellness", resp_s.data)
        self.assertEqual(client.get("/student/assessment").status_code, 200)


if __name__ == "__main__":
    unittest.main()
