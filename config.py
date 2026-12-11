"""Application configuration with portable, cross-platform file paths."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

QUESTIONNAIRE_PATH = DATA_DIR / "questionnaire_48.json"
DATASET_PATH = DATA_DIR / "student_survey_600.csv"
DATABASE_PATH = DATA_DIR / "mental_health.db"
MODEL_ARTIFACT_PATH = MODELS_DIR / "risk_model.joblib"
VALIDATION_REPORT_PATH = MODELS_DIR / "validation_report.json"

SECRET_KEY = os.environ.get("SMHS_SECRET_KEY", "smhs-university-local-dev-key-change-in-prod")
APP_HOST = os.environ.get("SMHS_HOST", "127.0.0.1")
APP_PORT = int(os.environ.get("SMHS_PORT", "5000"))

RISK_TIERS = [
    "Lower Concern",
    "Needs Further Assessment",
    "High Concern",
    "Urgent Safety Concern",
]

DOMAIN_CATEGORIES = [
    "Low",
    "Moderate",
    "High",
    "Very High",
]

LIKERT_LABELS = {
    0: "Never",
    1: "Rarely",
    2: "Occasionally",
    3: "Often",
    4: "Always",
}
