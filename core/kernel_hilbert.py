"""Layer 3b: Gaussian RBF Kernel, Hilbert Space (RKHS) Distance, and validated ML risk estimation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    DATASET_PATH,
    MODEL_ARTIFACT_PATH,
    MODELS_DIR,
    RISK_TIERS,
    VALIDATION_REPORT_PATH,
)
from core.questionnaire import load_questionnaire
from data.generate_dataset import generate_student_dataset

TIER_WEIGHTS = {
    "Lower Concern": 12.0,
    "Needs Further Assessment": 42.0,
    "High Concern": 74.0,
    "Urgent Safety Concern": 96.0,
}

_CACHED_BUNDLE: dict[str, Any] | None = None


def gaussian_rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Compute Gaussian Radial Basis Function kernel K(x, y) = exp(-gamma * ||x - y||^2)."""
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    sq_norm = float(np.dot(diff, diff))
    return float(np.exp(-gamma * sq_norm))


def hilbert_space_distance(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Compute Reproducing Kernel Hilbert Space (RKHS) distance between two data points.

    Since K(x, x) = K(y, y) = 1 for the Gaussian RBF kernel:
        d_H(x, y) = sqrt(K(x, x) + K(y, y) - 2 * K(x, y)) = sqrt(2 * (1 - K(x, y)))
    """
    k_xy = gaussian_rbf_kernel(x, y, gamma)
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - k_xy))))


def _load_training_data(dataset_path: Path = DATASET_PATH) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not dataset_path.exists():
        generate_student_dataset(output_path=dataset_path)

    schema = load_questionnaire()
    questions = schema["questions"]
    scale_max = int(schema["scale"]["max"])
    feature_ids = [q["id"] for q in questions]
    reverse_flags = [bool(q["reverse"]) for q in questions]

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    tier_to_idx = {tier: idx for idx, tier in enumerate(RISK_TIERS)}

    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            vec: list[float] = []
            for q_id, is_rev in zip(feature_ids, reverse_flags):
                raw_val = float(row[q_id])
                aligned = (scale_max - raw_val) if is_rev else raw_val
                vec.append(aligned)
            X_rows.append(vec)
            y_rows.append(tier_to_idx[row["risk_tier"]])

    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=int), feature_ids


def _compute_median_heuristic_gamma(X_scaled: np.ndarray) -> float:
    """Estimate Gaussian RBF gamma from median pairwise squared distance (stable across dimensions)."""
    n = X_scaled.shape[0]
    rng = np.random.default_rng(42)
    sample_size = min(n, 250)
    idx = rng.choice(n, size=sample_size, replace=False)
    sub = X_scaled[idx]
    sq_dists = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=2)
    tri_vals = sq_dists[np.triu_indices(sample_size, k=1)]
    median_sq = float(np.median(tri_vals))
    if median_sq <= 1e-6:
        return 1.0 / X_scaled.shape[1]
    return float(1.0 / median_sq)


def train_and_validate_models(force: bool = False) -> dict[str, Any]:
    """Train RBF-Kernel SVM (with RKHS centroids), benchmark models, and save validation report."""
    global _CACHED_BUNDLE
    if not force and MODEL_ARTIFACT_PATH.exists() and VALIDATION_REPORT_PATH.exists():
        return load_model_bundle()

    X, y, feature_ids = _load_training_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    gamma_rkhs = _compute_median_heuristic_gamma(X_scaled)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Gaussian RBF-Kernel SVM": SVC(
            kernel="rbf",
            C=2.5,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    }

    benchmarks: list[dict[str, Any]] = []
    primary_cm: list[list[int]] = []

    for name, clf in candidates.items():
        y_pred = cross_val_predict(clf, X_scaled, y, cv=cv)
        y_proba = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")

        acc = float(accuracy_score(y, y_pred))
        macro_f1 = float(f1_score(y, y_pred, average="macro"))
        roc_auc = float(roc_auc_score(y, y_proba, multi_class="ovr", average="macro"))
        cm = confusion_matrix(y, y_pred, labels=list(range(len(RISK_TIERS))))

        benchmarks.append(
            {
                "model": name,
                "accuracy": round(acc * 100.0, 2),
                "macro_f1": round(macro_f1 * 100.0, 2),
                "roc_auc": round(roc_auc, 4),
            }
        )
        if name == "Gaussian RBF-Kernel SVM":
            primary_cm = cm.tolist()

    # Fit primary RBF-Kernel SVM and auxiliary Random Forest (for transparent feature importances)
    rbf_svm = candidates["Gaussian RBF-Kernel SVM"]
    rbf_svm.fit(X_scaled, y)

    rf_model = candidates["Random Forest"]
    rf_model.fit(X_scaled, y)

    # Compute standardized prototype centroids in feature space for RKHS distance evaluation
    prototypes: dict[str, list[float]] = {}
    for idx, tier in enumerate(RISK_TIERS):
        mask = y == idx
        prototypes[tier] = np.mean(X_scaled[mask], axis=0).tolist()

    # Compute pairwise Hilbert Space distances among the 4 risk-tier centroids for governance view
    centroid_distances: dict[str, dict[str, float]] = {}
    for tier_a in RISK_TIERS:
        centroid_distances[tier_a] = {}
        vec_a = np.asarray(prototypes[tier_a], dtype=float)
        for tier_b in RISK_TIERS:
            vec_b = np.asarray(prototypes[tier_b], dtype=float)
            centroid_distances[tier_a][tier_b] = round(
                hilbert_space_distance(vec_a, vec_b, gamma_rkhs), 4
            )

    # Top predictive questions from Random Forest feature importances
    schema = load_questionnaire()
    q_lookup = {q["id"]: q for q in schema["questions"]}
    importances = rf_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    top_features = [
        {
            "id": feature_ids[i],
            "subscale": q_lookup[feature_ids[i]]["subscale"],
            "text": q_lookup[feature_ids[i]]["text"],
            "importance": round(float(importances[i]) * 100.0, 2),
        }
        for i in top_indices
    ]

    validation_report = {
        "dataset_size": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "cv_folds": 5,
        "primary_model": "Gaussian RBF-Kernel SVM",
        "rbf_gamma_rkhs": round(gamma_rkhs, 6),
        "risk_tiers": RISK_TIERS,
        "benchmarks": benchmarks,
        "confusion_matrix": primary_cm,
        "centroid_hilbert_distances": centroid_distances,
        "top_features": top_features,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "scaler": scaler,
        "rbf_svm": rbf_svm,
        "rf_model": rf_model,
        "gamma_rkhs": gamma_rkhs,
        "prototypes": prototypes,
        "feature_ids": feature_ids,
        "feature_importances": importances.tolist(),
        "validation_report": validation_report,
    }
    joblib.dump(bundle, MODEL_ARTIFACT_PATH)

    with VALIDATION_REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(validation_report, handle, indent=2)

    _CACHED_BUNDLE = bundle
    return bundle


def load_model_bundle() -> dict[str, Any]:
    """Load the cached ML & RKHS bundle, training automatically on first run if absent."""
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is not None:
        return _CACHED_BUNDLE
    if not MODEL_ARTIFACT_PATH.exists():
        return train_and_validate_models(force=True)
    _CACHED_BUNDLE = joblib.load(MODEL_ARTIFACT_PATH)
    return _CACHED_BUNDLE


def get_validation_report() -> dict[str, Any]:
    """Return saved model validation metrics and Hilbert-space prototype separation report."""
    if not VALIDATION_REPORT_PATH.exists():
        bundle = train_and_validate_models(force=True)
        return bundle["validation_report"]
    with VALIDATION_REPORT_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def evaluate_kernel_and_ml(scored_vector: list[float]) -> dict[str, Any]:
    """Evaluate Gaussian RBF kernel similarity, Hilbert Space distances, and ML risk probabilities."""
    bundle = load_model_bundle()
    scaler: StandardScaler = bundle["scaler"]
    rbf_svm: SVC = bundle["rbf_svm"]
    gamma: float = float(bundle["gamma_rkhs"])
    prototypes: dict[str, list[float]] = bundle["prototypes"]

    x_raw = np.asarray(scored_vector, dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(x_raw)[0]

    # Gaussian RBF Kernel similarities & RKHS Hilbert Space Distances to each tier centroid
    rbf_similarities: dict[str, float] = {}
    hilbert_distances: dict[str, float] = {}

    for tier in RISK_TIERS:
        centroid = np.asarray(prototypes[tier], dtype=float)
        k_val = gaussian_rbf_kernel(x_scaled, centroid, gamma)
        d_h = hilbert_space_distance(x_scaled, centroid, gamma)
        rbf_similarities[tier] = round(k_val, 4)
        hilbert_distances[tier] = round(d_h, 4)

    nearest_prototype = min(hilbert_distances, key=hilbert_distances.get)  # type: ignore[arg-type]

    # Convert RBF kernel similarities into normalized proximity weights to compute Hilbert Risk Index
    sim_sum = sum(rbf_similarities.values())
    if sim_sum > 1e-9:
        hilbert_risk_score = sum(
            (rbf_similarities[t] / sim_sum) * TIER_WEIGHTS[t] for t in RISK_TIERS
        )
    else:
        hilbert_risk_score = 50.0
    hilbert_risk_score = round(float(np.clip(hilbert_risk_score, 0.0, 100.0)), 2)

    # Calibrated RBF-SVM probabilities
    probs = rbf_svm.predict_proba(x_scaled.reshape(1, -1))[0]
    class_probabilities = {
        RISK_TIERS[i]: round(float(probs[i]) * 100.0, 2) for i in range(len(RISK_TIERS))
    }
    predicted_idx = int(np.argmax(probs))
    ml_predicted_tier = RISK_TIERS[predicted_idx]

    ml_risk_score = sum(float(probs[i]) * TIER_WEIGHTS[RISK_TIERS[i]] for i in range(len(RISK_TIERS)))
    ml_risk_score = round(float(np.clip(ml_risk_score, 0.0, 100.0)), 2)

    # Item-level contribution score: positive standardized elevation * RF feature importance
    importances = np.asarray(bundle["feature_importances"], dtype=float)
    item_contributions = np.maximum(0.0, x_scaled) * importances

    return {
        "ml_predicted_tier": ml_predicted_tier,
        "ml_risk_score": ml_risk_score,
        "class_probabilities": class_probabilities,
        "rbf_gamma": round(gamma, 6),
        "rbf_similarities": rbf_similarities,
        "hilbert_distances": hilbert_distances,
        "nearest_hilbert_prototype": nearest_prototype,
        "hilbert_risk_score": hilbert_risk_score,
        "item_contributions": [round(float(v), 5) for v in item_contributions],
    }
