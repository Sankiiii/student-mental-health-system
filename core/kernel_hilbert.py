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


def _build_combined_feature_vector(
    scored_items: list[float],
    subscale_scores: dict[str, float],
    domain_order: list[str],
) -> list[float]:
    """Combine reverse-scored 48 item scores (0..4) with 6 final domain scores (scaled 0..4)."""
    domain_feats = [round(float(subscale_scores.get(d, 0.0)) / 25.0, 4) for d in domain_order]
    return list(scored_items) + domain_feats


def _load_training_data(
    dataset_path: Path = DATASET_PATH,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    if not dataset_path.exists():
        generate_student_dataset(output_path=dataset_path)

    schema = load_questionnaire()
    questions = schema["questions"]
    domain_order = [s["id"] for s in schema["subscales"]]
    scale_max = int(schema["scale"]["max"])
    item_ids = [q["id"] for q in questions]
    feature_ids = item_ids + [f"DOM_{s['code']}" for s in schema["subscales"]]

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    tier_to_idx = {tier: idx for idx, tier in enumerate(RISK_TIERS)}

    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scored_items: list[float] = []
            buckets: dict[str, list[float]] = {d: [] for d in domain_order}
            for q in questions:
                raw_val = float(row[q["id"]])
                adjusted = (scale_max - raw_val) if q["reverse"] else raw_val
                scored_items.append(adjusted)
                buckets[q["subscale"]].append(adjusted)

            sub_pcts = {
                d: (sum(vals) / (len(vals) * scale_max)) * 100.0
                for d, vals in buckets.items()
            }
            X_rows.append(_build_combined_feature_vector(scored_items, sub_pcts, domain_order))
            y_rows.append(tier_to_idx[row["risk_tier"]])

    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=int), feature_ids, domain_order


def _compute_median_heuristic_gamma(X_scaled: np.ndarray) -> float:
    """Estimate Gaussian RBF gamma from median pairwise squared distance."""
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

    X, y, feature_ids, domain_order = _load_training_data()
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

    rbf_svm = candidates["Gaussian RBF-Kernel SVM"]
    rbf_svm.fit(X_scaled, y)

    rf_model = candidates["Random Forest"]
    rf_model.fit(X_scaled, y)

    prototypes: dict[str, list[float]] = {}
    for idx, tier in enumerate(RISK_TIERS):
        mask = y == idx
        prototypes[tier] = np.mean(X_scaled[mask], axis=0).tolist()

    centroid_distances: dict[str, dict[str, float]] = {}
    for tier_a in RISK_TIERS:
        centroid_distances[tier_a] = {}
        vec_a = np.asarray(prototypes[tier_a], dtype=float)
        for tier_b in RISK_TIERS:
            vec_b = np.asarray(prototypes[tier_b], dtype=float)
            centroid_distances[tier_a][tier_b] = round(
                hilbert_space_distance(vec_a, vec_b, gamma_rkhs), 4
            )

    schema = load_questionnaire()
    q_lookup = {q["id"]: q for q in schema["questions"]}
    dom_lookup = {f"DOM_{s['code']}": s for s in schema["subscales"]}
    importances = rf_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    top_features = []
    for i in top_indices:
        fid = feature_ids[i]
        if fid in q_lookup:
            sub_id = q_lookup[fid]["subscale"]
            text = q_lookup[fid]["text"]
        else:
            dom = dom_lookup[fid]
            sub_id = dom["short_name"]
            text = f"Aggregate Domain {dom['code']} Score — {dom['name']}"
        top_features.append(
            {
                "id": fid,
                "subscale": sub_id,
                "text": text,
                "importance": round(float(importances[i]) * 100.0, 2),
            }
        )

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
        "schema_version": schema.get("version", "2.0"),
        "scaler": scaler,
        "rbf_svm": rbf_svm,
        "rf_model": rf_model,
        "gamma_rkhs": gamma_rkhs,
        "prototypes": prototypes,
        "feature_ids": feature_ids,
        "domain_order": domain_order,
        "feature_importances": importances.tolist(),
        "validation_report": validation_report,
    }
    joblib.dump(bundle, MODEL_ARTIFACT_PATH)

    with VALIDATION_REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(validation_report, handle, indent=2)

    _CACHED_BUNDLE = bundle
    return bundle


def load_model_bundle() -> dict[str, Any]:
    """Load the cached ML & RKHS bundle, retraining automatically if schema version changed."""
    global _CACHED_BUNDLE
    schema_version = load_questionnaire().get("version", "2.0")
    if _CACHED_BUNDLE is not None and _CACHED_BUNDLE.get("schema_version") == schema_version:
        return _CACHED_BUNDLE
    if not MODEL_ARTIFACT_PATH.exists():
        return train_and_validate_models(force=True)
    loaded = joblib.load(MODEL_ARTIFACT_PATH)
    if loaded.get("schema_version") != schema_version:
        return train_and_validate_models(force=True)
    _CACHED_BUNDLE = loaded
    return _CACHED_BUNDLE


def get_validation_report() -> dict[str, Any]:
    """Return saved model validation metrics and Hilbert-space prototype separation report."""
    load_model_bundle()
    with VALIDATION_REPORT_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def evaluate_kernel_and_ml(
    scored_vector: list[float],
    subscale_scores: dict[str, float],
) -> dict[str, Any]:
    """Evaluate Gaussian RBF similarity, Hilbert Space distances, and ML prediction using final scores."""
    bundle = load_model_bundle()
    scaler: StandardScaler = bundle["scaler"]
    rbf_svm: SVC = bundle["rbf_svm"]
    gamma: float = float(bundle["gamma_rkhs"])
    prototypes: dict[str, list[float]] = bundle["prototypes"]
    domain_order: list[str] = bundle["domain_order"]

    combined = _build_combined_feature_vector(scored_vector, subscale_scores, domain_order)
    x_raw = np.asarray(combined, dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(x_raw)[0]

    rbf_similarities: dict[str, float] = {}
    hilbert_distances: dict[str, float] = {}

    for tier in RISK_TIERS:
        centroid = np.asarray(prototypes[tier], dtype=float)
        k_val = gaussian_rbf_kernel(x_scaled, centroid, gamma)
        d_h = hilbert_space_distance(x_scaled, centroid, gamma)
        rbf_similarities[tier] = round(k_val, 4)
        hilbert_distances[tier] = round(d_h, 4)

    nearest_prototype = min(hilbert_distances, key=hilbert_distances.get)  # type: ignore[arg-type]

    sim_sum = sum(rbf_similarities.values())
    if sim_sum > 1e-9:
        hilbert_risk_score = sum(
            (rbf_similarities[t] / sim_sum) * TIER_WEIGHTS[t] for t in RISK_TIERS
        )
    else:
        hilbert_risk_score = 50.0
    hilbert_risk_score = round(float(np.clip(hilbert_risk_score, 0.0, 100.0)), 2)

    probs = rbf_svm.predict_proba(x_scaled.reshape(1, -1))[0]
    class_probabilities = {
        RISK_TIERS[i]: round(float(probs[i]) * 100.0, 2) for i in range(len(RISK_TIERS))
    }
    predicted_idx = int(np.argmax(probs))
    ml_predicted_tier = RISK_TIERS[predicted_idx]

    ml_risk_score = sum(float(probs[i]) * TIER_WEIGHTS[RISK_TIERS[i]] for i in range(len(RISK_TIERS)))
    ml_risk_score = round(float(np.clip(ml_risk_score, 0.0, 100.0)), 2)

    # Item-level contribution scores (first 48 features correspond to Q01..Q48)
    importances = np.asarray(bundle["feature_importances"][: len(scored_vector)], dtype=float)
    item_contributions = np.maximum(0.0, x_scaled[: len(scored_vector)]) * importances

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
