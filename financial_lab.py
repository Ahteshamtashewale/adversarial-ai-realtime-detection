"""Educational adversarial-evasion demo for synthetic transaction fraud data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

FEATURES = (
    "amount",
    "merchant_risk_score",
    "transactions_last_hour",
    "distance_from_home_km",
    "account_age_days",
    "failed_attempts",
    "device_risk_score",
    "is_international",
    "is_weekend",
)
TARGET = "is_fraud"
BOUNDS = {
    "amount": (0.0, 5000.0),
    "merchant_risk_score": (0.0, 1.0),
    "transactions_last_hour": (0.0, 50.0),
    "distance_from_home_km": (0.0, 5000.0),
    "account_age_days": (0.0, 3650.0),
    "failed_attempts": (0.0, 20.0),
    "device_risk_score": (0.0, 1.0),
    "is_international": (0.0, 1.0),
    "is_weekend": (0.0, 1.0),
}
# Features changed in this toy threat model; account age and merchant metadata are fixed.
ATTACKABLE_FEATURES = (
    "amount",
    "transactions_last_hour",
    "distance_from_home_km",
    "failed_attempts",
    "device_risk_score",
)


def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the expected, labeled CSV schema."""
    data = frame.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    missing = [name for name in (*FEATURES, TARGET) if name not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if len(data) < 20:
        raise ValueError("Provide at least 20 labeled transactions.")

    for name in (*FEATURES, TARGET):
        data[name] = pd.to_numeric(data[name], errors="coerce")
    if data[[*FEATURES, TARGET]].isna().any().any():
        raise ValueError("Required feature and label columns must contain numeric values without blanks.")
    if not np.isfinite(data[[*FEATURES, TARGET]].to_numpy(dtype=float)).all():
        raise ValueError("Features and labels must contain finite numeric values.")
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("The is_fraud label must contain only 0 (legitimate) or 1 (fraud).")
    if data[TARGET].nunique() != 2 or data[TARGET].value_counts().min() < 5:
        raise ValueError("Include at least 5 legitimate and 5 fraud-labeled transactions.")

    for name, (lower, upper) in BOUNDS.items():
        if not data[name].between(lower, upper).all():
            raise ValueError(f"{name} values must be between {lower:g} and {upper:g}.")
    for name in ("transactions_last_hour", "account_age_days", "failed_attempts", "is_international", "is_weekend"):
        if not np.equal(data[name], np.floor(data[name])).all():
            raise ValueError(f"{name} must contain whole-number values.")
    for name in ("is_international", "is_weekend"):
        if not data[name].isin([0, 1]).all():
            raise ValueError(f"{name} must contain only 0 or 1.")
    return data.reset_index(drop=True)


def _normalize(frame: pd.DataFrame) -> np.ndarray:
    values = frame.loc[:, FEATURES].to_numpy(dtype=np.float64)
    minima = np.array([BOUNDS[name][0] for name in FEATURES])
    spans = np.array([BOUNDS[name][1] - BOUNDS[name][0] for name in FEATURES])
    return (values - minima) / spans


def _to_raw(values: np.ndarray) -> pd.DataFrame:
    minima = np.array([BOUNDS[name][0] for name in FEATURES])
    spans = np.array([BOUNDS[name][1] - BOUNDS[name][0] for name in FEATURES])
    raw = values * spans + minima
    output = pd.DataFrame(raw, columns=FEATURES)
    for name in ("transactions_last_hour", "account_age_days", "failed_attempts", "is_international", "is_weekend"):
        output[name] = output[name].round().astype(int)
    return output


def _new_model() -> LogisticRegression:
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)


def _evasion_examples(
    model: LogisticRegression,
    values: np.ndarray,
    fraud_mask: np.ndarray,
    epsilon: float,
    attack_type: str = "PGD",
    steps: int = 10,
) -> np.ndarray:
    """Generate a bounded evasion example using a selected white/black-box attack."""
    adversarial = values.copy()
    selected = np.flatnonzero(fraud_mask)
    if not len(selected) or epsilon <= 0:
        return adversarial

    if attack_type not in {"FGSM", "PGD", "Random Search"}:
        raise ValueError("Choose FGSM, PGD, or Random Search for the attack.")

    feature_indices = np.array([FEATURES.index(name) for name in ATTACKABLE_FEATURES])
    original = values[np.ix_(selected, feature_indices)].copy()
    if attack_type == "Random Search":
        rng = np.random.default_rng(42)
        baseline_rows = values[selected].copy()
        best = original.copy()
        best_scores = model.decision_function(baseline_rows)
        for _ in range(64):
            proposal = np.clip(
                original + rng.uniform(-epsilon, epsilon, size=original.shape),
                0.0,
                1.0,
            )
            candidate_rows = baseline_rows.copy()
            candidate_rows[:, feature_indices] = proposal
            candidate_scores = model.decision_function(candidate_rows)
            improved = candidate_scores < best_scores
            best[improved] = proposal[improved]
            best_scores[improved] = candidate_scores[improved]
        working = best
    else:
        working = original.copy()
        coefficient_sign = np.sign(model.coef_[0, feature_indices])
        attack_steps = 1 if attack_type == "FGSM" else steps
        step_size = epsilon if attack_type == "FGSM" else epsilon / attack_steps
        for _ in range(attack_steps):
            working -= step_size * coefficient_sign
            working = np.clip(working, original - epsilon, original + epsilon)
            working = np.clip(working, 0.0, 1.0)

    for name in ("transactions_last_hour", "failed_attempts"):
        column = ATTACKABLE_FEATURES.index(name)
        lower, upper = BOUNDS[name]
        span = upper - lower
        original_raw = original[:, column] * span + lower
        budget = epsilon * span
        minimum = np.ceil(np.maximum(lower, original_raw - budget))
        maximum = np.floor(np.minimum(upper, original_raw + budget))
        proposed = np.rint(working[:, column] * span + lower)
        working[:, column] = (np.clip(proposed, minimum, maximum) - lower) / span
    adversarial[np.ix_(selected, feature_indices)] = working
    return adversarial


def _predict_with_defense(
    model: LogisticRegression,
    values: np.ndarray,
    raw_rows: pd.DataFrame,
    defense_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a model and optional deterministic transaction-risk guardrails."""
    predictions = model.predict(values)
    guardrail_alert = np.zeros(len(raw_rows), dtype=bool)
    if defense_type == "Risk Guardrails":
        guardrail_alert = (
            ((raw_rows["merchant_risk_score"] >= 0.65) & (raw_rows["account_age_days"] <= 365))
            | ((raw_rows["merchant_risk_score"] >= 0.85) & (raw_rows["is_international"] == 1))
            | ((raw_rows["failed_attempts"] >= 2) & (raw_rows["transactions_last_hour"] >= 8))
            | ((raw_rows["device_risk_score"] >= 0.85) & (raw_rows["distance_from_home_km"] >= 250))
        ).to_numpy()
        predictions = np.maximum(predictions, guardrail_alert.astype(np.int64))
    return predictions, guardrail_alert


def run_transaction_experiment(
    frame: pd.DataFrame,
    epsilon: float = 0.08,
    test_size: float = 0.30,
    random_state: int = 42,
    attack_type: str = "PGD",
    defense_type: str = "Adversarial Training",
) -> dict:
    """Train/evaluate the selected transaction attack and defense combination."""
    data = validate_transactions(frame)
    if not 0.0 <= epsilon <= 0.30:
        raise ValueError("The attack budget must be between 0 and 0.30 of each feature's allowed range.")
    if attack_type not in {"FGSM", "PGD", "Random Search"}:
        raise ValueError("Choose FGSM, PGD, or Random Search for the attack.")
    if defense_type not in {"None", "Adversarial Training", "Risk Guardrails"}:
        raise ValueError("Choose None, Adversarial Training, or Risk Guardrails for the defense.")

    features = _normalize(data)
    labels = data[TARGET].to_numpy(dtype=np.int64)
    indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    train_x, test_x = features[train_indices], features[test_indices]
    train_y, test_y = labels[train_indices], labels[test_indices]

    baseline = _new_model().fit(train_x, train_y)
    defended = baseline
    if defense_type == "Adversarial Training":
        train_adv = _evasion_examples(baseline, train_x, train_y == 1, epsilon, attack_type)
        fraud_train = train_y == 1
        defended_x = np.concatenate([train_x, train_adv[fraud_train]], axis=0)
        defended_y = np.concatenate([train_y, np.ones(fraud_train.sum(), dtype=np.int64)])
        defended = _new_model().fit(defended_x, defended_y)

    fraud_test = test_y == 1
    baseline_adv_x = _evasion_examples(baseline, test_x, fraud_test, epsilon, attack_type)
    defended_adv_x = _evasion_examples(defended, test_x, fraud_test, epsilon, attack_type)
    baseline_adv_x = _normalize(_to_raw(baseline_adv_x))
    defended_adv_x = _normalize(_to_raw(defended_adv_x))

    baseline_clean_pred = baseline.predict(test_x)
    baseline_adv_pred = baseline.predict(baseline_adv_x)
    raw_test_rows = data.iloc[test_indices].reset_index(drop=True)
    defended_clean_pred, clean_guardrail_alert = _predict_with_defense(
        defended, test_x, raw_test_rows, defense_type
    )
    defended_adv_pred, attacked_guardrail_alert = _predict_with_defense(
        defended, defended_adv_x, _to_raw(defended_adv_x), defense_type
    )
    fraud_count = max(int(fraud_test.sum()), 1)

    def recall_for_fraud(prediction: np.ndarray) -> float:
        return float(np.sum((test_y == 1) & (prediction == 1)) / fraud_count)

    rows = data.iloc[test_indices].copy().reset_index(drop=True)
    rows["baseline_clean_prediction"] = baseline_clean_pred
    rows["baseline_clean_fraud_probability"] = baseline.predict_proba(test_x)[:, 1].round(5)
    rows["baseline_attacked_prediction"] = baseline_adv_pred
    rows["baseline_attacked_fraud_probability"] = baseline.predict_proba(baseline_adv_x)[:, 1].round(5)
    rows["defended_clean_prediction"] = defended_clean_pred
    rows["defended_clean_fraud_probability"] = defended.predict_proba(test_x)[:, 1].round(5)
    rows["defended_clean_guardrail_alert"] = clean_guardrail_alert
    rows["defended_attacked_prediction"] = defended_adv_pred
    rows["defended_attacked_fraud_probability"] = defended.predict_proba(defended_adv_x)[:, 1].round(5)
    rows["defended_attacked_guardrail_alert"] = attacked_guardrail_alert

    attacked_raw = _to_raw(baseline_adv_x)
    defended_attacked_raw = _to_raw(defended_adv_x)
    for name in FEATURES:
        rows[f"attacked_{name}"] = attacked_raw[name].to_numpy()
        rows[f"defended_attack_{name}"] = defended_attacked_raw[name].to_numpy()

    metrics = {
        "rows": int(len(data)),
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "fraud_test_rows": int(fraud_test.sum()),
        "baseline_clean_fraud_recall": recall_for_fraud(baseline_clean_pred),
        "baseline_attacked_fraud_recall": recall_for_fraud(baseline_adv_pred),
        "baseline_evasion_success_rate": float(np.sum(fraud_test & (baseline_adv_pred == 0)) / fraud_count),
        "defended_clean_fraud_recall": recall_for_fraud(defended_clean_pred),
        "defended_attacked_fraud_recall": recall_for_fraud(defended_adv_pred),
        "defended_evasion_success_rate": float(np.sum(fraud_test & (defended_adv_pred == 0)) / fraud_count),
        "epsilon": float(epsilon),
        "attack_type": attack_type,
        "defense_type": defense_type,
    }
    return {"metrics": metrics, "results": rows, "baseline_model": baseline, "defended_model": defended}
