"""Training, evaluation, and inference for congestion models."""

from __future__ import annotations

from io import BytesIO
from math import ceil
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ["road_segment", "origin", "destination", "weather_condition"]
NUMERIC_FEATURES = [
    "traffic_volume", "average_speed", "temperature", "humidity", "visibility",
    "hour", "day_of_week", "month", "is_weekend", "is_peak_hour",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
    ])


def train_models(data: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit three classification and three regression models and return held-out metrics."""
    from sklearn.model_selection import train_test_split

    x = data[FEATURES]
    y = data["congestion_level"]
    y_score = y.map({"Low": 0, "Medium": 1, "High": 2})
    class_counts = y.value_counts()
    test_rows = ceil(len(y) * 0.25)
    if (
        len(class_counts) < 2
        or class_counts.min() < 2
        or test_rows < len(class_counts)
        or len(y) - test_rows < len(class_counts)
    ):
        raise ValueError(
            "The dataset needs at least two examples per congestion class and enough rows "
            "to split every class across training and evaluation."
        )
    x_train, x_test, y_train, y_test, score_train, score_test = train_test_split(
        x, y, y_score, test_size=0.25, random_state=42, stratify=y
    )
    classifier_templates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestClassifier(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42),
    }
    regressor_templates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=42),
    }
    classifiers: dict[str, Any] = {}
    regressors: dict[str, Any] = {}
    metrics: list[dict[str, float | str]] = []
    for name, estimator in classifier_templates.items():
        pipeline = Pipeline([("preprocessor", _preprocessor()), ("model", estimator)])
        if name == "Linear Regression":
            pipeline.fit(x_train, score_train)
            predicted_scores = np.clip(pipeline.predict(x_test), 0, 2)
            predicted = np.asarray(["Low", "Medium", "High"])[np.rint(predicted_scores).astype(int)]
        else:
            pipeline.fit(x_train, y_train)
            predicted = pipeline.predict(x_test)
        classifiers[name] = pipeline
        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predicted),
            "Precision": precision_score(y_test, predicted, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, predicted, average="weighted", zero_division=0),
            "F1-score": f1_score(y_test, predicted, average="weighted", zero_division=0),
        })

    for name, estimator in regressor_templates.items():
        pipeline = Pipeline([("preprocessor", _preprocessor()), ("model", estimator)])
        pipeline.fit(x_train, score_train)
        predicted_score = np.clip(pipeline.predict(x_test), 0, 2)
        regressors[name] = pipeline
        rmse = float(np.sqrt(mean_squared_error(score_test, predicted_score)))
        for row in metrics:
            if row["Model"] == name:
                row["RMSE"] = rmse
                break

    return {"classifiers": classifiers, "regressors": regressors}, pd.DataFrame(metrics)


def feature_importance(model: Any) -> pd.DataFrame:
    """Return model-native importance, or absolute standardized coefficients."""
    estimator = model.named_steps["model"]
    preprocessor = model.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_)).mean(axis=0)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])
    labels = []
    for name in names:
        feature = str(name).split("__", 1)[-1]
        if str(name).startswith("categorical__"):
            feature = next(category for category in CATEGORICAL_FEATURES if feature.startswith(f"{category}_"))
        labels.append(feature)
    result = pd.DataFrame({"Feature": labels, "Importance": values})
    return result.groupby("Feature", as_index=False)["Importance"].mean().sort_values("Importance", ascending=False)


def predict_labels(model: Any, rows: pd.DataFrame) -> np.ndarray:
    """Return class labels from either a classifier or the ordinal linear model."""
    predictions = model.predict(rows[FEATURES])
    if not hasattr(model, "predict_proba"):
        predictions = np.asarray(["Low", "Medium", "High"])[
            np.rint(np.clip(predictions, 0, 2)).astype(int)
        ]
    return np.asarray(predictions, dtype=str)


def predict_congestion(model: Any, row: dict[str, Any]) -> tuple[str, float, dict[str, float]]:
    """Return predicted class, its probability, and probabilities for every class."""
    x = pd.DataFrame([row], columns=FEATURES)
    prediction = predict_labels(model, x)[0]
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)[0]
        classes = model.named_steps["model"].classes_
        distribution = {str(label): float(probability) for label, probability in zip(classes, probabilities)}
        confidence = distribution[prediction]
    else:
        score = float(np.clip(model.predict(x)[0], 0, 2))
        confidence = max(0.34, 1 - abs(score - round(score)) / 1.5)
        distribution = {"Low": max(0.0, 1 - score), "Medium": 1 - abs(score - 1), "High": max(0.0, score - 1)}
        total = sum(distribution.values()) or 1.0
        distribution = {key: value / total for key, value in distribution.items()}
    return prediction, confidence, distribution


def regression_prediction(model: Any, row: dict[str, Any]) -> float:
    """Return the predicted ordinal congestion score in [0, 2]."""
    return float(np.clip(model.predict(pd.DataFrame([row], columns=FEATURES))[0], 0, 2))


def export_model_bundle(models: dict[str, Any], model_name: str) -> bytes:
    """Serialize a selected classifier and regressor for offline inference."""
    bundle = {
        "model_name": model_name,
        "classifier": models["classifiers"][model_name],
        "regressor": models["regressors"][model_name],
        "features": FEATURES,
        "class_labels": ["Low", "Medium", "High"],
    }
    buffer = BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()
