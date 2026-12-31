import pandas as pd
import pytest

from src.data import clean_and_engineer_data, generate_sample_data
from src.models import export_model_bundle, predict_congestion, predict_labels, train_models
from src.routing import get_route_options


def test_synthetic_data_is_clean_and_has_time_features():
    data = clean_and_engineer_data(generate_sample_data(rows=240))
    assert {"hour", "day_of_week", "month", "is_weekend", "is_peak_hour"} <= set(data.columns)
    assert set(data["congestion_level"]) <= {"Low", "Medium", "High"}
    assert data["timestamp"].notna().all()


def test_cleaning_fills_numeric_values_and_drops_invalid_rows():
    frame = generate_sample_data(rows=20)
    frame.loc[0, "traffic_volume"] = None
    frame["timestamp"] = frame["timestamp"].astype(object)
    frame.loc[1, "timestamp"] = "not-a-date"
    cleaned = clean_and_engineer_data(frame)
    assert len(cleaned) == 19
    assert cleaned["traffic_volume"].notna().all()


def test_model_training_and_prediction():
    data = clean_and_engineer_data(generate_sample_data(rows=600))
    trained, metrics = train_models(data)
    assert set(trained["classifiers"]) == {"Linear Regression", "Random Forest", "Gradient Boosting"}
    assert metrics[["Accuracy", "Precision", "Recall", "F1-score", "RMSE"]].notna().all().all()
    row = data.iloc[0].to_dict()
    level, confidence, probabilities = predict_congestion(trained["classifiers"]["Random Forest"], row)
    assert level in {"Low", "Medium", "High"}
    assert 0 <= confidence <= 1
    assert set(probabilities) <= {"Low", "Medium", "High"}
    linear_level, _, _ = predict_congestion(trained["classifiers"]["Linear Regression"], row)
    assert linear_level in {"Low", "Medium", "High"}
    assert set(predict_labels(trained["classifiers"]["Linear Regression"], data.head(10))) <= {"Low", "Medium", "High"}
    assert export_model_bundle(trained, "Random Forest")


def test_model_training_rejects_unstratifiable_data():
    data = clean_and_engineer_data(generate_sample_data(rows=6))
    data["congestion_level"] = ["Low", "Low", "Medium", "Medium", "High", "High"]
    with pytest.raises(ValueError, match="enough rows"):
        train_models(data)


def test_route_finder_returns_different_routes_and_rejects_same_location():
    data = clean_and_engineer_data(generate_sample_data(rows=600))
    trained, _ = train_models(data)
    routes = get_route_options("Downtown", "University", pd.Timestamp("2026-12-31 08:00"), "Rain", trained["classifiers"]["Random Forest"])
    assert len(routes) >= 2
    assert routes[0]["congestion_score"] <= routes[1]["congestion_score"]
    with pytest.raises(ValueError, match="different"):
        get_route_options("Downtown", "Downtown", pd.Timestamp.now(), "Clear", trained["classifiers"]["Random Forest"])
