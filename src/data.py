"""Synthetic traffic data generation, cleaning, and feature engineering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

WEATHER_CONDITIONS = ["Clear", "Cloudy", "Rain", "Fog", "Snow"]
CONGESTION_LEVELS = ["Low", "Medium", "High"]
ROAD_SEGMENTS = [
    {"route_id": "S01", "road_segment": "Pine St", "origin": "Downtown", "destination": "Midtown", "distance_km": 3.2, "speed_limit": 50},
    {"route_id": "S02", "road_segment": "Airport Way", "origin": "Downtown", "destination": "Airport", "distance_km": 12.5, "speed_limit": 60},
    {"route_id": "S03", "road_segment": "Lake City Blvd", "origin": "Midtown", "destination": "Airport", "distance_km": 15.0, "speed_limit": 55},
    {"route_id": "S04", "road_segment": "University Ave", "origin": "Midtown", "destination": "University", "distance_km": 5.4, "speed_limit": 40},
    {"route_id": "S05", "road_segment": "East Connector", "origin": "Airport", "destination": "University", "distance_km": 18.0, "speed_limit": 65},
    {"route_id": "S06", "road_segment": "Broadway", "origin": "Downtown", "destination": "University", "distance_km": 8.5, "speed_limit": 45},
    {"route_id": "S07", "road_segment": "Harbor Road", "origin": "University", "destination": "Harbor", "distance_km": 7.0, "speed_limit": 45},
    {"route_id": "S08", "road_segment": "Waterfront Dr", "origin": "Midtown", "destination": "Harbor", "distance_km": 6.1, "speed_limit": 40},
    {"route_id": "S09", "road_segment": "Terminal Link", "origin": "Airport", "destination": "Harbor", "distance_km": 14.2, "speed_limit": 55},
    {"route_id": "S10", "road_segment": "Market St", "origin": "Harbor", "destination": "Downtown", "distance_km": 4.1, "speed_limit": 35},
]

REQUIRED_COLUMNS = {
    "timestamp", "route_id", "road_segment", "origin", "destination",
    "traffic_volume", "average_speed", "weather_condition", "temperature",
    "humidity", "visibility", "congestion_level",
}


def generate_sample_data(rows: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Create reproducible synthetic observations for the demo road network."""
    rng = np.random.default_rng(seed)
    segments = pd.DataFrame(ROAD_SEGMENTS)
    segment_idx = rng.integers(0, len(segments), size=rows)
    selected = segments.iloc[segment_idx].reset_index(drop=True)
    timestamps = pd.to_datetime("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 366 * 24, size=rows), unit="h"
    )
    hour = timestamps.hour.to_numpy()
    peak = ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19))
    weather = rng.choice(WEATHER_CONDITIONS, size=rows, p=[0.48, 0.22, 0.18, 0.08, 0.04])
    weather_penalty = pd.Series(weather).map(
        {"Clear": 0.0, "Cloudy": 0.08, "Rain": 0.2, "Fog": 0.24, "Snow": 0.3}
    ).to_numpy()
    base_volume = rng.normal(1000, 260, size=rows)
    volume = np.clip(base_volume + peak * 620 + (selected["origin"].eq("Downtown").to_numpy() * 180), 100, 3200)
    speed = np.clip(
        selected["speed_limit"].to_numpy() * (0.97 - peak * 0.33 - weather_penalty)
        + rng.normal(0, 5, size=rows),
        5,
        None,
    )
    congestion_score = (
        (volume / 3200) * 0.50
        + (1 - speed / selected["speed_limit"].to_numpy()) * 0.33
        + weather_penalty * 0.35
        + peak * 0.11
        + rng.normal(0, 0.045, size=rows)
    )
    levels = np.select(
        [congestion_score < 0.39, congestion_score < 0.63],
        ["Low", "Medium"],
        default="High",
    )
    return pd.DataFrame({
        "timestamp": timestamps,
        "route_id": selected["route_id"].to_numpy(),
        "road_segment": selected["road_segment"].to_numpy(),
        "origin": selected["origin"].to_numpy(),
        "destination": selected["destination"].to_numpy(),
        "traffic_volume": np.round(volume).astype(int),
        "average_speed": np.round(speed, 1),
        "weather_condition": weather,
        "temperature": np.round(rng.normal(17, 10, size=rows), 1),
        "humidity": np.round(rng.uniform(25, 100, size=rows), 1),
        "visibility": np.round(np.clip(rng.normal(10, 3, size=rows) - weather_penalty * 14, 0.2, 20), 1),
        "congestion_level": levels,
    })


def clean_and_engineer_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate, clean, and add time-derived features to uploaded or sample data."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])
    if data.empty:
        raise ValueError("No rows have a valid timestamp.")

    numeric_columns = ["traffic_volume", "average_speed", "temperature", "humidity", "visibility"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        median = data[column].median()
        data[column] = data[column].fillna(0 if pd.isna(median) else median)
    for column in ["route_id", "road_segment", "origin", "destination", "weather_condition"]:
        data[column] = data[column].fillna("Unknown").astype(str).str.strip()
    data["congestion_level"] = data["congestion_level"].astype(str).str.title().str.strip()
    data = data[data["congestion_level"].isin(CONGESTION_LEVELS)].copy()
    data = data.drop_duplicates().reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid rows remain; congestion_level must be Low, Medium, or High.")

    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["month"] = data["timestamp"].dt.month
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["is_peak_hour"] = data["hour"].between(7, 9) | data["hour"].between(16, 19)
    data["is_peak_hour"] = data["is_peak_hour"].astype(int)
    return data


def make_prediction_row(
    segment: dict[str, Any],
    departure: pd.Timestamp,
    weather: str,
    temperature: float = 18.0,
    humidity: float = 60.0,
    visibility: float = 10.0,
    live_speed: float | None = None,
) -> dict[str, Any]:
    """Create the feature row expected by the trained classifier."""
    hour = departure.hour
    peak = int(7 <= hour <= 9 or 16 <= hour <= 19)
    volume = int(850 + peak * 900 + (segment["origin"] == "Downtown") * 180)
    speed = live_speed if live_speed is not None else segment["speed_limit"] * (0.88 - peak * 0.24)
    return {
        "road_segment": segment["road_segment"],
        "origin": segment["origin"],
        "destination": segment["destination"],
        "traffic_volume": volume,
        "average_speed": max(5.0, float(speed)),
        "weather_condition": weather,
        "temperature": float(temperature),
        "humidity": float(humidity),
        "visibility": float(visibility),
        "hour": hour,
        "day_of_week": departure.dayofweek,
        "month": departure.month,
        "is_weekend": int(departure.dayofweek >= 5),
        "is_peak_hour": peak,
    }
