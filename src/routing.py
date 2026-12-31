"""Alternative-route discovery and congestion-aware route scoring."""

from __future__ import annotations

from typing import Any

import networkx as nx

from src.data import ROAD_SEGMENTS, make_prediction_row
from src.models import predict_congestion

NODE_COORDINATES = {
    "Downtown": (47.6062, -122.3321),
    "Midtown": (47.6205, -122.3493),
    "Airport": (47.4502, -122.3088),
    "University": (47.6553, -122.3035),
    "Harbor": (47.5978, -122.3468),
}
LEVEL_SCORE = {"Low": 0, "Medium": 1, "High": 2}


def get_route_options(
    origin: str,
    destination: str,
    departure: Any,
    weather: str,
    model: Any,
    *,
    temperature: float = 18.0,
    humidity: float = 60.0,
    visibility: float = 10.0,
    live_speeds: dict[str, float] | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Find up to three distinct paths and order by expected congestion, then duration."""
    graph = nx.Graph()
    for segment in ROAD_SEGMENTS:
        graph.add_edge(segment["origin"], segment["destination"], segment=segment)
    if origin == destination:
        raise ValueError("Origin and destination must be different.")
    if origin not in graph or destination not in graph:
        raise ValueError("Choose locations from the demo road network.")

    scored: list[dict[str, Any]] = []
    for path in nx.shortest_simple_paths(graph, origin, destination, weight=None):
        if len(scored) >= limit:
            break
        path_segments = []
        total_distance = 0.0
        predicted_minutes = 0.0
        level_scores = []
        confidence_values = []
        for start, end in zip(path[:-1], path[1:]):
            segment = graph[start][end]["segment"]
            speed = (live_speeds or {}).get(segment["route_id"])
            row = make_prediction_row(segment, departure, weather, temperature, humidity, visibility, speed)
            level, confidence, _ = predict_congestion(model, row)
            estimate_speed = speed if speed is not None else row["average_speed"]
            distance = float(segment["distance_km"])
            minutes = distance / max(estimate_speed, 5) * 60
            total_distance += distance
            predicted_minutes += minutes
            level_scores.append(LEVEL_SCORE[level])
            confidence_values.append(confidence)
            path_segments.append({
                "Segment": segment["road_segment"],
                "From": start,
                "To": end,
                "Distance (km)": distance,
                "Predicted congestion": level,
                "Confidence": confidence,
                "Estimated minutes": minutes,
                "Live speed (km/h)": speed,
            })
        expected_level_score = sum(level_scores) / len(level_scores)
        scored.append({
            "path": path,
            "segments": path_segments,
            "distance_km": total_distance,
            "travel_minutes": predicted_minutes,
            "congestion_score": expected_level_score,
            "congestion": ("Low", "Medium", "High")[round(expected_level_score)],
            "confidence": sum(confidence_values) / len(confidence_values),
        })
    return sorted(scored, key=lambda route: (route["congestion_score"], route["travel_minutes"]))
