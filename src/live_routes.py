"""Live geocoding and road-route providers for the map-based route planner."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from datetime import datetime
from typing import Any

import pandas as pd
import requests

from src.live_data import LiveDataError
from src.models import predict_congestion

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving"
TOMTOM_ROUTING_URL = "https://api.tomtom.com/routing/1/calculateRoute"
USER_AGENT = "SmartTrafficCongestionDashboard/1.0 (interactive route search)"
LEVEL_SCORE = {"Low": 0, "Medium": 1, "High": 2}
_nominatim_lock = threading.Lock()
_last_nominatim_request = 0.0


def _validated_location(latitude: float, longitude: float, label: str) -> dict[str, Any]:
    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise LiveDataError(f"{label} must have valid coordinates.")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise LiveDataError(f"{label} coordinates are outside the valid range.")
    return {
        "latitude": latitude,
        "longitude": longitude,
        "display_name": label,
    }


def geocode_location(query: str) -> dict[str, Any]:
    """Resolve one submitted address with Nominatim (not an autocomplete API)."""
    search = query.strip()
    if not search:
        raise LiveDataError("Enter a starting location and destination.")

    coordinates = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", search)
    if coordinates:
        latitude, longitude = map(float, coordinates.groups())
        return _validated_location(latitude, longitude, search)

    try:
        global _last_nominatim_request
        with _nominatim_lock:
            wait_seconds = 1.0 - (time.monotonic() - _last_nominatim_request)
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            try:
                response = requests.get(
                    NOMINATIM_URL,
                    params={"q": search, "format": "jsonv2", "limit": 1},
                    headers={"User-Agent": USER_AGENT},
                    timeout=12,
                )
            finally:
                _last_nominatim_request = time.monotonic()
        response.raise_for_status()
        results = response.json()
    except (requests.RequestException, ValueError) as error:
        raise LiveDataError(f"Location search failed: {error}") from error

    if not isinstance(results, list) or not results:
        raise LiveDataError(f"No matching location found for “{search}”. Try a more specific address.")
    try:
        result = results[0]
        latitude = float(result["lat"])
        longitude = float(result["lon"])
        display_name = str(result["display_name"])
    except (KeyError, TypeError, ValueError) as error:
        raise LiveDataError(f"Location search returned invalid coordinates: {error}") from error
    return _validated_location(latitude, longitude, display_name)


def get_osrm_routes(
    origin: dict[str, Any],
    destination: dict[str, Any],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Get public OpenStreetMap-based driving alternatives (no live traffic)."""
    coordinates = (
        f"{origin['longitude']},{origin['latitude']};"
        f"{destination['longitude']},{destination['latitude']}"
    )
    try:
        response = requests.get(
            f"{OSRM_URL}/{coordinates}",
            params={"alternatives": limit, "overview": "full", "geometries": "geojson", "steps": "false"},
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise LiveDataError(f"OpenStreetMap route lookup failed: {error}") from error

    if not isinstance(payload, dict):
        raise LiveDataError("OpenStreetMap returned an invalid route response.")
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise LiveDataError("No drivable route was found between those locations.")
    routes = []
    try:
        for route in payload["routes"][:limit]:
            summary = {
                "distance_km": float(route["distance"]) / 1000,
                "travel_minutes": float(route["duration"]) / 60,
            }
            points = route["geometry"]["coordinates"]
            if not points:
                continue
            summary.update({
                "coordinates": [(float(latitude), float(longitude)) for longitude, latitude in points],
                "congestion": None,
                "congestion_score": None,
                "traffic_delay_minutes": None,
                "source": "OpenStreetMap / OSRM (no live traffic feed)",
            })
            routes.append(summary)
    except (KeyError, TypeError, ValueError) as error:
        raise LiveDataError(f"OpenStreetMap returned an invalid route: {error}") from error
    if not routes:
        raise LiveDataError("The route service returned no usable route geometry.")
    return routes


def get_tomtom_routes(
    origin: dict[str, Any],
    destination: dict[str, Any],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Get current-traffic-aware route alternatives from TomTom."""
    api_key = os.getenv("TOMTOM_API_KEY", "").strip()
    if not api_key:
        raise LiveDataError("TOMTOM_API_KEY is not configured.")
    route_points = (
        f"{origin['latitude']},{origin['longitude']}:"
        f"{destination['latitude']},{destination['longitude']}"
    )
    try:
        response = requests.get(
            f"{TOMTOM_ROUTING_URL}/{route_points}/json",
            params={
                "key": api_key,
                "traffic": "true",
                "routeType": "fastest",
                "maxAlternatives": max(0, min(limit - 1, 5)),
                "computeTravelTimeFor": "all",
                "sectionType": "traffic",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise LiveDataError(f"TomTom live route lookup failed: {error}") from error

    if not isinstance(payload, dict):
        raise LiveDataError("TomTom returned an invalid route response.")
    if not payload.get("routes"):
        raise LiveDataError("TomTom found no drivable route between those locations.")
    routes = []
    try:
        for route in payload["routes"][:limit]:
            summary = route["summary"]
            travel_seconds = float(summary["travelTimeInSeconds"])
            baseline_seconds = float(summary.get("noTrafficTravelTimeInSeconds", travel_seconds))
            delay_seconds = max(
                0.0,
                float(summary.get("trafficDelayInSeconds", travel_seconds - baseline_seconds)),
            )
            delay_ratio = delay_seconds / max(baseline_seconds, 1.0)
            level = "Low" if delay_ratio < 0.10 else "Medium" if delay_ratio < 0.30 else "High"
            points = [
                (float(point["latitude"]), float(point["longitude"]))
                for leg in route["legs"]
                for point in leg["points"]
            ]
            if not points:
                continue
            routes.append({
                "coordinates": points,
                "distance_km": float(summary["lengthInMeters"]) / 1000,
                "travel_minutes": travel_seconds / 60,
                "traffic_delay_minutes": delay_seconds / 60,
                "congestion": level,
                "congestion_score": LEVEL_SCORE[level],
                "source": "TomTom current-traffic routing",
            })
    except (KeyError, TypeError, ValueError) as error:
        raise LiveDataError(f"TomTom returned an invalid route: {error}") from error
    if not routes:
        raise LiveDataError("TomTom returned no usable route geometry.")
    return sorted(routes, key=lambda route: (route["travel_minutes"], route["congestion_score"]))


def rank_osrm_routes_with_model(
    routes: list[dict[str, Any]],
    model: Any,
    departure: datetime | pd.Timestamp,
    weather: str,
) -> list[dict[str, Any]]:
    """Add clearly labeled ML congestion estimates to non-live OSRM alternatives."""
    hour = departure.hour
    peak_hour = int(7 <= hour <= 9 or 16 <= hour <= 19)
    for route in routes:
        average_speed = route["distance_km"] / max(route["travel_minutes"] / 60, 1 / 60)
        row = {
            "road_segment": "Unmapped route",
            "origin": "Unknown",
            "destination": "Unknown",
            "traffic_volume": 900 + peak_hour * 600,
            "average_speed": average_speed,
            "weather_condition": weather,
            "temperature": 18.0,
            "humidity": 60.0,
            "visibility": 10.0,
            "hour": hour,
            "day_of_week": departure.dayofweek,
            "month": departure.month,
            "is_weekend": int(departure.dayofweek >= 5),
            "is_peak_hour": peak_hour,
        }
        congestion, confidence, _ = predict_congestion(model, row)
        route["congestion"] = congestion
        route["congestion_score"] = LEVEL_SCORE[congestion]
        route["confidence"] = confidence
        route["source"] = "OpenStreetMap directions + historical ML estimate (no live traffic feed)"
    return sorted(routes, key=lambda route: (route["congestion_score"], route["travel_minutes"]))
