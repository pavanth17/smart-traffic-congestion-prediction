"""Small clients for public live weather and optional TomTom traffic data."""

from __future__ import annotations

import os
from typing import Any

import requests

from src.routing import NODE_COORDINATES

WEATHER_CODES = {
    0: ("Clear", "Clear sky"), 1: ("Clear", "Mainly clear"), 2: ("Cloudy", "Partly cloudy"),
    3: ("Cloudy", "Overcast"), 45: ("Fog", "Fog"), 48: ("Fog", "Depositing rime fog"),
    51: ("Rain", "Light drizzle"), 53: ("Rain", "Drizzle"), 55: ("Rain", "Heavy drizzle"),
    61: ("Rain", "Light rain"), 63: ("Rain", "Rain"), 65: ("Rain", "Heavy rain"),
    71: ("Snow", "Light snow"), 73: ("Snow", "Snow"), 75: ("Snow", "Heavy snow"),
    80: ("Rain", "Rain showers"), 81: ("Rain", "Rain showers"), 82: ("Rain", "Heavy rain showers"),
    95: ("Rain", "Thunderstorm"), 96: ("Rain", "Thunderstorm with hail"), 99: ("Rain", "Thunderstorm with hail"),
}


class LiveDataError(RuntimeError):
    """A live API request failed or returned an unusable response."""


def get_live_weather(location: str) -> dict[str, Any]:
    """Fetch current weather from the keyless Open-Meteo API."""
    if location not in NODE_COORDINATES:
        raise ValueError(f"Unknown demo location: {location}")
    latitude, longitude = NODE_COORDINATES[location]
    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude, "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,visibility,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=10,
        )
        response.raise_for_status()
        current = response.json()["current"]
    except (requests.RequestException, ValueError, KeyError) as error:
        raise LiveDataError(f"Open-Meteo weather request failed: {error}") from error
    code = int(current.get("weather_code", -1))
    category, description = WEATHER_CODES.get(code, ("Cloudy", "Conditions not classified"))
    return {
        "condition": category,
        "description": description,
        "temperature": float(current["temperature_2m"]),
        "humidity": float(current["relative_humidity_2m"]),
        "visibility": max(0.2, float(current.get("visibility", 10000)) / 1000),
        "wind_speed": float(current.get("wind_speed_10m", 0)),
        "observed_at": current.get("time", "latest observation"),
    }


def get_tomtom_flow(latitude: float, longitude: float) -> dict[str, float]:
    """Get current and free-flow speeds at a coordinate; requires TOMTOM_API_KEY."""
    api_key = os.getenv("TOMTOM_API_KEY", "").strip()
    if not api_key:
        raise LiveDataError("TOMTOM_API_KEY is not configured.")
    try:
        response = requests.get(
            "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json",
            params={"point": f"{latitude},{longitude}", "unit": "KMPH", "key": api_key},
            timeout=10,
        )
        response.raise_for_status()
        flow = response.json()["flowSegmentData"]
        current_speed = float(flow["currentSpeed"])
        free_speed = float(flow["freeFlowSpeed"])
        if current_speed < 0 or free_speed <= 0:
            raise ValueError("Traffic API returned invalid speed values.")
    except (requests.RequestException, ValueError, KeyError) as error:
        raise LiveDataError(f"TomTom traffic request failed: {error}") from error
    return {"current_speed": current_speed, "free_flow_speed": free_speed}
