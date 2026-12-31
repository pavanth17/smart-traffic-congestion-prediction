import pandas as pd
import pytest

from src.data import clean_and_engineer_data, generate_sample_data
from src.live_data import LiveDataError
from src.live_routes import (
    geocode_location,
    get_osrm_routes,
    get_tomtom_routes,
    rank_osrm_routes_with_model,
)
from src.models import train_models


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_coordinate_search_validates_without_network():
    location = geocode_location("47.6062, -122.3321")
    assert location["latitude"] == 47.6062
    assert location["longitude"] == -122.3321


def test_geocoder_uses_identifying_user_agent(monkeypatch):
    seen = {}

    def fake_get(url, **kwargs):
        seen.update(kwargs)
        return FakeResponse([{"lat": "47.6", "lon": "-122.3", "display_name": "Seattle"}])

    monkeypatch.setattr("src.live_routes.requests.get", fake_get)
    location = geocode_location("Seattle")
    assert location["display_name"] == "Seattle"
    assert "SmartTraffic" in seen["headers"]["User-Agent"]
    assert seen["params"]["limit"] == 1


def test_osrm_routes_parse_geojson_and_travel_times(monkeypatch):
    payload = {
        "code": "Ok",
        "routes": [{
            "distance": 12500,
            "duration": 900,
            "geometry": {"coordinates": [[-122.3, 47.6], [-122.2, 47.7]]},
        }],
    }
    monkeypatch.setattr("src.live_routes.requests.get", lambda *args, **kwargs: FakeResponse(payload))
    routes = get_osrm_routes(
        {"latitude": 47.6, "longitude": -122.3},
        {"latitude": 47.7, "longitude": -122.2},
    )
    assert routes[0]["distance_km"] == 12.5
    assert routes[0]["travel_minutes"] == 15
    assert routes[0]["coordinates"] == [(47.6, -122.3), (47.7, -122.2)]
    assert routes[0]["congestion"] is None


def test_tomtom_routes_use_live_delay_and_rank_by_travel_time(monkeypatch):
    monkeypatch.setenv("TOMTOM_API_KEY", "test-key")
    payload = {
        "routes": [
            {
                "summary": {
                    "travelTimeInSeconds": 7200,
                    "noTrafficTravelTimeInSeconds": 6000,
                    "trafficDelayInSeconds": 1200,
                    "lengthInMeters": 30000,
                },
                "legs": [{"points": [{"latitude": 47.6, "longitude": -122.3}]}],
            },
            {
                "summary": {
                    "travelTimeInSeconds": 3600,
                    "noTrafficTravelTimeInSeconds": 3000,
                    "trafficDelayInSeconds": 600,
                    "lengthInMeters": 10000,
                },
                "legs": [{"points": [{"latitude": 47.6, "longitude": -122.3}]}],
            },
        ]
    }
    monkeypatch.setattr("src.live_routes.requests.get", lambda *args, **kwargs: FakeResponse(payload))
    routes = get_tomtom_routes(
        {"latitude": 47.6, "longitude": -122.3},
        {"latitude": 47.7, "longitude": -122.2},
    )
    assert [route["travel_minutes"] for route in routes] == [60, 120]
    assert routes[0]["congestion"] == "Medium"
    assert routes[0]["traffic_delay_minutes"] == 10
    assert routes[0]["source"] == "TomTom current-traffic routing"


def test_tomtom_routes_require_a_server_side_key(monkeypatch):
    monkeypatch.delenv("TOMTOM_API_KEY", raising=False)
    with pytest.raises(LiveDataError, match="TOMTOM_API_KEY"):
        get_tomtom_routes(
            {"latitude": 47.6, "longitude": -122.3},
            {"latitude": 47.7, "longitude": -122.2},
        )


def test_osrm_fallback_adds_model_estimate():
    data = clean_and_engineer_data(generate_sample_data(rows=600))
    models, _ = train_models(data)
    routes = [{
        "distance_km": 12,
        "travel_minutes": 20,
        "coordinates": [(47.6, -122.3), (47.7, -122.2)],
    }]
    ranked = rank_osrm_routes_with_model(
        routes,
        models["classifiers"]["Random Forest"],
        pd.Timestamp("2026-12-31 08:00"),
        "Rain",
    )
    assert ranked[0]["congestion"] in {"Low", "Medium", "High"}
    assert 0 <= ranked[0]["confidence"] <= 1
    assert "no live traffic" in ranked[0]["source"]


def test_coordinate_search_rejects_out_of_range_values():
    with pytest.raises(LiveDataError, match="outside the valid range"):
        geocode_location("95, -122")
