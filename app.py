"""Streamlit dashboard for smart traffic prediction and route analysis."""

from __future__ import annotations

import os
from datetime import datetime
from io import StringIO

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix

from src.data import CONGESTION_LEVELS, ROAD_SEGMENTS, WEATHER_CONDITIONS, clean_and_engineer_data, generate_sample_data, make_prediction_row
from src.live_data import LiveDataError, get_live_weather, get_tomtom_flow
from src.models import FEATURES, export_model_bundle, feature_importance, predict_congestion, predict_labels, train_models
from src.routing import NODE_COORDINATES, get_route_options

st.set_page_config(page_title="Smart Traffic | Route Intelligence", page_icon="🚦", layout="wide")

COLORS = {"Low": "#23a889", "Medium": "#f0ad4e", "High": "#ef6461"}
load_dotenv()


@st.cache_data(show_spinner=False)
def get_sample_data() -> pd.DataFrame:
    return clean_and_engineer_data(generate_sample_data())


@st.cache_resource(show_spinner="Training classification and regression models…")
def get_trained_models(data_json: str):
    data = pd.read_json(StringIO(data_json), orient="split")
    return train_models(data)


@st.cache_data(ttl=600, show_spinner=False)
def cached_weather(location: str):
    return get_live_weather(location)


@st.cache_data(ttl=300, show_spinner=False)
def cached_traffic_flow(latitude: float, longitude: float):
    return get_tomtom_flow(latitude, longitude)


def init_state() -> None:
    if "traffic_data" not in st.session_state:
        st.session_state.traffic_data = get_sample_data()
        st.session_state.data_source = "Generated synthetic sample"


def show_kpis(data: pd.DataFrame, metrics: pd.DataFrame) -> None:
    best_accuracy = metrics["Accuracy"].max()
    peak_alerts = int(data["is_peak_hour"].sum())
    average_congestion = data["congestion_level"].map({"Low": 1, "Medium": 2, "High": 3}).mean()
    columns = st.columns(4)
    columns[0].metric("Road segments monitored", data["route_id"].nunique())
    columns[1].metric("Average congestion index", f"{average_congestion:.2f} / 3")
    columns[2].metric("Peak-hour records", f"{peak_alerts:,}")
    columns[3].metric("Best model accuracy", f"{best_accuracy:.1%}")


def sidebar_controls() -> tuple[pd.DataFrame, str]:
    st.sidebar.markdown("## 🚦 Traffic Intelligence")
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Explore data", "Model evaluation", "What-if simulator", "Route analysis", "Data settings"],
    )
    uploaded = st.sidebar.file_uploader("Optional historical CSV", type=["csv"], help="Upload a file with the schema documented in README.md.")
    if uploaded is not None:
        try:
            data = clean_and_engineer_data(pd.read_csv(uploaded))
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.sidebar.error(f"Could not use uploaded CSV: {error}")
            data = st.session_state.traffic_data
        else:
            st.session_state.traffic_data = data
            st.session_state.data_source = uploaded.name
    return st.session_state.traffic_data, page


def show_live_weather(location: str) -> dict | None:
    try:
        weather = cached_weather(location)
    except LiveDataError as error:
        st.warning(f"Live weather is unavailable. Use the manual weather selector instead. Details: {error}")
        return None
    st.caption(
        f"Live Open-Meteo · {weather['description']} · {weather['temperature']:.1f}°C · "
        f"humidity {weather['humidity']:.0f}% · visibility {weather['visibility']:.1f} km · "
        f"observed {weather['observed_at']}"
    )
    return weather


def page_overview(data: pd.DataFrame, metrics: pd.DataFrame) -> None:
    st.title("Traffic intelligence overview")
    st.caption(f"Data source: {st.session_state.data_source} · {len(data):,} observations")
    show_kpis(data, metrics)
    left, right = st.columns([1.7, 1])
    with left:
        hourly = data.groupby("hour", as_index=False).agg(
            traffic_volume=("traffic_volume", "mean"),
            average_speed=("average_speed", "mean"),
        )
        fig = px.line(hourly, x="hour", y=["traffic_volume", "average_speed"], markers=True,
                      title="Average traffic and speed by hour", labels={"value": "Average", "hour": "Hour of day", "variable": "Measure"})
        st.plotly_chart(fig, width="stretch")
    with right:
        counts = data["congestion_level"].value_counts().reindex(CONGESTION_LEVELS, fill_value=0).rename_axis("Level").reset_index(name="Observations")
        fig = px.pie(counts, names="Level", values="Observations", hole=0.55, color="Level", color_discrete_map=COLORS, title="Congestion mix")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Model snapshot")
    display = metrics.copy().sort_values("Accuracy", ascending=False).reset_index(drop=True)
    display["Accuracy"] = display["Accuracy"].map("{:.1%}".format)
    display["Precision"] = display["Precision"].map("{:.1%}".format)
    display["Recall"] = display["Recall"].map("{:.1%}".format)
    display["F1-score"] = display["F1-score"].map("{:.1%}".format)
    display["RMSE"] = display["RMSE"].map("{:.3f}".format)
    st.dataframe(display, width="stretch", hide_index=True)


def page_eda(data: pd.DataFrame) -> None:
    st.title("Explore historical traffic")
    min_date, max_date = data["timestamp"].min().date(), data["timestamp"].max().date()
    c1, c2, c3 = st.columns(3)
    date_range = c1.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)
    weather_options = ["All"] + sorted(data["weather_condition"].unique().tolist())
    selected_weather = c2.selectbox("Weather", weather_options)
    segment_options = ["All"] + sorted(data["road_segment"].unique().tolist())
    selected_segment = c3.selectbox("Road segment", segment_options)
    filtered = data[data["timestamp"].dt.date.between(date_range[0], date_range[-1])]
    if selected_weather != "All":
        filtered = filtered[filtered["weather_condition"] == selected_weather]
    if selected_segment != "All":
        filtered = filtered[filtered["road_segment"] == selected_segment]
    if filtered.empty:
        st.info("No observations match the selected filters.")
        return

    hour_chart = filtered.groupby("hour", as_index=False).agg(volume=("traffic_volume", "mean"), speed=("average_speed", "mean"))
    st.plotly_chart(px.line(hour_chart, x="hour", y=["volume", "speed"], markers=True, title="Hourly traffic flow", labels={"value": "Average", "hour": "Hour"}), width="stretch")
    left, right = st.columns(2)
    with left:
        weekend = filtered.assign(period=filtered["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
        fig = px.box(weekend, x="period", y="traffic_volume", color="period", title="Traffic volume: weekday vs weekend")
        st.plotly_chart(fig, width="stretch")
    with right:
        weather_impact = filtered.groupby("weather_condition", as_index=False).agg(
            volume=("traffic_volume", "mean"), speed=("average_speed", "mean"),
            high_share=("congestion_level", lambda values: (values == "High").mean()),
        )
        fig = px.bar(weather_impact, x="weather_condition", y=["volume", "speed"], barmode="group", title="Weather impact on flow")
        st.plotly_chart(fig, width="stretch")
        st.plotly_chart(px.bar(weather_impact, x="weather_condition", y="high_share", title="Share of high-congestion observations", labels={"high_share": "High congestion share"}), width="stretch")

    st.subheader("Feature correlation")
    numeric = filtered[["traffic_volume", "average_speed", "temperature", "humidity", "visibility", "hour", "day_of_week"]].corr()
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="vlag", center=0, ax=axis)
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def page_models(data: pd.DataFrame, models: dict, metrics: pd.DataFrame) -> str:
    st.title("Model training and evaluation")
    st.caption("Metrics use a stratified 25% holdout; regression labels encode Low=0, Medium=1, High=2.")
    st.dataframe(metrics.style.format({column: "{:.3f}" for column in ["Accuracy", "Precision", "Recall", "F1-score", "RMSE"]}), width="stretch", hide_index=True)
    long_metrics = metrics.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-score"], var_name="Metric", value_name="Score")
    st.plotly_chart(px.bar(long_metrics, x="Model", y="Score", color="Metric", barmode="group", title="Classification model comparison", range_y=[0, 1]), width="stretch")
    model_name = st.selectbox("Classifier used for live predictions", list(models["classifiers"]), index=int(metrics["Accuracy"].argmax()))
    st.download_button(
        "Download selected model bundle",
        data=export_model_bundle(models, model_name),
        file_name=f"traffic_{model_name.lower().replace(' ', '_')}.joblib",
        mime="application/octet-stream",
    )
    left, right = st.columns(2)
    with left:
        importance = feature_importance(models["classifiers"][model_name]).head(12)
        st.plotly_chart(px.bar(importance.sort_values("Importance"), x="Importance", y="Feature", orientation="h", title=f"Feature importance · {model_name}"), width="stretch")
    with right:
        sample = data.sample(min(250, len(data)), random_state=42)
        prediction = predict_labels(models["classifiers"][model_name], sample)
        matrix = confusion_matrix(sample["congestion_level"], prediction, labels=CONGESTION_LEVELS)
        fig = px.imshow(matrix, x=CONGESTION_LEVELS, y=CONGESTION_LEVELS, text_auto=True, color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual", "color": "Count"}, title="Confusion matrix (sample)")
        st.plotly_chart(fig, width="stretch")
    regressor = models["regressors"][model_name]
    st.metric(f"{model_name} regression RMSE", f"{metrics.loc[metrics['Model'] == model_name, 'RMSE'].iloc[0]:.3f}")
    return model_name


def prediction_inputs(location_options: list[str], key: str) -> tuple[datetime, str, dict | None]:
    now = datetime.now().replace(second=0, microsecond=0)
    location = st.selectbox("Weather location", location_options, key=f"{key}_location")
    live_weather = show_live_weather(location)
    use_live_weather = st.checkbox(
        "Apply current weather to prediction",
        value=live_weather is not None,
        key=f"{key}_use_live_weather",
    )
    cols = st.columns(3)
    departure_date = cols[0].date_input("Departure date", now.date(), key=f"{key}_date")
    departure_time = cols[1].time_input("Departure time", now.time(), key=f"{key}_time")
    weather_choices = list(WEATHER_CONDITIONS)
    default_weather = live_weather["condition"] if use_live_weather and live_weather else "Clear"
    selected_weather = cols[2].selectbox("Weather condition", weather_choices, index=weather_choices.index(default_weather), key=f"{key}_weather")
    return datetime.combine(departure_date, departure_time), selected_weather, live_weather if use_live_weather else None


def page_simulator(models: dict, model_name: str) -> None:
    st.title("Congestion what-if simulator")
    segments = pd.DataFrame(ROAD_SEGMENTS)
    selected_segment_name = st.selectbox("Road segment", segments["road_segment"].tolist())
    selected_segment = segments.loc[segments["road_segment"] == selected_segment_name].iloc[0].to_dict()
    departure, weather, live = prediction_inputs(sorted(NODE_COORDINATES), "sim")
    if live:
        weather = live["condition"]
    if st.button("Predict congestion", type="primary"):
        row = make_prediction_row(
            selected_segment, pd.Timestamp(departure), weather,
            live["temperature"] if live else 18,
            live["humidity"] if live else 60,
            live["visibility"] if live else 10,
        )
        level, confidence, distribution = predict_congestion(models["classifiers"][model_name], row)
        st.markdown(f"<div style='padding:1.2rem;border-radius:12px;background:{COLORS[level]};color:white;font-size:1.5rem;font-weight:700'>Predicted {level} congestion · {confidence:.0%} confidence</div>", unsafe_allow_html=True)
        st.plotly_chart(px.bar(pd.DataFrame({"Level": list(distribution), "Probability": list(distribution.values())}), x="Level", y="Probability", color="Level", color_discrete_map=COLORS, title="Class probabilities", range_y=[0, 1]), width="stretch")
        st.caption(f"Inputs: {departure:%A %Y-%m-%d %H:%M} · {'weekend' if departure.weekday() >= 5 else 'weekday'} · {'peak hour' if row['is_peak_hour'] else 'off-peak'} · {weather} · {model_name}")


def page_routes(models: dict, model_name: str) -> None:
    st.title("Smart route analysis")
    origin_col, destination_col = st.columns(2)
    origin = origin_col.selectbox("Origin", list(NODE_COORDINATES), index=0)
    destination = destination_col.selectbox("Destination", list(NODE_COORDINATES), index=3)
    departure, weather, live_weather = prediction_inputs([origin], "route")
    if live_weather:
        weather = live_weather["condition"]
    use_live_traffic = st.toggle("Use TomTom live traffic speeds", value=False, help="Requires TOMTOM_API_KEY on the server.")
    live_speeds = {}
    traffic_errors = []
    if st.button("Compare routes", type="primary"):
        try:
            preliminary = get_route_options(origin, destination, pd.Timestamp(departure), weather, models["classifiers"][model_name])
        except ValueError as error:
            st.error(str(error))
            return
        if use_live_traffic:
            for route in preliminary:
                for segment in route["segments"]:
                    midpoint = NODE_COORDINATES[segment["From"]]
                    endpoint = NODE_COORDINATES[segment["To"]]
                    lat = (midpoint[0] + endpoint[0]) / 2
                    lon = (midpoint[1] + endpoint[1]) / 2
                    try:
                        flow = cached_traffic_flow(lat, lon)
                    except LiveDataError as error:
                        traffic_errors.append(str(error))
                        break
                    road = next(item for item in ROAD_SEGMENTS if item["road_segment"] == segment["Segment"])
                    live_speeds[road["route_id"]] = flow["current_speed"]
            if traffic_errors:
                st.warning(f"TomTom overlay unavailable; using model-based speeds. {traffic_errors[0]}")
        routes = get_route_options(
            origin, destination, pd.Timestamp(departure), weather,
            models["classifiers"][model_name],
            temperature=live_weather["temperature"] if live_weather else 18,
            humidity=live_weather["humidity"] if live_weather else 60,
            visibility=live_weather["visibility"] if live_weather else 10,
            live_speeds=live_speeds,
        )
        recommended = routes[0]
        st.success(f"Recommended · {' → '.join(recommended['path'])} · {recommended['congestion']} expected congestion")
        cards = st.columns(len(routes))
        for index, (card, route) in enumerate(zip(cards, routes)):
            with card:
                st.markdown(f"### {'⭐ Recommended' if index == 0 else f'Alternative {index}'}")
                st.metric("Expected congestion", route["congestion"])
                st.metric("Estimated travel time", f"{route['travel_minutes']:.0f} min")
                st.metric("Distance", f"{route['distance_km']:.1f} km")
                st.caption(f"Average confidence {route['confidence']:.0%}")
                st.write(" → ".join(route["path"]))
        slowest = max(route["travel_minutes"] for route in routes)
        st.info(f"Estimated time saved vs. the slowest alternative: {max(0, slowest - recommended['travel_minutes']):.0f} min. Estimates are model-based, not navigation guarantees.")
        details = pd.DataFrame([
            {"Route": f"Route {index + 1}: {' → '.join(route['path'])}", **segment}
            for index, route in enumerate(routes) for segment in route["segments"]
        ])
        st.subheader("Segment-by-segment forecast")
        st.dataframe(details, width="stretch", hide_index=True)
        route_fig = px.scatter(
            pd.DataFrame({"Route": [f"Route {i + 1}" for i in range(len(routes))], "Distance (km)": [r["distance_km"] for r in routes], "Travel time (min)": [r["travel_minutes"] for r in routes], "Congestion": [r["congestion"] for r in routes]}),
            x="Distance (km)", y="Travel time (min)", color="Congestion", color_discrete_map=COLORS, title="Route comparison", hover_data=["Route"],
        )
        st.plotly_chart(route_fig, width="stretch")


def page_data_settings(data: pd.DataFrame) -> None:
    st.title("Data settings and live sources")
    st.write(f"Current dataset: **{st.session_state.data_source}** · {len(data):,} cleaned rows · {data['route_id'].nunique()} segments.")
    st.write("Use the sidebar CSV uploader to replace the in-memory data. The app expects the documented 12-column historical traffic schema.")
    st.subheader("Live API status")
    st.markdown("- **Weather:** Open-Meteo current conditions, no API key required.")
    st.markdown(f"- **Traffic speeds:** {'TomTom key detected in environment.' if os.getenv('TOMTOM_API_KEY') else 'TomTom optional; set `TOMTOM_API_KEY` to enable live flow-speed overlay.'}")
    st.markdown("- Historical traffic counts and the route graph are synthetic demo data.")
    st.subheader("Network coverage")
    st.dataframe(pd.DataFrame(ROAD_SEGMENTS), width="stretch", hide_index=True)


def main() -> None:
    if not os.getenv("TOMTOM_API_KEY", "").strip():
        try:
            secret_key = st.secrets.get("TOMTOM_API_KEY", "")
        except FileNotFoundError:
            secret_key = ""
        if secret_key:
            os.environ["TOMTOM_API_KEY"] = str(secret_key)
    init_state()
    data, page = sidebar_controls()
    data_json = data.to_json(orient="split", date_format="iso")
    with st.spinner("Preparing model evaluation…"):
        try:
            models, metrics = get_trained_models(data_json)
        except ValueError as error:
            st.error(f"Cannot train models with the active dataset: {error}")
            st.stop()
    if page == "Overview":
        page_overview(data, metrics)
    elif page == "Explore data":
        page_eda(data)
    elif page == "Model evaluation":
        selected_model = page_models(data, models, metrics)
        st.session_state.selected_model = selected_model
    elif page == "What-if simulator":
        page_simulator(models, st.session_state.get("selected_model", "Random Forest"))
    elif page == "Route analysis":
        page_routes(models, st.session_state.get("selected_model", "Random Forest"))
    else:
        page_data_settings(data)


if __name__ == "__main__":
    main()
