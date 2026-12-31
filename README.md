# Smart Traffic Congestion Prediction and Route Analysis

A Streamlit dashboard for exploring historical traffic, comparing machine-learning models, simulating congestion, and ranking alternate routes. It starts with reproducible synthetic traffic data so the app works without a dataset or paid API credentials.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

In deployments, install `requirements.txt` and run `streamlit run app.py`. The first run trains the models in memory; no prebuilt model file is required.

## Deploy as a live website

1. Push this repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
3. Select this repository, the `main` branch, and `app.py` as the app entry point.
4. Deploy. The public Open-Meteo weather endpoint works without secrets.
5. To enable TomTom speeds, open the deployed app's **Settings → Secrets** and add `TOMTOM_API_KEY = "your-key"`, then reboot the app.

The app trains its models on startup, so the first load may take longer. Follow Streamlit Community Cloud's current usage limits and keep credentials in its Secrets settings, never in the repository.

## Dashboard modules

- **Overview:** dataset and model KPIs plus hourly traffic.
- **EDA:** date range, weather, and road filters; hourly/weekend patterns, weather impact, and a correlation heatmap.
- **Model evaluation:** held-out Accuracy, weighted Precision/Recall/F1, regression RMSE, feature importance, and a selected classifier's confusion matrix.
- **What-if simulator:** time, weather, and segment inputs with a class probability/confidence.
- **Route analysis:** compares up to three distinct paths in a demo network; minimizes predicted congestion, then estimated travel time.
- **Data settings:** CSV upload, schema/cleaning feedback, plus live data status.

## Data and models

The generated dataset contains `timestamp`, `route_id`, `road_segment`, `origin`, `destination`, `traffic_volume`, `average_speed`, `weather_condition`, `temperature`, `humidity`, `visibility`, and `congestion_level`. CSVs must include those columns. Invalid timestamps and duplicate rows are removed, numeric gaps are median-imputed (zero if a column has no numeric values), and unsupported target labels are excluded. Training reports an explicit message if there are too few examples to stratify all observed classes into train and evaluation sets. Time features include hour, weekday, month, weekend, and peak-hour flags.

Linear Regression, Random Forest, and Gradient Boosting are each trained for classification and ordinal regression. Classification metrics use a stratified holdout split; Precision, Recall, and F1 use weighted averaging. Regression predicts congestion scores (`Low=0`, `Medium=1`, `High=2`), and reports RMSE. The regression implementation is for comparison; selectable live predictions use the classifiers.

**Important:** this demo network is illustrative, not a map or production navigation service. Segment topology, distances, and base speed limits are synthetic Seattle-area examples. Route estimates are not turn-by-turn directions and should not be used for safety-critical travel.

## Live APIs and credentials

- Current weather uses the public **Open-Meteo Forecast API** (no API key), queried for the selected demo location. Network errors are shown in the app; the dashboard still works with manual weather inputs.
- Optional current road speed uses the **TomTom Traffic Flow API**. Create a TomTom developer key, then set `TOMTOM_API_KEY` in the server environment or Streamlit secrets. For Streamlit Community Cloud, add it under **App settings → Secrets**:

  ```toml
  TOMTOM_API_KEY = "your-key"
  ```

  For local use, copy `.env.example` to `.env` and add your key there.
  Do not put real keys in source control or expose them in frontend code. If not configured, routing uses the model's traffic estimates. TomTom availability, quota, and terms depend on the account and region.

Traffic volume and the road graph are not supplied by a live API in this demo. Only weather is live by default; TomTom speed data is an optional live overlay. A production deployment should connect a licensed city traffic feed, validate its coverage, and replace the illustrative graph with a maintained road network.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
