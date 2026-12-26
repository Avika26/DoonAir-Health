import sqlite3
import pandas as pd
import geopandas as gpd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="DoonAir-Health | Dehradun AQI Dashboard",
    page_icon="🌫️",
    layout="wide"
)

@st.cache_data
def load_data():
    with sqlite3.connect("Data/processed/doon_air.db") as conn:
        daily = pd.read_sql("SELECT * FROM daily_aqi WHERE is_valid_day = 1", conn)
        hourly = pd.read_sql("SELECT * FROM hourly_aqi", conn)
        ukpcb = pd.read_sql("SELECT * FROM ukpcb_stations", conn)
    daily["date"] = pd.to_datetime(daily["date"])
    preds = pd.read_csv("Data/processed/aqi_forecast_predictions.csv")
    preds["date"] = pd.to_datetime(preds["date"])
    return daily, hourly, ukpcb, preds

daily, hourly, ukpcb, preds = load_data()

@st.cache_data
def load_spatial():
    wards = gpd.read_file("Data/raw/geospatial/dehradun.geojson").to_crs(epsg=4326)
    stations = gpd.read_file("Data/processed/station_wards.geojson").to_crs(epsg=4326)
    return wards, stations

wards_gdf, stations_gdf = load_spatial()

st.title("🌫️ DoonAir-Health: Dehradun Air Quality & Health Risk (2023–2026)")
st.caption("CPCB Doon University • UKPCB 4-Station Network • Sentinel-5P / MODIS / WorldPop • XGBoost L1 Forecast")

tab1, tab2, tab3 = st.tabs([
    "📈 Trends & Health Risk",
    "🗺️ 108-Ward Risk Map",
    "🤖 XGBoost L1 Forecast"
])

with tab1:
    st.subheader("Daily AQI Overview (Valid Days: 1,254)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Valid Days", f"{len(daily):,}")
    c2.metric("Average Daily AQI", f"{daily['aqi_mean'].mean():.1f}")
    c3.metric("Test MAE (XGBoost L1)", "17.61", delta="-1.44 vs Naive")

    # 1. Interactive 2023–2026 Daily AQI Timeline
    fig_trend = px.line(
        daily,
        x="date",
        y="aqi_mean",
        title="Dehradun Daily Mean AQI (Doon University, 2023–2026)",
        labels={"date": "Date", "aqi_mean": "Daily Mean AQI"},
        color_discrete_sequence=["#1f77b4"]
    )
    fig_trend.add_hline(y=100, line_dash="dash", line_color="orange", annotation_text="CPCB Satisfactory Limit (100)")
    st.plotly_chart(fig_trend, use_container_width=True)

    # 2. Side-by-side: Hourly Inversion Curve + UKPCB 4-Station Gap
    col_left, col_right = st.columns(2)

    with col_left:
        hourly_avg = hourly.groupby("hour", as_index=False)["aqi_clean"].mean()
        fig_hour = px.line(
            hourly_avg,
            x="hour",
            y="aqi_clean",
            markers=True,
            title="Average Hourly AQI Cycle (Inversion Curve)",
            labels={"hour": "Hour of Day (0–23)", "aqi_clean": "Average AQI"},
            color_discrete_sequence=["#d62728"]
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    with col_right:
        station_avg = ukpcb.groupby("Station", as_index=False)[["PM10", "PM2.5"]].mean()
        station_melt = station_avg.melt(id_vars="Station", var_name="Pollutant", value_name="Concentration")
        fig_ukpcb = px.bar(
            station_melt,
            x="Station",
            y="Concentration",
            color="Pollutant",
            barmode="group",
            title="UKPCB 4-Station Average PM10 & PM2.5 (µg/m³)",
            labels={"Station": "Monitoring Station", "Concentration": "µg/m³"}
        )
        fig_ukpcb.add_hline(y=5, line_dash="dot", line_color="green", annotation_text="WHO PM2.5 Annual (5)")
        st.plotly_chart(fig_ukpcb, use_container_width=True)


with tab2:
    st.subheader("Dehradun 108-Ward Boundaries & UKPCB 4-Station Exposure Map")
    st.caption("Hover over any station bubble to see its mapped ward and 2023-2026 average PM2.5, PM10, and NO₂.")

    # Quick summary metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ISBT (Ward 78)", "85.4 µg/m³", "PM2.5 Avg")
    m2.metric("Clock Tower (Ward 19)", "85.0 µg/m³", "PM2.5 Avg")
    m3.metric("Raipur (Ward 63)", "79.5 µg/m³", "PM2.5 Avg")
    m4.metric("Doon Univ (Ward 85)", "39.6 µg/m³", "PM2.5 Avg")

    # Build interactive scatter_map with 108 ward polygons + 4 station bubbles
    fig_map = px.scatter_mapbox(
        stations_gdf,
        lat=stations_gdf.geometry.y,
        lon=stations_gdf.geometry.x,
        color="PM2.5",
        size="PM2.5",
        size_max=30,
        color_continuous_scale="YlOrRd",
        hover_name="Station",
        hover_data={
            "ward_name": True,
            "ward_number": True,
            "PM2.5": True,
            "PM10": True,
            "NO2": True
        },
        zoom=11.3,
        center={"lat": 30.305, "lon": 78.040},
        mapbox_style="open-street-map",
        title="Dehradun UKPCB Stations — 4-Year Average PM2.5 (µg/m³)"
    )

    # Overlay the 108 municipal ward outlines
    fig_map.update_layout(
        mapbox_layers=[{
            "sourcetype": "geojson",
            "source": wards_gdf.__geo_interface__,
            "type": "line",
            "color": "#5f7a99",
            "line": {"width": 0.8}
        }],
        margin={"r": 0, "t": 40, "l": 0, "b": 0},
        height=550
    )

    st.plotly_chart(fig_map, use_container_width=True)

    # Show the clean station summary table underneath
    st.markdown("#### Mapped Station Summary (2023–2026 Averages)")
    st.dataframe(
        stations_gdf[["Station", "ward_name", "ward_number", "PM2.5", "PM10", "NO2"]],
        use_container_width=True,
        hide_index=True
    )


with tab3:
    st.subheader("XGBoost L1 Daily AQI Forecast (2026 Unseen Test Set)")
    st.caption("Chronological 80/20 split (no shuffling). Shading shows the honest ±18 AQI confidence band based on Test MAE 17.61.")

    # 1. Model Scorecard Metrics
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("XGBoost L1 Test MAE", "17.61", "-1.44 vs Naive")
    f2.metric("XGBoost L1 Test RMSE", "24.90", "-3.91 vs Naive")
    f3.metric("Naive Baseline MAE", "19.05")
    f4.metric("Naive Baseline RMSE", "28.81")

    # Detect actual and predicted column names automatically
    actual_col = next((c for c in ["actual", "y_true", "aqi_mean", "actual_aqi"] if c in preds.columns), preds.columns[1])
    pred_col = next((c for c in ["predicted", "y_pred", "pred_aqi", "forecast", "xgb_pred"] if c in preds.columns), preds.columns[2])

    # 2. Interactive Actual vs. Predicted + ±18 AQI Confidence Band
    fig_fc = go.Figure()

    # Shaded ±18 AQI confidence band
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([preds["date"], preds["date"][::-1]]),
        y=pd.concat([preds[pred_col] + 18, (preds[pred_col] - 18)[::-1]]),
        fill="toself",
        fillcolor="rgba(214, 39, 40, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="±18 AQI Confidence Band"
    ))

    # Actual AQI line
    fig_fc.add_trace(go.Scatter(
        x=preds["date"],
        y=preds[actual_col],
        mode="lines",
        name="Actual AQI",
        line=dict(color="#1f77b4", width=2)
    ))

    # Predicted AQI line
    fig_fc.add_trace(go.Scatter(
        x=preds["date"],
        y=preds[pred_col],
        mode="lines",
        name="XGBoost L1 Forecast",
        line=dict(color="#d62728", width=1.8, dash="dash")
    ))

    fig_fc.update_layout(
        title="Dehradun Daily AQI: Actual vs. XGBoost L1 Forecast (Test Set)",
        xaxis_title="Date",
        yaxis_title="Daily Mean AQI",
        hovermode="x unified",
        height=460,
        margin={"r": 10, "t": 50, "l": 10, "b": 10}
    )

    st.plotly_chart(fig_fc, use_container_width=True)

    # 3. Preview table of recent predictions
    with st.expander("View Recent Forecast Table"):
        st.dataframe(preds.tail(20), use_container_width=True, hide_index=True)