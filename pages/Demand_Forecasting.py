import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

st.title("📈 Demand Forecasting")
st.caption("Predict SKU-level demand to optimize inventory across your distribution network")

@st.cache_data
def generate_timeseries(sku, days=365, seed=0):
    np.random.seed(seed)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="D")
    base_demand = {
        "Cola 1.5L": 80, "Chocolate Cookies": 45,
        "Laundry Powder 1kg": 30, "Full Cream Milk 1L": 95, "Salted Crisps": 60
    }.get(sku, 50)

    trend = np.linspace(0, base_demand * 0.3, days)
    seasonality = base_demand * 0.25 * np.sin(2 * np.pi * np.arange(days) / 7)
    monthly = base_demand * 0.15 * np.sin(2 * np.pi * np.arange(days) / 30)
    noise = np.random.normal(0, base_demand * 0.12, days)
    demand = np.maximum(0, base_demand + trend + seasonality + monthly + noise)

    # Summer spike
    demand[170:200] *= 1.5

    return pd.DataFrame({"ds": dates, "y": demand})

with st.sidebar:
    sku = st.selectbox("Select SKU", [
        "Cola 1.5L", "Chocolate Cookies",
        "Laundry Powder 1kg", "Full Cream Milk 1L", "Salted Crisps"
    ])
    forecast_days = st.slider("Forecast horizon (days)", 7, 60, 30)
    include_holidays = st.checkbox("Include public holiday effects", value=True)

df_ts = generate_timeseries(sku)

@st.cache_data
def train_prophet(df, periods, add_holiday):
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.15,
        interval_width=0.90
    )
    if add_holiday:
        m.add_country_holidays(country_name="US")
    m.fit(df)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return m, forecast

model, forecast = train_prophet(df_ts, forecast_days, include_holidays)

future_demand = forecast.tail(forecast_days)["yhat"].sum()
peak_day = forecast.tail(forecast_days).loc[forecast.tail(forecast_days)["yhat"].idxmax(), "ds"]

col1, col2, col3 = st.columns(3)
col1.metric(f"Forecast: Next {forecast_days} days", f"{future_demand:,.0f} units")
col2.metric("Peak Demand Day", peak_day.strftime("%d %b %Y"))
col3.metric("Avg Daily Demand", f"{future_demand/forecast_days:.0f} units/day")

fig = go.Figure()
fig.add_trace(go.Scatter(x=df_ts["ds"], y=df_ts["y"], name="Actual",
                          line=dict(color="#1D9E75", width=1.5)))
fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], name="Forecast",
                          line=dict(color="#378ADD", width=2, dash="dash")))
fig.add_trace(go.Scatter(
    x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
    y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
    fill="toself", fillcolor="rgba(55,138,221,0.15)",
    line=dict(color="rgba(255,255,255,0)"), name="90% Confidence"
))
fig.update_layout(title=f"Demand forecast — {sku}", height=420,
                   xaxis_title="Date", yaxis_title="Units Ordered")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Trend & Seasonality Decomposition")
fig_comp = go.Figure()
fig_comp.add_trace(go.Scatter(x=forecast["ds"], y=forecast["trend"],
                               name="Trend", line=dict(color="#EF9F27")))
st.plotly_chart(fig_comp, use_container_width=True)

st.subheader("Inventory Recommendation")
safety_stock = future_demand * 0.15
reorder_point = future_demand / forecast_days * 3
st.info(f"""
**{sku} — Stocking recommendation for next {forecast_days} days**
- 📦 Forecasted demand: **{future_demand:,.0f} units**
- 🛡 Safety stock (15%): **{safety_stock:,.0f} units**
- 🔁 Reorder point: **{reorder_point:,.0f} units** (3-day lead time)
- ✅ Total stock to hold: **{future_demand + safety_stock:,.0f} units**
""")