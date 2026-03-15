import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.title("🚚 Delivery Operations Analytics")
st.caption("Identify weak delivery zones, late patterns, and route efficiency gaps")

@st.cache_data
def generate_delivery_data(n=5000, seed=42):
    np.random.seed(seed)
    zones = {
        "Downtown North":  (40.76,  -73.98, 0.06),
        "East Side":       (40.73,  -73.97, 0.10),
        "West End":        (40.77,  -74.01, 0.14),
        "Riverside":       (40.80,  -73.96, 0.18),
        "Harbor District": (40.70,  -74.02, 0.08),
        "Central Park":    (40.78,  -73.97, 0.12),
        "Old Quarter":     (40.72,  -74.00, 0.09),
        "Northgate":       (40.83,  -73.94, 0.22),
        "Business Bay":    (40.75,  -74.00, 0.07),
        "Lakeside":        (40.71,  -73.95, 0.16),
    }
    rows = []
    for _ in range(n):
        zone = np.random.choice(list(zones.keys()))
        lat_c, lon_c, late_rate = zones[zone]
        rows.append({
            "zone": zone,
            "lat": lat_c + np.random.normal(0, 0.015),
            "lon": lon_c + np.random.normal(0, 0.015),
            "delivered_on_time": np.random.random() > late_rate,
            "delivery_time_mins": int(np.random.normal(38, 12)),
            "distance_km": round(np.random.uniform(1.5, 18), 1),
            "orders_per_route": np.random.randint(4, 22),
            "driver_id": f"DRV-{np.random.randint(1, 51):03d}",
            "day_of_week": np.random.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
        })
    return pd.DataFrame(rows)

df = generate_delivery_data()

on_time_rate = df["delivered_on_time"].mean()
avg_time = df["delivery_time_mins"].mean()
avg_orders = df["orders_per_route"].mean()
worst_zone = df.groupby("zone")["delivered_on_time"].mean().idxmin()

col1, col2, col3, col4 = st.columns(4)
col1.metric("On-Time Rate", f"{on_time_rate:.1%}")
col2.metric("Avg Delivery Time", f"{avg_time:.0f} min")
col3.metric("Avg Orders / Route", f"{avg_orders:.1f}")
col4.metric("Weakest Zone", worst_zone, "Focus here", delta_color="inverse")

st.subheader("Zone Performance Scorecard")
zone_stats = df.groupby("zone").agg(
    on_time_rate=("delivered_on_time", "mean"),
    avg_time=("delivery_time_mins", "mean"),
    total_deliveries=("zone", "count"),
    avg_distance=("distance_km", "mean"),
    avg_orders_route=("orders_per_route", "mean")
).reset_index().sort_values("on_time_rate")

zone_stats["on_time_%"] = (zone_stats["on_time_rate"] * 100).round(1)
zone_stats["status"] = zone_stats["on_time_rate"].apply(
    lambda x: "🔴 Critical" if x < 0.85 else ("🟠 At Risk" if x < 0.92 else "🟢 Healthy")
)

st.dataframe(zone_stats[["zone", "status", "on_time_%", "avg_time", "avg_distance",
                            "avg_orders_route", "total_deliveries"]]
             .rename(columns={"avg_time": "Avg time (min)", "avg_distance": "Avg km",
                               "avg_orders_route": "Orders/route"}),
             use_container_width=True)

fig_bar = px.bar(
    zone_stats.sort_values("on_time_rate"),
    x="zone", y="on_time_%",
    color="on_time_%",
    color_continuous_scale=["#D85A30", "#EF9F27", "#1D9E75"],
    title="On-time delivery rate by zone",
    labels={"on_time_%": "On-Time %", "zone": "Delivery Zone"}
)
fig_bar.add_hline(y=92, line_dash="dash", line_color="#888",
                   annotation_text="Target: 92%")
fig_bar.update_layout(height=400, coloraxis_showscale=False)
st.plotly_chart(fig_bar, use_container_width=True)

st.subheader("Late Deliveries by Day of Week")
day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
day_stats = df.groupby("day_of_week")["delivered_on_time"].mean().reindex(day_order).reset_index()
day_stats.columns = ["Day", "On-Time Rate"]
fig_day = px.line(day_stats, x="Day", y="On-Time Rate", markers=True,
                   title="Weekly pattern of delivery performance")
fig_day.update_layout(height=320, yaxis_tickformat=".0%")
st.plotly_chart(fig_day, use_container_width=True)

st.subheader("Driver Performance Distribution")
driver_stats = df.groupby("driver_id")["delivered_on_time"].mean().reset_index()
driver_stats.columns = ["Driver", "On-Time Rate"]
fig_hist = px.histogram(driver_stats, x="On-Time Rate", nbins=20,
                         title="Distribution of on-time rate across drivers",
                         color_discrete_sequence=["#378ADD"])
fig_hist.add_vline(x=0.92, line_dash="dash", annotation_text="Target")
fig_hist.update_layout(height=320)
st.plotly_chart(fig_hist, use_container_width=True)