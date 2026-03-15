import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from datetime import datetime, timedelta

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("🏪 Customer Segmentation — RFM Analysis")
st.caption("Identify Champion, At-Risk, Lost, and New accounts across your network")

@st.cache_data
def generate_order_data(n_customers=500, n_orders=8000, seed=42):
    np.random.seed(seed)
    cities = ["New York", "London", "Toronto", "Sydney", "Dubai", "Singapore"]
    categories = ["Beverages", "Biscuits", "Dairy", "Snacks", "Household", "Personal Care"]

    customers = pd.DataFrame({
        "customer_id": [f"STR-{i:04d}" for i in range(n_customers)],
        "city": np.random.choice(cities, n_customers),
        "store_type": np.random.choice(["Convenience", "General Store", "Superette", "Mini Mart"], n_customers),
        "area_sqft": np.random.randint(150, 1200, n_customers),
    })

    end_date = datetime.today()
    start_date = end_date - timedelta(days=365)

    orders = pd.DataFrame({
        "order_id": range(n_orders),
        "customer_id": np.random.choice(customers["customer_id"], n_orders,
                         p=np.random.dirichlet(np.ones(n_customers) * 0.3)),
        "order_date": [start_date + timedelta(days=np.random.randint(0, 365)) for _ in range(n_orders)],
        "order_value": np.random.lognormal(mean=8.5, sigma=0.8, size=n_orders),
        "category": np.random.choice(categories, n_orders),
        "city": np.random.choice(cities, n_orders),
        "items_count": np.random.randint(1, 40, n_orders),
        "delivered_on_time": np.random.choice([True, False], n_orders, p=[0.88, 0.12])
    })

    # Attach city to each customer based on their most frequent order city
    city_per_customer = (
        orders.groupby("customer_id")["city"]
        .agg(lambda x: x.mode()[0])
        .reset_index()
        .rename(columns={"city": "primary_city"})
    )
    customers = customers.merge(city_per_customer, on="customer_id", how="left")
    return customers, orders

customers_df, orders_df = generate_order_data()

@st.cache_data
def compute_rfm(orders):
    snapshot_date = orders["order_date"].max() + timedelta(days=1)
    rfm = orders.groupby("customer_id").agg(
        recency=("order_date", lambda x: (snapshot_date - x.max()).days),
        frequency=("order_id", "count"),
        monetary=("order_value", "sum")
    ).reset_index()

    rfm["R"] = pd.qcut(rfm["recency"], 5, labels=[5, 4, 3, 2, 1])
    rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    rfm["M"] = pd.qcut(rfm["monetary"], 5, labels=[1, 2, 3, 4, 5])
    rfm["RFM_Score"] = rfm[["R", "F", "M"]].astype(int).sum(axis=1)

    def segment(row):
        r, f = int(row["R"]), int(row["F"])
        if r >= 4 and f >= 4: return "Champion"
        elif r >= 3 and f >= 3: return "Loyal"
        elif r >= 4 and f <= 2: return "New Store"
        elif r <= 2 and f >= 3: return "At Risk"
        elif r == 1 and f >= 2: return "Lost"
        else: return "Potential"

    rfm["Segment"] = rfm.apply(segment, axis=1)
    return rfm

# ── Sidebar filters ────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    all_cities = sorted(orders_df["city"].unique().tolist())
    selected_cities = st.multiselect("City", all_cities, default=all_cities)
    n_clusters = st.slider("K-Means clusters", 3, 8, 4)

# ── Apply city filter ──────────────────────────────────────────────────
if not selected_cities:
    st.warning("Please select at least one city.")
    st.stop()

filtered_orders = orders_df[orders_df["city"].isin(selected_cities)]

# Recompute RFM on filtered orders only
rfm_df = compute_rfm(filtered_orders)

# ── KPIs ───────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
champion_count = (rfm_df["Segment"] == "Champion").sum()
at_risk = (rfm_df["Segment"] == "At Risk").sum()
avg_order = filtered_orders["order_value"].mean()
total_rev = filtered_orders["order_value"].sum()

col1.metric("Champion Stores", champion_count, f"{champion_count/len(rfm_df)*100:.1f}% of base")
col2.metric("At-Risk Stores", at_risk, "Needs attention", delta_color="inverse")
col3.metric("Avg Order Value", f"${avg_order:,.0f}")
col4.metric("Total Revenue", f"${total_rev/1e6:.2f}M")

# ── Segment distribution ───────────────────────────────────────────────
st.subheader("Segment Distribution")
seg_counts = rfm_df["Segment"].value_counts().reset_index()
seg_counts.columns = ["Segment", "Count"]
color_map = {
    "Champion": "#1D9E75", "Loyal": "#5DCAA5", "New Store": "#378ADD",
    "At Risk": "#EF9F27", "Lost": "#D85A30", "Potential": "#888780"
}
fig_pie = px.pie(seg_counts, names="Segment", values="Count",
                  color="Segment", color_discrete_map=color_map, hole=0.4)
fig_pie.update_layout(height=380)
st.plotly_chart(fig_pie, use_container_width=True)

# ── Orders by city (new chart — shows filter is working) ───────────────
st.subheader("Orders by City (filtered)")
city_counts = filtered_orders["city"].value_counts().reset_index()
city_counts.columns = ["City", "Orders"]
fig_city = px.bar(city_counts, x="City", y="Orders",
                   color="City", title="Order volume per selected city")
fig_city.update_layout(height=320, showlegend=False)
st.plotly_chart(fig_city, use_container_width=True)

# ── K-Means clustering ─────────────────────────────────────────────────
st.subheader("K-Means Cluster Map (Recency vs Monetary)")

if len(rfm_df) < n_clusters:
    st.warning(f"Not enough stores ({len(rfm_df)}) for {n_clusters} clusters. Reduce the cluster count or select more cities.")
else:
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm_df[["recency", "frequency", "monetary"]])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm_df["cluster"] = kmeans.fit_predict(X).astype(str)

    fig_scatter = px.scatter(
        rfm_df, x="recency", y="monetary",
        color="cluster", size="frequency",
        hover_data=["customer_id", "Segment", "frequency"],
        labels={"recency": "Recency (days)", "monetary": "Total Spend ($)"},
        title="Store clusters by purchase behavior"
    )
    fig_scatter.update_layout(height=420)
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── Recommended actions ────────────────────────────────────────────────
st.subheader("Recommended Actions by Segment")
actions = {
    "Champion": ("🟢", "Offer early access to new SKUs, loyalty discounts"),
    "At Risk":  ("🟠", "Re-engage with targeted push notification + discount voucher"),
    "Lost":     ("🔴", "Assign field agent for win-back visit"),
    "New Store":("🔵", "Onboarding call + first 3-order discount"),
    "Potential":("🟡", "Upsell higher-margin categories"),
}
for seg, (icon, action) in actions.items():
    count = (rfm_df["Segment"] == seg).sum()
    st.write(f"{icon} **{seg}** ({count} stores) → {action}")