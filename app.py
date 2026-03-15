import streamlit as st

st.set_page_config(
    page_title="Retail Intelligence Suite",
    page_icon="🏪",
    layout="wide"
)
st.title("🏪 Retail Intelligence Suite")
st.markdown("""
A data science project covering core analytical challenges in B2B retail and e-commerce.

**Navigate using the sidebar:**
- 🧑‍🤝‍🧑 Customer Segmentation — RFM + K-Means clustering
- 🛒 Market Basket Analysis — FP-Growth association rules
- 📈 Demand Forecasting — Prophet time-series model
- 🚚 Delivery Operations — Zone-level efficiency analytics
""")
st.info("All data is synthetically generated to mirror realistic FMCG patterns in B2B retail.")