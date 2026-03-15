import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import plotly.graph_objects as go
import networkx as nx

st.title("🛒 Market Basket Analysis")
st.caption("Discover which SKUs travel together — power cross-sell and bundle strategies")

@st.cache_data
def generate_basket_data(n_transactions=3000, seed=42):
    np.random.seed(seed)
    products = {
        "Beverages":  ["Cola 1.5L", "Sparkling Water", "Orange Juice 1L", "Energy Drink", "Iced Tea"],
        "Biscuits":   ["Chocolate Cookies", "Cream Crackers", "Digestive Biscuits", "Wafer Rolls", "Rice Cakes"],
        "Dairy":      ["Full Cream Milk 1L", "Greek Yogurt", "Cheddar Cheese", "Unsalted Butter"],
        "Snacks":     ["Salted Crisps", "Cheese Puffs", "Mixed Nuts 200g", "Pretzels"],
        "Household":  ["Laundry Powder 1kg", "Dish Soap 500ml", "Sponge Pack", "Toilet Cleaner"],
        "Personal":   ["Shampoo 200ml", "Body Wash 250ml", "Toothpaste 75ml", "Conditioner 200ml"],
    }
    all_products = [p for cat in products.values() for p in cat]

    correlated = [
        ("Cola 1.5L", "Salted Crisps"),
        ("Chocolate Cookies", "Full Cream Milk 1L"),
        ("Laundry Powder 1kg", "Sponge Pack"),
        ("Shampoo 200ml", "Conditioner 200ml"),
    ]

    transactions = []
    for _ in range(n_transactions):
        basket_size = np.random.randint(2, 12)
        basket = list(np.random.choice(all_products, size=min(basket_size, len(all_products)), replace=False))
        for a, b in correlated:
            if a in basket and np.random.random() < 0.7 and b not in basket:
                basket.append(b)
        transactions.append(basket)
    return transactions

transactions = generate_basket_data()

@st.cache_data
def encode_and_mine(transactions, min_support, min_confidence):
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    # Fix: cast column names to plain Python strings (numpy/mlxtend compatibility)
    df_encoded = pd.DataFrame(te_array, columns=[str(c) for c in te.columns_])
    frequent = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
    if len(frequent) == 0:
        return pd.DataFrame()
    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values("lift", ascending=False)
    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))
    return rules
    

with st.sidebar:
    min_support = st.slider("Min Support", 0.01, 0.15, 0.04, 0.01)
    min_confidence = st.slider("Min Confidence", 0.1, 0.9, 0.4, 0.05)

rules_df = encode_and_mine(transactions, min_support, min_confidence)

if rules_df.empty:
    st.warning("No rules found. Lower the support/confidence thresholds.")
else:
    col1, col2, col3 = st.columns(3)
    col1.metric("Association Rules Found", len(rules_df))
    col2.metric("Highest Lift", f"{rules_df['lift'].max():.2f}x")
    col3.metric("Avg Confidence", f"{rules_df['confidence'].mean():.1%}")

    st.subheader("Top Product Pairs by Lift")
    top_rules = rules_df.head(15)[["antecedents", "consequents", "support", "confidence", "lift"]]
    st.dataframe(top_rules.style.format({
        "support": "{:.2%}", "confidence": "{:.2%}", "lift": "{:.2f}"
    }), use_container_width=True)

    st.subheader("Product Association Network")
    top_n = rules_df.head(20)
    G = nx.DiGraph()
    for _, row in top_n.iterrows():
        G.add_edge(row["antecedents"], row["consequents"], weight=row["lift"])

    pos = nx.spring_layout(G, seed=42)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                              line=dict(width=0.8, color="#888")))
    fig.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text",
                              text=list(G.nodes()), textposition="top center",
                              marker=dict(size=14, color="#1D9E75")))
    fig.update_layout(showlegend=False, height=480,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Suggested Product Bundles")
    for _, row in rules_df[rules_df["lift"] > 2.0].head(5).iterrows():
        st.info(f"Bundle: **{row['antecedents']}** + **{row['consequents']}** "
                f"| Lift: {row['lift']:.2f}x | Confidence: {row['confidence']:.1%}")