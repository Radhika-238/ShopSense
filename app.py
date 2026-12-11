"""
ShopSense - app.py
Streamlit dashboard. It gets all data from the FastAPI backend using requests.
Run with:  streamlit run app.py   (start the API first)
"""
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="ShopSense", layout="wide")
st.title("ShopSense - Personalized E-Commerce Recommendations")


@st.cache_data(ttl=300)
def get(path):
    """Call the FastAPI backend and return the JSON response."""
    response = requests.get(f"{API_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


try:
    analytics, results = get("/analytics"), get("/metrics")
except requests.RequestException:
    st.error("Cannot reach the API. Run 'python model.py', then 'uvicorn api:app --reload', and refresh.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Overview & Customer Analytics", "Personalized Recommendations", "Model Performance"])

# ---------------------------------------------------------------- Section 1
with tab1:
    totals = analytics["totals"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{totals['customers']:,}")
    c2.metric("Products", f"{totals['products']:,}")
    c3.metric("Transactions", f"{totals['transactions']:,}")
    c4.metric("Revenue", f"£{totals['revenue']:,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Popular products (units sold)")
        st.bar_chart(pd.DataFrame(analytics["top_products"]).set_index("Description"))
    with right:
        st.subheader("Customer segment distribution")
        segments = pd.DataFrame(analytics["segments"]).set_index("Segment")
        st.bar_chart(segments["Customers"])

    st.subheader("RFM characteristics of each segment")
    st.dataframe(segments)
    st.caption("Recency = days since last order (lower is better). Frequency = number of orders. "
               "Monetary = total spend in £.")

# ---------------------------------------------------------------- Section 2
with tab2:
    customer_ids = [c["CustomerID"] for c in get("/customers")]
    customer_id = st.selectbox("Select a customer ID", customer_ids)
    data = get(f"/recommendations/{customer_id}")
    info = data["customer"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Segment", info["Segment"])
    c2.metric("Recency (days)", info["Recency"])
    c3.metric("Orders", info["Frequency"])
    c4.metric("Total spend", f"£{info['Monetary']:,.0f}")

    st.subheader("Top recommendations")
    recs = pd.DataFrame(data["recommendations"])
    st.dataframe(recs, hide_index=True)
    st.bar_chart(recs.set_index("Description")["Score"])

    st.subheader("Purchase history (most recent 50 products)")
    st.dataframe(pd.DataFrame(data["purchase_history"]), hide_index=True)

# ---------------------------------------------------------------- Section 3
with tab3:
    summary = results["summary"]
    metrics = pd.DataFrame(results["metrics"])
    st.write(f"Selected model (best on validation data): **{summary['selected_model']}**")
    st.write(f"Silhouette Score of customer segmentation: **{summary['silhouette_score']:.4f}** "
             f"({summary['segments']} segments)")
    st.caption(f"Splits - train: {summary['splits']['train']}; validation: {summary['splits']['validation']}; "
               f"test: {summary['splits']['test']}. Evaluated on {summary['validation_eval_customers']} validation "
               f"and {summary['test_eval_customers']} test customers (reproducible samples).")

    split = st.radio("Data split", ["test", "validation"], horizontal=True)
    table = metrics[metrics["Split"] == split].drop(columns="Split").set_index("Model")
    st.dataframe(table.style.format("{:.4f}"))
    st.bar_chart(table[["Precision@10", "NDCG@10"]])

    st.subheader("Improvement of selected model over popularity baseline (test)")
    improvement = summary["improvement_over_popularity_pct"]
    cols = st.columns(len(improvement))
    for col, (name, value) in zip(cols, improvement.items()):
        col.metric(name, f"{value:+.1f}%")
