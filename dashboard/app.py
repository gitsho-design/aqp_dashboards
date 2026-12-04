# Step 5: the dashboards
# Run: streamlit run dashboard/app.py
#
# Three pages share one sidebar (filters and router settings)
#   1. Exact dashboard        every panel on the full table
#   2. Approximate dashboard  every panel through the router (samples with error bounds)
#   3. Comparison & results   both side by side, plus the RQ1 to RQ3 experiment results
import streamlit as st

# common also adds the project folder to the Python path, so aqp can be imported
from common import sidebar_filters
from aqp import config

st.set_page_config(page_title="AQP Taxi Dashboards", layout="wide", page_icon="🚕")

pages = st.navigation([
    st.Page("views/exact.py", title="Exact dashboard", url_path="exact", icon=":material/table_chart:", default=True),
    st.Page("views/approx.py", title="Approximate dashboard", url_path="approximate", icon=":material/speed:"),
    st.Page("views/compare.py", title="Comparison & results", url_path="comparison", icon=":material/compare_arrows:"),
])

st.session_state["filters"] = sidebar_filters()
st.sidebar.markdown("### Approximation")
st.session_state["error_limit"] = st.sidebar.select_slider(
    "Error limit (95% relative bound)", options=[0.01, 0.02, 0.03, 0.05, 0.10, 0.20],
    value=config.DEFAULT_ERROR_LIMIT, format_func=lambda v: f"±{v:.0%}", key="f_limit",
    help="The router only returns a sample answer if every group's 95% interval is within this bound.")
st.session_state["reuse_pred"] = st.sidebar.toggle(
    "Reuse predictions on refresh", value=False, key="f_reuse",
    help="The catalog never changes, so the router can cache its prediction for a query it has seen. "
         "When off, every refresh pays the full prediction cost (cold in the experiments).")
st.sidebar.button("Refresh", width="stretch")
st.sidebar.caption("COSC 5606 · Group 9 · Approximate query processing with error bounds and exact fallback")
pages.run()
