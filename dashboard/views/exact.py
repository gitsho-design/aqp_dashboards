# Page 1: exact dashboard, every panel runs its exact SQL on the full trips table
import streamlit as st

from common import build_panels, page_header, render_dashboard, router, run_exact

page_header("Exact dashboard", "Every panel runs its exact SQL on the full trips table")
f = st.session_state["filters"]
r = router(st.session_state["error_limit"], st.session_state["reuse_pred"])
panels = build_panels(f)
with st.spinner("Running exact queries"):
    results = {p.key: run_exact(r, p.spec) for p in panels}
render_dashboard(panels, results, approx_page=False)

with st.expander("SQL executed by this page"):
    for p in panels:
        st.markdown(f"**{p.title}** · {results[p.key].total_ms:.1f} ms")
        st.code(results[p.key].sql, language="sql")
