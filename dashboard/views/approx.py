# Page 2: approximate dashboard
# Every panel goes through the router, which answers from the cheapest trustworthy sample
# (with 95% error bounds) or falls back to the exact table and says why
import pandas as pd
import streamlit as st

from aqp import config
from common import build_panels, page_header, render_dashboard, router

page_header("Approximate dashboard",
            f"Panels answered by the router: samples with 95% error bounds, exact fallback when a sample "
            f"cannot be trusted (limit ±{st.session_state['error_limit']:.0%})")
f = st.session_state["filters"]
r = router(st.session_state["error_limit"], st.session_state["reuse_pred"])
panels = build_panels(f)
with st.spinner("Routing queries"):
    results = {p.key: r.run(p.spec, st.session_state["error_limit"]) for p in panels}
render_dashboard(panels, results, approx_page=True)

st.markdown("#### Router log")
st.caption("Every decision is logged with the rule that produced it and the reason.")
log = pd.DataFrame([{
    "Panel": p.title, "Answered by": config.SAMPLE_LABELS[results[p.key].route], "Rule": results[p.key].rule,
    "Predict ms": results[p.key].predict_ms, "Execute ms": results[p.key].exec_ms,
    "Total ms": results[p.key].total_ms,
    "Max ± (95%)": f"{results[p.key].max_rel_bound:.2%}" if results[p.key].approximate else "exact",
    "Reason": results[p.key].reason} for p in panels])
st.dataframe(log, hide_index=True, width="stretch")
with st.expander("Step by step attempts (prediction, run and verify, escalate)"):
    for p in panels:
        att = results[p.key].attempts
        if not att:
            st.markdown(f"**{p.title}** · {results[p.key].rule}: {results[p.key].reason}")
            continue
        st.markdown(f"**{p.title}**")
        a = pd.DataFrame(att)
        a["sample"] = a["sample"].map(config.SAMPLE_LABELS)
        st.dataframe(a.drop(columns=[c for c in ("source",) if c in a]), hide_index=True,
                     width="stretch")
