"""Streamlit app: predict 30-day readmission for one patient and explain it with LIME and SHAP.

Owner: C. Loads saved artifacts only; never trains. Run:  streamlit run app.py
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.explain import (LIME_KERNEL_WIDTH, LIME_NUM_FEATURES, LIME_NUM_SAMPLES, LIME_SEED,
                         LIMITATIONS, Explainer, plain_language)
from src.labels import FEATURE_HELP, feature_label, value_label
from src.model_io import load_artifacts
from src.validate import validate_row

RAISES, LOWERS = "#d6453d", "#257de0"   # diverging pair: red = raises risk, blue = lowers risk
TOP_N = 10                              # features shown per chart

st.set_page_config(page_title="Readmission risk explainer", layout="wide")


# ----------------------------------------------------------------------------
# Load once per server process (no retraining on requests)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model and explainers...")
def get_explainer() -> Explainer:
    return Explainer(load_artifacts())


explainer = get_explainer()
meta = explainer.art.metadata          # schema.json + experiments/test_results.json
specs = meta["features"]
CATEGORY = {f["name"] for f in specs if f["type"] == "category"}
POS, NEG = "Readmitted within 30 days", "Not readmitted within 30 days"


def shown(feature: str, value) -> str:
    return value_label(feature, value) if feature in CATEGORY else str(value)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def contribution_chart(values: dict, raw: pd.Series, title: str, x_title: str) -> alt.Chart:
    top = sorted(values, key=lambda f: abs(values[f]), reverse=True)[:TOP_N]
    df = pd.DataFrame({
        "feature": [f"{feature_label(f)} = {shown(f, raw[f])}" for f in top],
        "value": [values[f] for f in top],
    })
    df["effect"] = df["value"].map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
    return (
        alt.Chart(df, title=title)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            x=alt.X("value:Q", title=x_title, axis=alt.Axis(format="+.3f", grid=True)),
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            color=alt.Color("effect:N", title=None,
                            scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RAISES, LOWERS]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("feature:N", title="Feature"),
                     alt.Tooltip("value:Q", title="Contribution", format="+.4f"),
                     alt.Tooltip("effect:N", title="Effect")],
        )
        .properties(height=alt.Step(30))
    )


def option_order(spec: dict) -> list[str]:
    """ID codes sorted numerically; everything else in schema order."""
    allowed = list(spec["allowed"])
    if spec["name"].endswith("_id"):
        allowed.sort(key=lambda v: int(v) if v.isdigit() else 10**6)
    return allowed


def input_form() -> dict | None:
    """Form built from schema.json. Returns the entered values, or None until submitted."""
    with st.form("patient"):
        st.subheader("Patient details")
        values = {}
        cols = st.columns(3)
        for i, spec in enumerate(specs):
            name = spec["name"]
            with cols[i % 3]:
                if spec["type"] == "category":
                    options = option_order(spec)
                    values[name] = st.selectbox(
                        feature_label(name), options, index=options.index(str(spec["default"])),
                        format_func=lambda v, n=name: value_label(n, v), help=FEATURE_HELP.get(name))
                else:
                    values[name] = st.number_input(
                        f"{feature_label(name)} ({spec['min']}-{spec['max']})", value=int(spec["default"]),
                        step=1, help=FEATURE_HELP.get(name))   # range checked by validate_row
        submitted = st.form_submit_button("Predict and explain", type="primary")
    return values if submitted else None


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("30-day hospital readmission: prediction and explanation")
st.caption("Introduction to Machine Learning, Project 2. Diabetes 130-US Hospitals dataset (UCI). "
           "For coursework only, not for medical use.")
tr = meta.get("test_results", {})
with st.sidebar:
    st.header("Model")
    st.write(f"**Type:** {meta.get('model', '?')} (tuned)")
    if tr:
        st.write(f"**Test ROC-AUC:** {tr['test_roc_auc']:.4f}")
        st.write(f"**Test PR-AUC:** {tr['test_pr_auc']:.4f}")
        st.write(f"**Test recall / precision:** {tr['test_recall']:.3f} / {tr['test_precision']:.3f}")
    st.write(f"**Decision threshold:** {explainer.threshold:.4f}")
    st.caption("The threshold was chosen on out-of-fold training predictions. Readmission is rare "
               "(about 9% of patients), so the threshold is far below 0.5.")
    st.header("Explanation settings")
    st.write(f"LIME: seed {LIME_SEED}, kernel width {LIME_KERNEL_WIDTH}, "
             f"{LIME_NUM_FEATURES} features, {LIME_NUM_SAMPLES:,} samples")
    st.write("SHAP: TreeExplainer, probability output, 100-row training background")

values = input_form()
if values is None:
    st.info("Fill in the patient details and press **Predict and explain**.")
    st.stop()

row, errors = validate_row(values)
if errors:
    st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
    st.stop()

with st.spinner("Explaining the prediction..."):
    res = explainer.explain(row)
raw = row.iloc[0]
lime_r, shap_r, agree = res["lime"], res["shap"], res["agreement"]

# 1. Prediction --------------------------------------------------------------
st.header("Prediction")
st.markdown(f"#### Predicted outcome: **{POS if res['predicted_class'] else NEG}**")
c1, c2 = st.columns(2)
c1.metric("Probability: readmitted within 30 days", f"{res['proba']:.1%}")
c2.metric("Probability: not readmitted within 30 days", f"{1 - res['proba']:.1%}")
st.caption(f"The predicted outcome is 'readmitted' when the first probability is at least "
           f"{res['threshold']:.2%} (the model's decision threshold).")

# 2. Plain language ------------------------------------------------------------
st.header("What this means")
st.markdown(plain_language(res, row))
with st.expander("Limitations of these explanations"):
    st.write(LIMITATIONS)

# 3. Local explanations ------------------------------------------------------
st.header("Why the model predicted this")
st.caption(f"Both methods explain the same output: the {shap_r['scale']}.")
left, right = st.columns(2)
with left:
    st.altair_chart(contribution_chart(lime_r["weights"], raw, "LIME: local surrogate weights",
                                       "Weight (change in probability)"), use_container_width=True)
    st.subheader("LIME diagnostics")
    st.table(pd.DataFrame({
        "Diagnostic": ["Local fidelity (weighted R²)", "Black-box model prediction", "LIME surrogate prediction"],
        "Value": [f"{lime_r['fidelity_r2']:.3f}", f"{lime_r['model_pred']:.3f}", f"{lime_r['local_pred']:.3f}"],
    }).set_index("Diagnostic"))
    st.caption("Fidelity: how well LIME's simple model copies the real model near this patient (1 = perfect). "
               "Both predictions are probabilities of readmission within 30 days.")
with right:
    st.altair_chart(contribution_chart(shap_r["values"], raw, "SHAP: feature contributions",
                                       "SHAP value (change in probability)"), use_container_width=True)
    st.subheader("SHAP diagnostics")
    st.table(pd.DataFrame({
        "Diagnostic": ["Baseline (expected value)", "Reconstructed output (baseline + sum of SHAP values)",
                       "Model's actual output", "Absolute reconstruction error"],
        "Value": [f"{shap_r['base_value']:.3f}", f"{shap_r['reconstructed']:.3f}",
                  f"{shap_r['model_output']:.3f}", f"{shap_r['abs_error']:.2e}"],
    }).set_index("Diagnostic"))
    st.caption(f"Output scale: {shap_r['scale']}. The error should be close to 0.")

# 4. Agreement -----------------------------------------------------------------
st.header("Do LIME and SHAP agree?")
a1, a2 = st.columns(2)
a1.metric("Top-3 feature agreement", f"{agree['topk_agreement']:.2f}",
          help="Features in both top-3 lists, divided by 3.")
a2.metric("Directional agreement (shared features)",
          "n/a" if agree["directional_agreement"] is None else f"{agree['directional_agreement']:.2f}",
          help="Of the shared top features, the share where both methods push the risk the same way.")
st.table(pd.DataFrame({
    "Rank": [1, 2, 3],
    "LIME top feature": [feature_label(f) for f in agree["lime_top"]],
    "SHAP top feature": [feature_label(f) for f in agree["shap_top"]],
}).set_index("Rank"))
if agree["shared"]:
    st.write("Shared features and direction: " + "; ".join(
        f"{feature_label(f)} ({'same direction' if ok else 'opposite directions'})"
        for f, ok in agree["direction_matches"].items()))

with st.expander("Full numbers (all features)"):
    st.dataframe(pd.DataFrame({
        "Feature": [feature_label(f) for f in lime_r["weights"]],
        "Value": [shown(f, raw[f]) for f in lime_r["weights"]],
        "LIME rule": [lime_r["rules"][f] for f in lime_r["weights"]],
        "LIME weight": list(lime_r["weights"].values()),
        "SHAP value": [shap_r["values"][f] for f in lime_r["weights"]],
    }), hide_index=True, use_container_width=True)
