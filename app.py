"""Streamlit app: predict 30-day readmission for one patient and explain it with LIME and SHAP.

Owner: C. Loads saved artifacts only; never trains. Run:  streamlit run app.py
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.explain import LIMITATIONS, Explainer, plain_language
from src.features import feature_specs, load_schema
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
schema = load_schema()
specs = feature_specs()
LABELS = {f["name"]: f.get("label", f["name"]) for f in specs}
meta = explainer.art.metadata


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def contribution_chart(values: dict, raw: pd.Series, title: str, x_title: str) -> alt.Chart:
    top = sorted(values, key=lambda f: abs(values[f]), reverse=True)[:TOP_N]
    df = pd.DataFrame({
        "feature": [f"{LABELS[f]} = {raw[f]}" for f in top],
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


def input_form() -> dict | None:
    """Form built from schema.json. Returns the entered values, or None until submitted."""
    with st.form("patient"):
        st.subheader("Patient details")
        values = {}
        cols = st.columns(3)
        for i, spec in enumerate(specs):
            with cols[i % 3]:
                if spec["type"] == "categorical":
                    values[spec["name"]] = st.selectbox(
                        spec["label"], spec["categories"],
                        index=spec["categories"].index(spec["default"]), help=spec.get("help"))
                else:
                    values[spec["name"]] = st.number_input(
                        f"{spec['label']} ({spec['min']}-{spec['max']})", value=spec["default"],
                        step=1, help=spec.get("help"))   # range checked by validate_row
        submitted = st.form_submit_button("Predict and explain", type="primary")
    return values if submitted else None


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("30-day hospital readmission: prediction and explanation")
st.caption("Introduction to Machine Learning, Project 2. Diabetes 130-US Hospitals dataset (UCI). "
           "For coursework only, not for medical use.")
if "STAND-IN" in meta.get("trained_on", ""):
    st.warning(f"Development build: {meta['trained_on']}. Predictions are not meaningful yet.")

with st.sidebar:
    st.header("Model")
    st.write(f"**Type:** {meta.get('model_class', '?')}")
    st.write(f"**Trained on:** {meta.get('trained_on', '?')}")
    for k, v in meta.get("test_metrics", {}).items():
        st.write(f"**Test {k}:** {v}")
    st.write(f"**Decision threshold:** {explainer.art.threshold:.2f}")
    seed = st.number_input("LIME random seed", value=0, min_value=0, step=1,
                           help="LIME is random; change the seed to see how stable it is.")

values = input_form()
if values is None:
    st.info("Fill in the patient details and press **Predict and explain**.")
    st.stop()

row, errors = validate_row(values)
if errors:
    st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
    st.stop()

with st.spinner("Explaining the prediction..."):
    res = explainer.explain(row, seed=int(seed))
raw = row.iloc[0]
lime_r, shap_r, agree = res["lime"], res["shap"], res["agreement"]
pos, neg = schema["target"]["positive_label"], schema["target"]["negative_label"]

# 1. Prediction --------------------------------------------------------------
st.header("Prediction")
st.markdown(f"#### Predicted outcome: **{pos if res['predicted_class'] else neg}**")
c1, c2 = st.columns(2)
c1.metric("Probability: readmitted within 30 days", f"{res['proba']:.1%}")
c2.metric("Probability: not readmitted within 30 days", f"{1 - res['proba']:.1%}")
st.caption(f"Predicted class uses a decision threshold of {res['threshold']:.2f} on the first probability.")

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
    "LIME top feature": [LABELS[f] for f in agree["lime_top"]],
    "SHAP top feature": [LABELS[f] for f in agree["shap_top"]],
}).set_index("Rank"))
if agree["shared"]:
    st.write("Shared features and direction: " + "; ".join(
        f"{LABELS[f]} ({'same direction' if ok else 'opposite directions'})"
        for f, ok in agree["direction_matches"].items()))

with st.expander("Full numbers (all features)"):
    st.dataframe(pd.DataFrame({
        "Feature": [LABELS[f] for f in lime_r["weights"]],
        "Value": [raw[f] for f in lime_r["weights"]],
        "LIME rule": [lime_r["rules"][f] for f in lime_r["weights"]],
        "LIME weight": list(lime_r["weights"].values()),
        "SHAP value": [shap_r["values"][f] for f in lime_r["weights"]],
    }), hide_index=True, use_container_width=True)
