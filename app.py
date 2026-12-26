import joblib, shap, pandas as pd, streamlit as st, matplotlib.pyplot as plt

st.set_page_config(page_title="UPI Fraud Alerts", layout="wide")

@st.cache_resource
def load():
    b = joblib.load("model.joblib")
    return b, shap.TreeExplainer(b["model"])

b, explainer = load()
model, test = b["model"], b["test"]
cols = list(test.columns[:-1])

st.title("UPI fraud alert dashboard")
st.caption("Trained and tested on synthetic data. A learning project, not a real fraud system.")
t = st.sidebar.slider("Alert threshold", .05, .95, round(b["threshold"], 2), .01)

scored = test.assign(risk=model.predict_proba(test[cols])[:, 1])
alerts = scored[scored.risk >= t].sort_values("risk", ascending=False)
a, c, e = st.columns(3)
a.metric("Alerts", len(alerts))
c.metric("Precision", f"{alerts.is_fraud.mean():.0%}" if len(alerts) else "n/a")
e.metric("Recall", f"{alerts.is_fraud.sum()/scored.is_fraud.sum():.0%}")

one, two = st.tabs(["Alerts", "Model overview"])
with one:
    if alerts.empty:
        st.info("No alerts. Lower the threshold.")
    else:
        st.dataframe(alerts.drop(columns="is_fraud"), height=250)
        i = st.selectbox("Explain transaction", alerts.index)
        st.subheader(f"Fraud risk: {scored.risk[i]:.0%}")
        sv = explainer(scored.loc[[i], cols])
        shap.plots.waterfall(sv[0], show=False)
        st.pyplot(plt.gcf()); plt.close()
        st.caption("Values are in log-odds. Red raises risk, blue lowers it.")
with two:
    sample = test[cols].sample(1000, random_state=0)
    shap.summary_plot(explainer(sample), sample, show=False)
    st.pyplot(plt.gcf()); plt.close()
