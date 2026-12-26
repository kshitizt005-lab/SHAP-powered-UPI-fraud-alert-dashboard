"""Generate synthetic UPI data, train and compare models, save the best setup."""
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix
from xgboost import XGBClassifier

def make_data(n=50000, seed=42):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "amount_ratio": r.lognormal(0, .8, n).round(2),
        "new_payee": r.binomial(1, .2, n),
        "new_device": r.binomial(1, .06, n),
        "txns_last_hour": r.poisson(1.2, n),
        "hour": r.integers(0, 24, n),
        "collect_request": r.binomial(1, .1, n),
        "payee_age_days": r.integers(1, 900, n)})
    z = (-6 + 1.3*np.log(d.amount_ratio.clip(.5)) + 1.2*d.new_payee + 1.8*d.new_device
         + .4*(d.txns_last_hour-2).clip(0) + 1.0*(d.hour < 6) + .8*d.collect_request
         + 1.6*(d.payee_age_days < 30) + 1.4*d.new_payee*d.collect_request
         + 1.2*d.new_device*(d.amount_ratio > 3))
    d["is_fraud"] = r.binomial(1, 1/(1+np.exp(-z)))
    return d

if __name__ == "__main__":
    d = make_data()
    X, y = d.drop(columns="is_fraud"), d.is_fraud
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=1)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=.25, stratify=ytr, random_state=1)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.05, subsample=.8, random_state=1)}
    print(f"Fraud rate: {y.mean():.2%}")
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pv = m.predict_proba(Xva)[:, 1]
        # threshold is chosen on validation data, never on test data
        t = max(np.arange(.05, .9, .01), key=lambda t: f1_score(yva, pv >= t))
        p = m.predict_proba(Xte)[:, 1]
        print(f"{name}: threshold={t:.2f} precision={precision_score(yte,p>=t):.3f} "
              f"recall={recall_score(yte,p>=t):.3f} F1={f1_score(yte,p>=t):.3f} "
              f"PR-AUC={average_precision_score(yte,p):.3f}")
        print(confusion_matrix(yte, p >= t))
        if name == "XGBoost":
            joblib.dump({"model": m, "threshold": float(t), "test": Xte.assign(is_fraud=yte)}, "model.joblib")
