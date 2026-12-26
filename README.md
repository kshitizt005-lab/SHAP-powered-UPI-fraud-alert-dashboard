# Explainable UPI fraud detection using XGBoost and SHAP

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Report outline
1. Problem: fraud alerts need reasons an analyst can check.
2. Data: 50,000 synthetic transactions, 7 features. Labels come from rules we wrote, plus randomness.
3. Method: 60/20/20 train, validation and test split; logistic regression baseline against XGBoost; threshold chosen by F1 on validation.
4. Results: copy the output of train.py (precision, recall, F1, PR-AUC, confusion matrix).
5. Explainability: SHAP waterfall (one alert) and summary plot (whole model).
6. Limitations: synthetic data, so results say nothing about real-world accuracy. SHAP explains the model, not the cause of fraud.
7. Future work: real or public data, time-based split, analyst feedback.
