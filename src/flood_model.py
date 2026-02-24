# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)

from xgboost import XGBClassifier


# 2. LOAD DATASETS

clim = pd.read_csv("camels_ind_clim.csv")
flow = pd.read_csv("camels_ind_streamflow.csv")


# 3. CLEAN DATA

clim = clim.fillna(clim.mean(numeric_only=True))
flow = flow.fillna(flow.mean(numeric_only=True))


# 4. MERGE DATASETS (STATIC FEATURES)

data = pd.merge(clim, flow, on="gauge_id", how="inner")


# 5. CREATE FLOOD LABEL (BASIN LEVEL)

threshold = data["annual_max_1day"].quantile(0.75)
data["flood_label"] = (data["annual_max_1day"] > threshold).astype(int)


# 6. SELECT FEATURES

features = [
    "p_mean",
    "p_max",
    "p_annual_variability",
    "tmin_mean",
    "tmax_mean",
    "pet_mean",
    "aridity_p_pet",
    "sm_lvl1_mean",
    "sm_lvl2_mean",
    "q_mean",
    "q_cv",
    "runoff_ratio",
    "bfi"
]

X = data[features]
y = data["flood_label"]


# 7. TRAIN–TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

X_test_index = X_test.index


# 8. FEATURE SCALING

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 9. RANDOM FOREST MODEL

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print("\n RANDOM FOREST PERFORMANCE ")
print("Accuracy :", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall   :", recall_score(y_test, y_pred_rf))
print("F1-score :", f1_score(y_test, y_pred_rf))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_rf))


# 10. SHOW FLOOD PREDICTIONS — RF

results_rf = pd.DataFrame({
    "gauge_id": data.loc[X_test_index, "gauge_id"].values,
    "flood_prediction": y_pred_rf,
    "flood_probability": y_prob_rf
})

print("\nSAMPLE FLOOD PREDICTIONS (Random Forest)")
print(results_rf.head(10))


# 11. XGBOOST MODEL

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    eval_metric="logloss",
    random_state=42
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)
y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

print("\n XGBOOST PERFORMANCE ")
print("Accuracy :", accuracy_score(y_test, y_pred_xgb))
print("Precision:", precision_score(y_test, y_pred_xgb))
print("Recall   :", recall_score(y_test, y_pred_xgb))
print("F1-score :", f1_score(y_test, y_pred_xgb))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_xgb))


# 12. SHOW FLOOD PREDICTIONS — BOTH MODELS

results_both = pd.DataFrame({
    "gauge_id": data.loc[X_test_index, "gauge_id"].values,
    "RF_prediction": y_pred_rf,
    "RF_probability": y_prob_rf,
    "XGB_prediction": y_pred_xgb,
    "XGB_probability": y_prob_xgb
})

print("\n SAMPLE FLOOD PREDICTIONS (Both Models)")
print(results_both.head(10))


# 13. ROC CURVE (RF vs XGBOOST)

fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)

plt.figure(figsize=(7, 6))
plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.plot(fpr_xgb, tpr_xgb, label="XGBoost")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Flood Susceptibility Models")
plt.legend()
plt.show()
# 14. BAR GRAPH — MODEL PERFORMANCE COMPARISON

metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

rf_scores = [
    accuracy_score(y_test, y_pred_rf),
    precision_score(y_test, y_pred_rf),
    recall_score(y_test, y_pred_rf),
    f1_score(y_test, y_pred_rf),
    roc_auc_score(y_test, y_prob_rf)
]

xgb_scores = [
    accuracy_score(y_test, y_pred_xgb),
    precision_score(y_test, y_pred_xgb),
    recall_score(y_test, y_pred_xgb),
    f1_score(y_test, y_pred_xgb),
    roc_auc_score(y_test, y_prob_xgb)
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(8, 6))
plt.bar(x - width/2, rf_scores, width, label="Random Forest")
plt.bar(x + width/2, xgb_scores, width, label="XGBoost")

plt.xticks(x, metrics)
plt.ylabel("Score")
plt.title("Model Performance Comparison")
plt.legend()
plt.show()