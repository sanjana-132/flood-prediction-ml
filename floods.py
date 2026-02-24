# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ===============================
# 2. LOAD DATASETS
# ===============================
clim = pd.read_csv("camels_ind_clim.csv")
flow = pd.read_csv("camels_ind_streamflow.csv")
flood = pd.read_excel("flood_events.xlsx")

# ===============================
# 3. BASIC CLEANING
# ===============================
clim = clim.fillna(clim.mean(numeric_only=True))
flow = flow.fillna(flow.mean(numeric_only=True))

# ===============================
# 4. MERGE CLIMATE + STREAMFLOW
# ===============================
data = pd.merge(
    clim,
    flow,
    on="gauge_id",
    how="inner"
)

# ===============================
# 5. CREATE FLOOD LABEL (BASIN LEVEL)
# ===============================
# Simple proxy: basins with high extreme flow are flood-prone
threshold = data["annual_max_1day"].quantile(0.75)
data["flood_label"] = (data["annual_max_1day"] > threshold).astype(int)

# ===============================
# 6. FEATURE SELECTION
# ===============================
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

# ===============================
# 7. TRAIN–TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ===============================
# 8. SCALE FEATURES
# ===============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# 9. TRAIN MODEL
# ===============================
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train, y_train)

# ===============================
# 10. EVALUATION
# ===============================
y_pred = rf.predict(X_test)

print("\nMODEL PERFORMANCE")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))

# ===============================
# 11. FEATURE IMPORTANCE
# ===============================
importance = pd.Series(
    rf.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance)


