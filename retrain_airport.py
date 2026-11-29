"""
retrain_airport.py
Retrains the model using REAL airport visibility as the target.

Why:
    Our training visibility came from Visual Crossing. For Islamabad and
    Faisalabad it did not match what the airports measured (only 24 to 28%
    same risk level). So the model learned that these cities are "clear".

What changes:
    1. Target: visibility measured at the airport (METAR), capped at 10 km
       (airports report 10 km and more as 9999).
    2. visibility_prev_reading: airport visibility 5 hours before, capped
       at 10 km. This is exactly what the live system gives the model.
    Everything else stays the same: the 31 features (weather + pollution),
    the time based 80/20 split, the 5x weight for visibility below 0.5 km,
    and the XGBoost settings.

What it saves (nothing old is changed):
    data/master_dataset_airport.csv        the new training dataset
    model/xgb_model_airport.pkl            the new XGBoost model
    results/airport_model_comparison.txt   all results for the report
    results/airport_confusion_matrix.png   confusion matrix of XGBoost
    results/airport_feature_importance.png top features of XGBoost

How to run (Anaconda Prompt, takes about 5 to 10 minutes):
    cd /d "C:\\Users\\Admin\\fyp project"
    python retrain_airport.py
"""

import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import airport

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_IN = os.path.join(HERE, "data", "master_dataset_with_pollution.csv")
DATA_OUT = os.path.join(HERE, "data", "master_dataset_airport.csv")
MODEL_OUT = os.path.join(HERE, "model", "xgb_model_airport.pkl")
LAG5_MODEL = os.path.join(HERE, "model", "xgb_model_lag5.pkl")
RESULTS_DIR = os.path.join(HERE, "results")
RESULTS_TXT = os.path.join(RESULTS_DIR, "airport_model_comparison.txt")

CAP_KM = 10.0
LEAD_HOURS = 5
MATCH_MINUTES = 30
LEVELS = ["CRITICAL", "HIGH", "MODERATE", "LOW", "SAFE"]
DANGER = {"CRITICAL", "HIGH", "MODERATE"}

WINTERS = [
    (datetime(2021, 10, 31), datetime(2022, 3, 2)),
    (datetime(2022, 10, 31), datetime(2023, 3, 2)),
    (datetime(2023, 10, 31), datetime(2024, 3, 2)),
    (datetime(2024, 10, 31), datetime(2025, 3, 2)),
]

report = []


def say(text=""):
    print(text)
    report.append(text)


def classify_risk(v):
    if v < 0.5: return "CRITICAL"
    elif v < 2.0: return "HIGH"
    elif v < 5.0: return "MODERATE"
    elif v < 10.0: return "LOW"
    else: return "SAFE"


def evaluate(name, y_true, pred):
    pred = np.minimum(np.asarray(pred, dtype=float), CAP_KM)
    actual = pd.Series(y_true).apply(classify_risk)
    predicted = pd.Series(pred, index=y_true.index).apply(classify_risk)
    acc = (actual == predicted).mean()
    crit = actual == "CRITICAL"
    crit_recall = (predicted[crit] == "CRITICAL").mean() if crit.any() else float("nan")
    real_danger = actual.isin(DANGER)
    caught = (real_danger & predicted.isin(DANGER)).sum()
    false_alarms = (~real_danger & predicted.isin(DANGER)).sum()
    r2 = r2_score(y_true, pred)
    mae = mean_absolute_error(y_true, pred)
    rmse = np.sqrt(mean_squared_error(y_true, pred))
    say(f"=== {name} ===")
    say(f"R2: {r2:.4f} | MAE: {mae:.3f} km | RMSE: {rmse:.3f} km")
    say(f"Risk level correct: {acc * 100:.1f}%")
    say(f"CRITICAL recall: {crit_recall * 100:.1f}%")
    say(f"Danger hours caught (MODERATE or worse): {caught} of {real_danger.sum()} "
        f"({100 * caught / max(real_danger.sum(), 1):.1f}%)")
    say(f"False alarms: {false_alarms}")
    say()
    return {"model": name, "r2": r2, "mae": mae, "rmse": rmse, "accuracy": acc,
            "critical_recall": crit_recall, "danger_caught": caught / max(real_danger.sum(), 1),
            "false_alarms": false_alarms, "pred": pred, "actual": actual, "predicted": predicted}


# ------------------------------------------------------------
# 1. Load the existing dataset (weather + pollution features)
# ------------------------------------------------------------
df = pd.read_csv(DATA_IN)
df["datetime"] = pd.to_datetime(df["datetime"])
say(f"Rows in the old dataset: {len(df)}")

# ------------------------------------------------------------
# 2. Download airport visibility for the 4 winters
# ------------------------------------------------------------
rows = []
for start, end in WINTERS:
    print(f"Downloading airport reports {start:%b %Y} to {end:%b %Y}...")
    data = airport.download_all(start, end)
    for city, reports in data.items():
        rows += [(city, when, km) for when, km in reports]
        print(f"  {city}: {len(reports)} reports")
    time.sleep(5)  # be gentle with the free service

air = pd.DataFrame(rows, columns=["city_name", "air_time", "airport_km"])
air["datetime"] = air["air_time"].dt.round("h")
air["gap"] = (air["air_time"] - air["datetime"]).abs()
air = air[air["gap"] <= pd.Timedelta(minutes=MATCH_MINUTES)]
air = air.sort_values("gap").drop_duplicates(["city_name", "datetime"])
air = air[["city_name", "datetime", "airport_km"]]

# ------------------------------------------------------------
# 3. New target and new 5 hour lag from the airport
# ------------------------------------------------------------
df = df.merge(air, on=["city_name", "datetime"], how="inner")
lag = air.copy()
lag["datetime"] = lag["datetime"] + pd.Timedelta(hours=LEAD_HOURS)
lag = lag.rename(columns={"airport_km": "airport_km_5h_before"})
df = df.merge(lag, on=["city_name", "datetime"], how="inner")

df["visibility_visualcrossing"] = df["visibility"]
df["visibility"] = df["airport_km"].clip(upper=CAP_KM)
df["visibility_prev_reading"] = df["airport_km_5h_before"].clip(upper=CAP_KM)
df = df.drop(columns=["airport_km", "airport_km_5h_before"])
df = df.sort_values("datetime").reset_index(drop=True)
df.to_csv(DATA_OUT, index=False)

say(f"Rows with an airport reading now and 5 hours before: {len(df)}")
say("Rows per city: " + ", ".join(f"{c} {n}" for c, n in df["city_name"].value_counts().items()))
say("Risk levels in the new data: " + ", ".join(
    f"{lvl} {n}" for lvl, n in df["visibility"].apply(classify_risk).value_counts().reindex(LEVELS).fillna(0).astype(int).items()))
say()

# ------------------------------------------------------------
# 4. Same features and same time based 80/20 split
# ------------------------------------------------------------
exclude = ["visibility", "visibility_visualcrossing", "datetime", "time_gap_hours", "city_name"]
feature_cols = [c for c in df.columns if c not in exclude]
say(f"Features ({len(feature_cols)}): {', '.join(feature_cols)}")

split = int(len(df) * 0.8)
X_train, X_test = df[feature_cols].iloc[:split], df[feature_cols].iloc[split:]
y_train, y_test = df["visibility"].iloc[:split], df["visibility"].iloc[split:]
say(f"Training rows: {len(X_train)} (until {df['datetime'].iloc[split - 1]:%d %b %Y})")
say(f"Testing rows:  {len(X_test)} (from {df['datetime'].iloc[split]:%d %b %Y})")
say()

weights = np.where(y_train < 0.5, 5, 1)

# ------------------------------------------------------------
# 5. Train and compare XGBoost, Random Forest and SVM
# ------------------------------------------------------------
results = []

print("Training XGBoost...")
xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
xgb_model.fit(X_train, y_train, sample_weight=weights)
results.append(evaluate("XGBoost (airport target)", y_test, xgb_model.predict(X_test)))
joblib.dump(xgb_model, MODEL_OUT)

print("Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train, sample_weight=weights)
results.append(evaluate("Random Forest (airport target)", y_test, rf.predict(X_test)))

print("Training SVM (this can take a few minutes)...")
keep = [c for c in feature_cols if X_train[c].nunique() > 1]
tr_ok, te_ok = X_train[keep].dropna().index, X_test[keep].dropna().index
scaler = StandardScaler().fit(X_train.loc[tr_ok, keep])
svm = SVR(kernel="rbf")
svm.fit(scaler.transform(X_train.loc[tr_ok, keep]), y_train.loc[tr_ok],
        sample_weight=weights[X_train.index.isin(tr_ok)])
results.append(evaluate("SVM (airport target)", y_test.loc[te_ok],
                        svm.predict(scaler.transform(X_test.loc[te_ok, keep]))))

# The current live model (lag5, trained on Visual Crossing) on the same test rows
if os.path.exists(LAG5_MODEL):
    lag5 = joblib.load(LAG5_MODEL)
    results.append(evaluate("Current live model lag5 (Visual Crossing target)",
                            y_test, lag5.predict(X_test)))

# ------------------------------------------------------------
# 6. Summary table, per city results, per class report
# ------------------------------------------------------------
say("=== COMPARISON TABLE (same test rows, airport visibility) ===")
say(f"{'model':<50}{'R2':>8}{'MAE':>8}{'accuracy':>10}{'CRITICAL':>10}{'danger':>9}{'false al.':>11}")
for r in results:
    say(f"{r['model']:<50}{r['r2']:>8.3f}{r['mae']:>8.2f}{r['accuracy'] * 100:>9.1f}%"
        f"{r['critical_recall'] * 100:>9.1f}%{r['danger_caught'] * 100:>8.1f}%{r['false_alarms']:>11}")
say()

best = results[0]
say("=== XGBoost (airport target) by city ===")
test_cities = df["city_name"].iloc[split:]
for city in airport.AIRPORTS:
    mask = (test_cities == city).values
    if mask.any():
        a, p = best["actual"][mask], best["predicted"][mask]
        d = a.isin(DANGER)
        say(f"  {city:<11} {(a == p).mean() * 100:5.1f}% correct, "
            f"danger caught {(d & p.isin(DANGER)).sum()} of {d.sum()}")
say()
say("=== XGBoost (airport target) per risk level ===")
say(classification_report(best["actual"], best["predicted"], labels=LEVELS, zero_division=0))

# ------------------------------------------------------------
# 7. Charts for the report
# ------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(best["actual"], best["predicted"], labels=LEVELS)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5), LEVELS, rotation=30)
    ax.set_yticks(range(5), LEVELS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted risk level")
    ax.set_ylabel("Actual risk level (airport)")
    ax.set_title("XGBoost with airport visibility: confusion matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "airport_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    imp = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color="#3B82F6")
    ax.set_xlabel("Importance")
    ax.set_title("XGBoost with airport visibility: top 12 features")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "airport_feature_importance.png"), dpi=150)
    plt.close(fig)
    print("Charts saved in the results folder.")
except Exception as e:
    print(f"Charts skipped: {e}")

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(RESULTS_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print(f"\nNew model saved:   {MODEL_OUT}")
print(f"Results saved:     {RESULTS_TXT}")
print("The old models were not changed.")
