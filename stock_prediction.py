# ============================================================
# STOCK MARKET PREDICTION PROJECT
# ============================================================
# Main Dataset : AAPL historical stock data
# Secondary    : Historical Stocks/ETFs dataset for validation
#
# Project Flow:
# 1. Load AAPL data
# 2. Data understanding and EDA
# 3. Feature engineering
# 4. Create next-day target
# 5. Create 5-day target
# 6. Time-based train/validation/test split
# 7. Baseline model
# 8. Logistic Regression
# 9. Random Forest
# 10. Model evaluation
# 11. Threshold tuning
# 12. Final 5-day model
# 13. Secondary dataset generalization test
# 14. Final project summary
# ============================================================


import os
import glob
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)
warnings.filterwarnings("ignore")


# ============================================================
# 1. SETTINGS
# ============================================================

RANDOM_STATE = 42

MAIN_DATA_PATH = "data/AAPL.csv"

# Secondary dataset folders
SECONDARY_STOCKS_PATH = "data/Stocks"
SECONDARY_ETFS_PATH = "data/ETFs"

# Number of secondary stocks to evaluate
MAX_SECONDARY_STOCKS = 10


# ============================================================
# 2. LOAD MAIN DATASET
# ============================================================

print("\n" + "=" * 70)
print("1. LOADING MAIN DATASET")
print("=" * 70)

if not os.path.exists(MAIN_DATA_PATH):
    raise FileNotFoundError(
        f"\nCould not find {MAIN_DATA_PATH}\n"
        f"Make sure AAPL.csv is inside the data folder."
    )

df = pd.read_csv(MAIN_DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])

df = (
    df
    .sort_values("Date")
    .reset_index(drop=True)
)

print("\nDataset Shape:")
print(df.shape)


# ============================================================
# 3. BASIC DATA INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("2. DATASET INFORMATION")
print("=" * 70)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDate Range:")
print("Start Date:", df["Date"].min())
print("End Date:", df["Date"].max())

print("\nLast 5 Rows:")
print(df.tail())


# ============================================================
# 4. HISTORICAL CLOSING PRICE
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Close"]
)

plt.title("AAPL Historical Closing Price")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.grid(True)

plt.tight_layout()
plt.savefig("historical_closing_price.png")
plt.close()


# ============================================================
# 5. DAILY RETURNS
# ============================================================

df["Daily_Return"] = df["Close"].pct_change()

print("\n" + "=" * 70)
print("3. DAILY RETURN ANALYSIS")
print("=" * 70)

print("\nDaily Return Statistics:")
print(df["Daily_Return"].describe())


plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Daily_Return"]
)

plt.axhline(
    0,
    linewidth=1
)

plt.title("AAPL Daily Returns")
plt.xlabel("Date")
plt.ylabel("Daily Return")
plt.grid(True)

plt.tight_layout()
plt.savefig("daily_returns.png")
plt.close()


# ============================================================
# 6. TRADING VOLUME
# ============================================================

print("\n" + "=" * 70)
print("4. TRADING VOLUME ANALYSIS")
print("=" * 70)

print("\nTrading Volume Statistics:")
print(df["Volume"].describe())


plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Volume"]
)

plt.title("AAPL Trading Volume Over Time")
plt.xlabel("Date")
plt.ylabel("Trading Volume")
plt.grid(True)

plt.tight_layout()
plt.savefig("trading_volume.png")
plt.close()


# ============================================================
# 7. EXTREME DAILY RETURNS
# ============================================================

print("\n" + "=" * 70)
print("5. EXTREME DAILY RETURNS")
print("=" * 70)

print("\nTop 5 Positive Daily Returns:")

print(
    df.nlargest(
        5,
        "Daily_Return"
    )[
        [
            "Date",
            "Close",
            "Daily_Return"
        ]
    ]
)


print("\nTop 5 Negative Daily Returns:")

print(
    df.nsmallest(
        5,
        "Daily_Return"
    )[
        [
            "Date",
            "Close",
            "Daily_Return"
        ]
    ]
)


# ============================================================
# 8. INSPECT LARGEST NEGATIVE RETURN
# ============================================================

extreme_index = df["Daily_Return"].idxmin()

print("\n" + "=" * 70)
print("6. DATA AROUND LARGEST NEGATIVE RETURN")
print("=" * 70)

start_index = max(
    0,
    extreme_index - 3
)

end_index = min(
    len(df) - 1,
    extreme_index + 3
)

print(
    df.loc[
        start_index:end_index,
        [
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume",
            "Daily_Return"
        ]
    ]
)


# ============================================================
# 9. FIVE-DAY TARGET
# ============================================================

print("\n" + "=" * 70)
print("9. FIVE-DAY TARGET")
print("=" * 70)

# ------------------------------------------------------------
# Future five-day return
# ------------------------------------------------------------

df["Future_Return_5D"] = (
    df["Close"].shift(-5) / df["Close"] - 1
)

# ------------------------------------------------------------
# Original five-day target
#
# 1 = price goes UP after 5 trading days
# 0 = price goes DOWN after 5 trading days
# ------------------------------------------------------------

df["Target_5D"] = np.where(
    df["Future_Return_5D"] > 0,
    1,
    0
)

# Last five rows do not have a future five-day value
df.loc[
    df["Future_Return_5D"].isna(),
    "Target_5D"
] = np.nan

print("\nFive-Day Target Preview:")

print(
    df[
        [
            "Date",
            "Close",
            "Future_Return_5D",
            "Target_5D"
        ]
    ].tail(10)
)

print("\nFive-Day Target Distribution:")

print(
    df["Target_5D"]
    .value_counts(dropna=True)
    .sort_index()
)

# ============================================================
# EXPERIMENTAL FIVE-DAY TARGET
# MEANINGFUL UP / DOWN MOVEMENT
# ============================================================

# 1  = meaningful upward movement (+1% or more)
# 0  = meaningful downward movement (-1% or less)
# NaN = movement between -1% and +1%

df["Target_5D_Meaningful"] = np.where(
    df["Future_Return_5D"] >= 0.01,
    1,
    np.where(
        df["Future_Return_5D"] <= -0.01,
        0,
        np.nan
    )
)

print("\nExperimental Five-Day Target Distribution:")

print(
    df["Target_5D_Meaningful"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nExperimental Five-Day Target Preview:")

print(
    df[
        [
            "Date",
            "Close",
            "Future_Return_5D",
            "Target_5D_Meaningful"
        ]
    ].tail(10)
)
# ============================================================
# 10. RSI
# ============================================================

delta = df["Close"].diff()

gain = delta.clip(
    lower=0
)

loss = -delta.clip(
    upper=0
)

average_gain = (
    gain
    .rolling(window=14)
    .mean()
)

average_loss = (
    loss
    .rolling(window=14)
    .mean()
)

relative_strength = (
    average_gain /
    average_loss
)

df["RSI_14"] = (
    100 -
    (
        100 /
        (1 + relative_strength)
    )
)


# ============================================================
# 11. ADDITIONAL TIME-SERIES FEATURES
# ============================================================

# Previous trading-day return
df["Return_Lag_1"] = (
    df["Daily_Return"]
    .shift(1)
)

# Return from two trading days ago
df["Return_Lag_2"] = (
    df["Daily_Return"]
    .shift(2)
)

# Return from five trading days ago
df["Return_Lag_5"] = (
    df["Daily_Return"]
    .shift(5)
)

# Recent cumulative returns
df["Return_5D"] = (
    df["Close"]
    .pct_change(5)
)

df["Return_10D"] = (
    df["Close"]
    .pct_change(10)
)
# ------------------------------------------------------------
# Rolling volatility
# ------------------------------------------------------------

df["Volatility_20"] = (
    df["Daily_Return"]
    .rolling(window=20)
    .std()
)

# ------------------------------------------------------------
# Volume change
# ------------------------------------------------------------

df["Volume_Change"] = (
    df["Volume"]
    .pct_change()
)
# Price relative to moving averages
df["SMA_10"] = (
    df["Close"]
    .rolling(window=10)
    .mean()
)

df["SMA_20"] = (
    df["Close"]
    .rolling(window=20)
    .mean()
)

df["SMA_50"] = (
    df["Close"]
    .rolling(window=50)
    .mean()
)
# ------------------------------------------------------------
# Price relative to moving averages
# ------------------------------------------------------------

df["Price_SMA10_Ratio"] = (
    df["Close"] / df["SMA_10"]
)

df["Price_SMA20_Ratio"] = (
    df["Close"] / df["SMA_20"]
)

df["Price_SMA50_Ratio"] = (
    df["Close"] / df["SMA_50"]
)

print("\nFeature Engineering Preview:")

print(
    df[
        [
            "Date",
            "Close",
            "Daily_Return",
            "SMA_10",
            "SMA_20",
            "SMA_50",
            "Volatility_20",
            "Volume_Change",
            "RSI_14"
        ]
    ].tail(10)
)


# ============================================================
# 12. FEATURE LIST
# ============================================================

features = [
    "Daily_Return",
    "Volatility_20",
    "Volume_Change",
    "RSI_14",
    "Return_Lag_1",
    "Return_Lag_2",
    "Return_Lag_5",
    "Return_5D",
    "Return_10D",
    "Price_SMA10_Ratio",
    "Price_SMA20_Ratio",
    "Price_SMA50_Ratio"
]


# ============================================================
# 13. NEXT-DAY TARGET
# ============================================================

df["Next_Close"] = (
    df["Close"]
    .shift(-1)
)

df["Target"] = np.where(
    df["Next_Close"].notna(),
    (
        df["Next_Close"] >
        df["Close"]
    ).astype(int),
    np.nan
)


print("\n" + "=" * 70)
print("8. NEXT-DAY TARGET")
print("=" * 70)

print(
    df[
        [
            "Date",
            "Close",
            "Next_Close",
            "Target"
        ]
    ].tail(10)
)

print("\nTarget Distribution:")
print(
    df["Target"]
    .value_counts(dropna=True)
)


# ============================================================
# 14. FIVE-DAY FUTURE TARGET
# ============================================================

df["Future_5D_Close"] = (
    df["Close"]
    .shift(-5)
)

df["Future_5D_Return"] = (
    df["Future_5D_Close"] /
    df["Close"]
) - 1

df["Target_5D"] = np.where(
    df["Future_5D_Close"].notna(),
    (
        df["Future_5D_Return"] >
        0
    ).astype(int),
    np.nan
)


print("\n" + "=" * 70)
print("9. FIVE-DAY TARGET")
print("=" * 70)

print(
    df[
        [
            "Date",
            "Close",
            "Future_5D_Close",
            "Future_5D_Return",
            "Target_5D"
        ]
    ].tail(10)
)

print("\nFive-Day Target Distribution:")
print(
    df["Target_5D"]
    .value_counts(dropna=True)
)


# ============================================================
# 15. PREPARE NEXT-DAY ML DATASET
# ============================================================

next_day_df = (
    df[
        features +
        ["Target"]
    ]
    .dropna()
    .reset_index(drop=True)
)

print("\n" + "=" * 70)
print("10. NEXT-DAY ML DATASET")
print("=" * 70)

print("\nShape:")
print(next_day_df.shape)

print("\nMissing Values:")
print(next_day_df.isnull().sum())

print("\nTarget Distribution:")
print(
    next_day_df["Target"]
    .value_counts()
)


# ============================================================
# 16. NEXT-DAY TIME-BASED SPLIT
# ============================================================

X = next_day_df[features]

y = (
    next_day_df["Target"]
    .astype(int)
)

split_index = int(
    len(next_day_df) * 0.80
)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


print("\n" + "=" * 70)
print("11. NEXT-DAY TIME-BASED SPLIT")
print("=" * 70)

print("\nTraining Shape:")
print(X_train.shape)

print("Testing Shape:")
print(X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


# ============================================================
# 17. NEXT-DAY SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


# ============================================================
# 18. NEXT-DAY BASELINE
# ============================================================

baseline_predictions = np.ones(
    len(y_test),
    dtype=int
)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

print("\n" + "=" * 70)
print("12. NEXT-DAY BASELINE")
print("=" * 70)

print("Strategy: Always predict UP")

print(
    f"Accuracy: {baseline_accuracy:.4f}"
)


# ============================================================
# 19. NEXT-DAY LOGISTIC REGRESSION
# ============================================================

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=RANDOM_STATE
)

logistic_model.fit(
    X_train_scaled,
    y_train
)

y_pred_logistic = (
    logistic_model
    .predict(X_test_scaled)
)

logistic_probabilities = (
    logistic_model
    .predict_proba(X_test_scaled)[:, 1]
)


logistic_accuracy = accuracy_score(
    y_test,
    y_pred_logistic
)

logistic_precision = precision_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

logistic_recall = recall_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

logistic_f1 = f1_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

logistic_auc = roc_auc_score(
    y_test,
    logistic_probabilities
)


print("\n" + "=" * 70)
print("13. NEXT-DAY LOGISTIC REGRESSION")
print("=" * 70)

print(
    f"Accuracy : {logistic_accuracy:.4f}"
)

print(
    f"Precision: {logistic_precision:.4f}"
)

print(
    f"Recall   : {logistic_recall:.4f}"
)

print(
    f"F1 Score : {logistic_f1:.4f}"
)

print(
    f"ROC-AUC  : {logistic_auc:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred_logistic,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred_logistic
    )
)

print("\nPrediction Distribution:")

print(
    pd.Series(
        y_pred_logistic
    ).value_counts()
)


# ============================================================
# 20. NEXT-DAY RANDOM FOREST
# ============================================================

random_forest = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

random_forest.fit(
    X_train,
    y_train
)

y_pred_rf = (
    random_forest
    .predict(X_test)
)

rf_probabilities = (
    random_forest
    .predict_proba(X_test)[:, 1]
)


rf_accuracy = accuracy_score(
    y_test,
    y_pred_rf
)

rf_precision = precision_score(
    y_test,
    y_pred_rf,
    zero_division=0
)

rf_recall = recall_score(
    y_test,
    y_pred_rf,
    zero_division=0
)

rf_f1 = f1_score(
    y_test,
    y_pred_rf,
    zero_division=0
)

rf_auc = roc_auc_score(
    y_test,
    rf_probabilities
)


print("\n" + "=" * 70)
print("14. NEXT-DAY RANDOM FOREST")
print("=" * 70)

print(
    f"Accuracy : {rf_accuracy:.4f}"
)

print(
    f"Precision: {rf_precision:.4f}"
)

print(
    f"Recall   : {rf_recall:.4f}"
)

print(
    f"F1 Score : {rf_f1:.4f}"
)

print(
    f"ROC-AUC  : {rf_auc:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred_rf,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred_rf
    )
)

print("\nPrediction Distribution:")

print(
    pd.Series(
        y_pred_rf
    ).value_counts()
)


# ============================================================
# 21. NEXT-DAY FEATURE IMPORTANCE
# ============================================================

feature_importance_next_day = pd.DataFrame({
    "Feature": features,
    "Importance":
        random_forest.feature_importances_
})

feature_importance_next_day = (
    feature_importance_next_day
    .sort_values(
        by="Importance",
        ascending=False
    )
)

print("\n" + "=" * 70)
print("15. NEXT-DAY RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 70)

print(
    feature_importance_next_day
)


# ============================================================
# 22. PREPARE FIVE-DAY ML DATASET
# ============================================================

five_day_df = (
    df[
        features +
        ["Target_5D"]
    ]
    .dropna()
    .reset_index(drop=True)
)

print("\n" + "=" * 70)
print("16. FIVE-DAY ML DATASET")
print("=" * 70)

print("\nShape:")
print(five_day_df.shape)

print("\nMissing Values:")
print(five_day_df.isnull().sum())

print("\nTarget Distribution:")
print(
    five_day_df["Target_5D"]
    .value_counts()
)


# ============================================================
# 23. FIVE-DAY TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X5 = five_day_df[features]

y5 = (
    five_day_df["Target_5D"]
    .astype(int)
)

train_end = int(
    len(five_day_df) * 0.64
)

validation_end = int(
    len(five_day_df) * 0.80
)


X5_train = X5.iloc[:train_end]

X5_validation = X5.iloc[
    train_end:validation_end
]

X5_test = X5.iloc[
    validation_end:
]


y5_train = y5.iloc[:train_end]

y5_validation = y5.iloc[
    train_end:validation_end
]

y5_test = y5.iloc[
    validation_end:
]


print("\n" + "=" * 70)
print("17. FIVE-DAY TIME-BASED SPLIT")
print("=" * 70)

print("\nTraining Shape:")
print(X5_train.shape)

print("Validation Shape:")
print(X5_validation.shape)

print("Testing Shape:")
print(X5_test.shape)

print("\nTraining Target Distribution:")
print(y5_train.value_counts())

print("\nValidation Target Distribution:")
print(y5_validation.value_counts())

print("\nTesting Target Distribution:")
print(y5_test.value_counts())


# ============================================================
# 24. FIVE-DAY SCALING
# ============================================================

scaler_5d = StandardScaler()

X5_train_scaled = (
    scaler_5d.fit_transform(
        X5_train
    )
)

X5_validation_scaled = (
    scaler_5d.transform(
        X5_validation
    )
)

X5_test_scaled = (
    scaler_5d.transform(
        X5_test
    )
)


# ============================================================
# 25. FIVE-DAY BASELINE
# ============================================================

baseline_5d_predictions = np.ones(
    len(y5_test),
    dtype=int
)

baseline_5d_accuracy = accuracy_score(
    y5_test,
    baseline_5d_predictions
)

print("\n" + "=" * 70)
print("18. FIVE-DAY BASELINE")
print("=" * 70)

print("Strategy: Always predict UP")

print(
    f"Accuracy: {baseline_5d_accuracy:.4f}"
)

# ============================================================
# 26. FIVE-DAY LOGISTIC REGRESSION
# ============================================================

logistic_5d = LogisticRegression(
    max_iter=2000,
    random_state=RANDOM_STATE
)

logistic_5d.fit(
    X5_train_scaled,
    y5_train
)

# Test predictions
y5_pred_logistic = (
    logistic_5d.predict(X5_test_scaled)
)

# Test probabilities
logistic_5d_probabilities = (
    logistic_5d.predict_proba(
        X5_test_scaled
    )[:, 1]
)

# Metrics
accuracy_5d_log = accuracy_score(
    y5_test,
    y5_pred_logistic
)

precision_5d_log = precision_score(
    y5_test,
    y5_pred_logistic,
    zero_division=0
)

recall_5d_log = recall_score(
    y5_test,
    y5_pred_logistic,
    zero_division=0
)

f1_5d_log = f1_score(
    y5_test,
    y5_pred_logistic,
    zero_division=0
)

auc_5d_log = roc_auc_score(
    y5_test,
    logistic_5d_probabilities
)


print("\n" + "=" * 70)
print("26. FIVE-DAY LOGISTIC REGRESSION")
print("=" * 70)

print(
    f"Accuracy : {accuracy_5d_log:.4f}"
)

print(
    f"Precision: {precision_5d_log:.4f}"
)

print(
    f"Recall   : {recall_5d_log:.4f}"
)

print(
    f"F1 Score : {f1_5d_log:.4f}"
)

print(
    f"ROC-AUC  : {auc_5d_log:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y5_test,
        y5_pred_logistic,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y5_test,
        y5_pred_logistic
    )
)

print("\nPrediction Distribution:")

print(
    pd.Series(
        y5_pred_logistic
    ).value_counts()
)
# ============================================================
# 27. FIVE-DAY RANDOM FOREST
# ============================================================

random_forest_5d = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

random_forest_5d.fit(
    X5_train,
    y5_train
)

y5_pred_rf = (
    random_forest_5d
    .predict(X5_test)
)

rf_5d_probabilities = (
    random_forest_5d
    .predict_proba(
        X5_test
    )[:, 1]
)


accuracy_5d_rf = accuracy_score(
    y5_test,
    y5_pred_rf
)

precision_5d_rf = precision_score(
    y5_test,
    y5_pred_rf,
    zero_division=0
)

recall_5d_rf = recall_score(
    y5_test,
    y5_pred_rf,
    zero_division=0
)

f1_5d_rf = f1_score(
    y5_test,
    y5_pred_rf,
    zero_division=0
)

auc_5d_rf = roc_auc_score(
    y5_test,
    rf_5d_probabilities
)


print("\n" + "=" * 70)
print("27. FIVE-DAY RANDOM FOREST")
print("=" * 70)

print(
    f"Accuracy : {accuracy_5d_rf:.4f}"
)

print(
    f"Precision: {precision_5d_rf:.4f}"
)

print(
    f"Recall   : {recall_5d_rf:.4f}"
)

print(
    f"F1 Score : {f1_5d_rf:.4f}"
)

print(
    f"ROC-AUC  : {auc_5d_rf:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y5_test,
        y5_pred_rf,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y5_test,
        y5_pred_rf
    )
)


# ============================================================
# 28. BALANCED LOGISTIC REGRESSION
#     THRESHOLD TUNING USING VALIDATION DATA
# ============================================================

balanced_logistic = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=RANDOM_STATE
)

balanced_logistic.fit(
    X5_train_scaled,
    y5_train
)

# ------------------------------------------------------------
# Validation probabilities
# ------------------------------------------------------------

validation_probabilities = (
    balanced_logistic
    .predict_proba(X5_validation_scaled)[:, 1]
)

print("\n" + "=" * 70)
print("28. BALANCED LOGISTIC REGRESSION - THRESHOLD TUNING")
print("=" * 70)

# ------------------------------------------------------------
# Test different probability thresholds
# ------------------------------------------------------------

threshold_results = []

thresholds = np.arange(
    0.30,
    0.71,
    0.01
)

for threshold in thresholds:

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y5_validation,
        validation_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y5_validation,
        validation_predictions
    )

    precision = precision_score(
        y5_validation,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y5_validation,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y5_validation,
        validation_predictions,
        zero_division=0
    )

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

threshold_df = pd.DataFrame(
    threshold_results
)

# ------------------------------------------------------------
# Select threshold using validation balanced accuracy
# ------------------------------------------------------------

best_row = threshold_df.loc[
    threshold_df["Balanced_Accuracy"].idxmax()
]

best_threshold = float(
    best_row["Threshold"]
)

print(
    f"\nBest Threshold: {best_threshold:.2f}"
)

print("\nValidation Performance:")

print(
    f"Accuracy          : "
    f"{best_row['Accuracy']:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{best_row['Balanced_Accuracy']:.4f}"
)

print(
    f"Precision         : "
    f"{best_row['Precision']:.4f}"
)

print(
    f"Recall            : "
    f"{best_row['Recall']:.4f}"
)

print(
    f"F1 Score          : "
    f"{best_row['F1']:.4f}"
)

# ------------------------------------------------------------
# Show the best 10 thresholds
# ------------------------------------------------------------

print("\nTop 10 Thresholds by Balanced Accuracy:")

print(
    threshold_df
    .sort_values(
        "Balanced_Accuracy",
        ascending=False
    )
    .head(10)
    .to_string(index=False)
)

# ------------------------------------------------------------
# Show validation prediction distribution
# ------------------------------------------------------------

validation_predictions_best = (
    validation_probabilities >= best_threshold
).astype(int)

print("\nValidation Prediction Distribution:")

print(
    pd.Series(
        validation_predictions_best
    ).value_counts()
)

# ============================================================
# 29. REFIT FINAL MODEL
# ============================================================
# After selecting the threshold using validation data,
# combine training + validation data.
#
# The test set remains untouched.
# ============================================================

X5_train_final = pd.concat(
    [
        X5_train,
        X5_validation
    ],
    axis=0
)

y5_train_final = pd.concat(
    [
        y5_train,
        y5_validation
    ],
    axis=0
)


final_scaler = StandardScaler()

X5_train_final_scaled = (
    final_scaler.fit_transform(
        X5_train_final
    )
)

X5_test_final_scaled = (
    final_scaler.transform(
        X5_test
    )
)


final_model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=RANDOM_STATE
)

final_model.fit(
    X5_train_final_scaled,
    y5_train_final
)


# ============================================================
# 30. FINAL TEST PREDICTIONS
# ============================================================

final_probability = (
    final_model
    .predict_proba(
        X5_test_final_scaled
    )[:, 1]
)

final_predictions = (
    final_probability >= best_threshold
).astype(int)


final_accuracy = accuracy_score(
    y5_test,
    final_predictions
)

final_balanced_accuracy = (
    balanced_accuracy_score(
        y5_test,
        final_predictions
    )
)

final_precision = precision_score(
    y5_test,
    final_predictions,
    zero_division=0
)

final_recall = recall_score(
    y5_test,
    final_predictions,
    zero_division=0
)

final_f1 = f1_score(
    y5_test,
    final_predictions,
    zero_division=0
)

final_auc = roc_auc_score(
    y5_test,
    final_probability
)


# ============================================================
# 31. FINAL MODEL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("31. FINAL FIVE-DAY MODEL")
print("=" * 70)

print(
    f"Threshold         : "
    f"{best_threshold:.2f}"
)

print(
    f"Accuracy          : "
    f"{final_accuracy:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{final_balanced_accuracy:.4f}"
)

print(
    f"Precision         : "
    f"{final_precision:.4f}"
)

print(
    f"Recall            : "
    f"{final_recall:.4f}"
)

print(
    f"F1 Score          : "
    f"{final_f1:.4f}"
)

print(
    f"ROC-AUC           : "
    f"{final_auc:.4f}"
)


print("\nPrediction Distribution:")

print(
    pd.Series(
        final_predictions
    ).value_counts()
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y5_test,
        final_predictions
    )
)


print("\nClassification Report:")

print(
    classification_report(
        y5_test,
        final_predictions,
        zero_division=0
    )
)


# ============================================================
# 32. FIVE-DAY MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame({

    "Model": [
        "Always UP Baseline",
        "Logistic Regression",
        "Random Forest",
        "Balanced Logistic + Tuned Threshold"
    ],

    "Accuracy": [
        baseline_5d_accuracy,
        accuracy_5d_log,
        accuracy_5d_rf,
        final_accuracy
    ],

    "Precision": [
        np.nan,
        precision_5d_log,
        precision_5d_rf,
        final_precision
    ],

    "Recall": [
        np.nan,
        recall_5d_log,
        recall_5d_rf,
        final_recall
    ],

    "F1 Score": [
        np.nan,
        f1_5d_log,
        f1_5d_rf,
        final_f1
    ],

    "ROC-AUC": [
        np.nan,
        auc_5d_log,
        auc_5d_rf,
        final_auc
    ],

    "Balanced Accuracy": [
        np.nan,

        balanced_accuracy_score(
            y5_test,
            y5_pred_logistic
        ),

        balanced_accuracy_score(
            y5_test,
            y5_pred_rf
        ),

        final_balanced_accuracy
    ]
})


print("\n" + "=" * 70)
print("32. FIVE-DAY MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))


# ============================================================
# 33. FIVE-DAY RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

feature_importance_5d = pd.DataFrame({

    "Feature": features,

    "Importance":
        random_forest_5d.feature_importances_
})


feature_importance_5d = (
    feature_importance_5d
    .sort_values(
        by="Importance",
        ascending=False
    )
)


print("\n" + "=" * 70)
print("33. FIVE-DAY RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 70)

print(
    feature_importance_5d
)


# ============================================================
# 34. FEATURE IMPORTANCE GRAPH
# ============================================================

plt.figure(figsize=(10, 7))

plt.barh(
    feature_importance_5d["Feature"],
    feature_importance_5d["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.title(
    "Random Forest Feature Importance - 5-Day Prediction"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "random_forest_feature_importance_5d.png"
)

plt.close()


# ============================================================
# 35. ROC CURVE
# ============================================================

fpr_logistic_5d, tpr_logistic_5d, _ = (
    roc_curve(
        y5_test,
        logistic_5d_probabilities
    )
)

fpr_rf_5d, tpr_rf_5d, _ = (
    roc_curve(
        y5_test,
        rf_5d_probabilities
    )
)

fpr_final, tpr_final, _ = (
    roc_curve(
        y5_test,
        final_probability
    )
)


plt.figure(figsize=(8, 6))

plt.plot(
    fpr_logistic_5d,
    tpr_logistic_5d,
    label=(
        f"Logistic Regression "
        f"(AUC = {auc_5d_log:.3f})"
    )
)

plt.plot(
    fpr_rf_5d,
    tpr_rf_5d,
    label=(
        f"Random Forest "
        f"(AUC = {auc_5d_rf:.3f})"
    )
)

plt.plot(
    fpr_final,
    tpr_final,
    label=(
        f"Final Balanced Logistic "
        f"(AUC = {final_auc:.3f})"
    )
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title(
    "ROC Curve - 5-Day Prediction"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "roc_curve_5d_comparison.png"
)

plt.close()


# ============================================================
# 36. SECOND DATASET
#     GENERALIZATION TEST
# ============================================================
#
# IMPORTANT:
#
# We are NOT mixing the second dataset into the AAPL training
# data.
#
# The AAPL model is trained first.
#
# Then we use selected stocks from the second dataset to answer:
#
# "Does the same feature/model approach work on other stocks?"
#
# This makes the second dataset part of the same project flow.
# ============================================================
# ============================================================
# 25. FIVE-DAY FEATURE DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("36. FIVE-DAY FEATURE DIAGNOSTICS")
print("=" * 70)

# ------------------------------------------------------------
# Create diagnostic dataframe
# ------------------------------------------------------------

diagnostic_df = five_day_df.copy()
feature_columns_5d = [
    "Daily_Return",
    "Volatility_20",
    "Volume_Change",
    "RSI_14",
    "Return_Lag_1",
    "Return_Lag_2",
    "Return_Lag_5",
    "Return_5D",
    "Return_10D",
    "Price_SMA10_Ratio",
    "Price_SMA20_Ratio",
    "Price_SMA50_Ratio"
]

# ------------------------------------------------------------
# Mean feature values by target
# ------------------------------------------------------------

feature_means = (
    diagnostic_df
    .groupby("Target_5D")[feature_columns_5d]
    .mean()
    .T
)

feature_means.columns = [
    "DOWN",
    "UP"
]

feature_means["Absolute_Difference"] = (
    feature_means["UP"] -
    feature_means["DOWN"]
).abs()

print("\nMean Feature Values by Target:")

print(
    feature_means
    .sort_values(
        "Absolute_Difference",
        ascending=False
    )
    .to_string()
)

# ------------------------------------------------------------
# Correlation with target
# ------------------------------------------------------------

correlations = (
    diagnostic_df[
        feature_columns_5d + ["Target_5D"]
    ]
    .corr()["Target_5D"]
    .drop("Target_5D")
    .sort_values(
        key=abs,
        ascending=False
    )
)

print("\nFeature Correlation with Five-Day Target:")

print(
    correlations.to_string()
)

# ------------------------------------------------------------
# Feature diagnostic summary
# ------------------------------------------------------------

diagnostic_summary = pd.DataFrame({
    "Feature": correlations.index,
    "Target_Correlation": correlations.values
})

diagnostic_summary["Absolute_Correlation"] = (
    diagnostic_summary["Target_Correlation"]
    .abs()
)

print("\nTop Features by Absolute Target Correlation:")

print(
    diagnostic_summary
    .sort_values(
        "Absolute_Correlation",
        ascending=False
    )
    .head(10)
    .to_string(index=False)
)

# ------------------------------------------------------------
# Save diagnostic results
# ------------------------------------------------------------

feature_means.to_csv(
    "five_day_feature_means.csv"
)

diagnostic_summary.to_csv(
    "five_day_feature_correlations.csv",
    index=False
)

print("\nSaved:")
print("- five_day_feature_means.csv")
print("- five_day_feature_correlations.csv")

print("\n" + "=" * 70)
print("36.1 SECOND DATASET GENERALIZATION TEST")
print("=" * 70)


def create_features_for_stock(stock_df):

    stock_df = stock_df.copy()

    # --------------------------------------------------------
    # Date
    # --------------------------------------------------------

    if "Date" not in stock_df.columns:
        return None

    stock_df["Date"] = pd.to_datetime(
        stock_df["Date"],
        errors="coerce"
    )

    stock_df = (
        stock_df
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [
        "Close",
        "Volume"
    ]

    for column in required_columns:

        if column not in stock_df.columns:
            return None

    # --------------------------------------------------------
    # Convert numeric columns safely
    # --------------------------------------------------------

    stock_df["Close"] = pd.to_numeric(
        stock_df["Close"],
        errors="coerce"
    )

    stock_df["Volume"] = pd.to_numeric(
        stock_df["Volume"],
        errors="coerce"
    )

    # Remove invalid raw values
    stock_df = stock_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    stock_df = stock_df.dropna(
        subset=[
            "Date",
            "Close",
            "Volume"
        ]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Daily return
    # --------------------------------------------------------

    stock_df["Daily_Return"] = (
        stock_df["Close"].pct_change()
    )

    # --------------------------------------------------------
    # Moving averages
    # --------------------------------------------------------

    stock_df["SMA_10"] = (
        stock_df["Close"]
        .rolling(10)
        .mean()
    )

    stock_df["SMA_20"] = (
        stock_df["Close"]
        .rolling(20)
        .mean()
    )

    stock_df["SMA_50"] = (
        stock_df["Close"]
        .rolling(50)
        .mean()
    )

    # --------------------------------------------------------
    # Volatility
    # --------------------------------------------------------

    stock_df["Volatility_20"] = (
        stock_df["Daily_Return"]
        .rolling(20)
        .std()
    )

    # --------------------------------------------------------
    # Volume change
    # --------------------------------------------------------

    stock_df["Volume_Change"] = (
        stock_df["Volume"].pct_change()
    )

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    delta = stock_df["Close"].diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )

    avg_gain = (
        gain
        .rolling(14)
        .mean()
    )

    avg_loss = (
        loss
        .rolling(14)
        .mean()
    )

    # Prevent division by zero
    avg_loss = avg_loss.replace(
        0,
        np.nan
    )

    rs = avg_gain / avg_loss

    stock_df["RSI_14"] = (
        100 -
        (
            100 /
            (1 + rs)
        )
    )

    # --------------------------------------------------------
    # Lagged returns
    # --------------------------------------------------------

    stock_df["Return_Lag_1"] = (
        stock_df["Daily_Return"]
        .shift(1)
    )

    stock_df["Return_Lag_2"] = (
        stock_df["Daily_Return"]
        .shift(2)
    )

    stock_df["Return_Lag_5"] = (
        stock_df["Daily_Return"]
        .shift(5)
    )

    # --------------------------------------------------------
    # Recent returns
    # --------------------------------------------------------

    stock_df["Return_5D"] = (
        stock_df["Close"]
        .pct_change(5)
    )

    stock_df["Return_10D"] = (
        stock_df["Close"]
        .pct_change(10)
    )

    # --------------------------------------------------------
    # Price / SMA ratios
    # --------------------------------------------------------
    #
    # Replace zero SMA values before division so that
    # infinity cannot be created.
    # --------------------------------------------------------

    sma10_safe = (
        stock_df["SMA_10"]
        .replace(0, np.nan)
    )

    sma20_safe = (
        stock_df["SMA_20"]
        .replace(0, np.nan)
    )

    sma50_safe = (
        stock_df["SMA_50"]
        .replace(0, np.nan)
    )

    stock_df["Price_SMA10_Ratio"] = (
        stock_df["Close"] /
        sma10_safe
    )

    stock_df["Price_SMA20_Ratio"] = (
        stock_df["Close"] /
        sma20_safe
    )

    stock_df["Price_SMA50_Ratio"] = (
        stock_df["Close"] /
        sma50_safe
    )

    # --------------------------------------------------------
    # Five-day future target
    # --------------------------------------------------------

    stock_df["Future_5D_Close"] = (
        stock_df["Close"]
        .shift(-5)
    )

    stock_df["Future_5D_Return"] = (
        stock_df["Future_5D_Close"] /
        stock_df["Close"]
    ) - 1

    stock_df["Target_5D"] = np.where(
        stock_df["Future_5D_Close"].notna(),
        (
            stock_df["Future_5D_Return"] > 0
        ).astype(int),
        np.nan
    )

    # --------------------------------------------------------
    # FINAL CLEANUP
    # --------------------------------------------------------
    #
    # Some stocks in the secondary dataset can contain unusual
    # values. Remove infinity before sending data to sklearn.
    # --------------------------------------------------------

    stock_df = stock_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return stock_df


# ============================================================
# LOCATE SECONDARY STOCK FILES
# ============================================================

secondary_files = []

if os.path.exists(SECONDARY_STOCKS_PATH):

    secondary_files = glob.glob(
        os.path.join(
            SECONDARY_STOCKS_PATH,
            "*.us"
        )
    )


# If .us extension is not detected, try all files
if len(secondary_files) == 0:

    if os.path.exists(SECONDARY_STOCKS_PATH):

        secondary_files = glob.glob(
            os.path.join(
                SECONDARY_STOCKS_PATH,
                "*"
            )
        )


print(
    f"\nSecondary stock files found: "
    f"{len(secondary_files)}"
)


# ============================================================
# PROCESS SECONDARY DATASET
# ============================================================

if len(secondary_files) == 0:

    print(
        "\nSecondary dataset was not found."
    )

    print(
        "Place the Stocks folder inside:"
    )

    print(
        "data/Stocks/"
    )

    secondary_results = pd.DataFrame()

else:

    # --------------------------------------------------------
    # Select a manageable sample
    # --------------------------------------------------------

    secondary_files = sorted(
        secondary_files
    )

    selected_files = secondary_files[
        :MAX_SECONDARY_STOCKS
    ]

    print(
        f"Testing {len(selected_files)} "
        f"secondary stocks."
    )

    secondary_results = []

    # --------------------------------------------------------
    # Process each stock
    # --------------------------------------------------------

    for file_path in selected_files:

        ticker = os.path.basename(
            file_path
        )

        try:

            # ------------------------------------------------
            # Load stock
            # ------------------------------------------------

            stock_data = pd.read_csv(
                file_path
            )

            required = [
                "Date",
                "Close",
                "Volume"
            ]

            if not all(
                column in stock_data.columns
                for column in required
            ):

                print(
                    f"\nSkipping {ticker}: "
                    "required columns are missing."
                )

                continue

            # ------------------------------------------------
            # Create the exact same features
            # ------------------------------------------------

            stock_features = (
                create_features_for_stock(
                    stock_data
                )
            )

            if stock_features is None:

                print(
                    f"\nSkipping {ticker}: "
                    "could not create features."
                )

                continue

            # ------------------------------------------------
            # Prepare evaluation dataset
            # ------------------------------------------------

            evaluation_df = (
                stock_features[
                    features +
                    ["Target_5D"]
                ]
                .replace(
                    [np.inf, -np.inf],
                    np.nan
                )
                .dropna()
                .reset_index(drop=True)
            )

            if len(evaluation_df) < 100:

                print(
                    f"\nSkipping {ticker}: "
                    f"only {len(evaluation_df)} "
                    "valid rows."
                )

                continue

            # ------------------------------------------------
            # Features
            # ------------------------------------------------

            X_secondary = (
                evaluation_df[features]
                .astype(float)
            )

            # ------------------------------------------------
            # Target
            # ------------------------------------------------

            y_secondary = (
                evaluation_df["Target_5D"]
                .astype(int)
            )

            # ------------------------------------------------
            # FINAL FINITE-VALUE CHECK
            # ------------------------------------------------

            finite_mask = np.isfinite(
                X_secondary.to_numpy()
            ).all(axis=1)

            X_secondary = (
                X_secondary
                .loc[finite_mask]
                .reset_index(drop=True)
            )

            y_secondary = (
                y_secondary
                .loc[finite_mask]
                .reset_index(drop=True)
            )

            if len(X_secondary) < 100:

                print(
                    f"\nSkipping {ticker}: "
                    "fewer than 100 finite rows "
                    "after cleanup."
                )

                continue

            # ------------------------------------------------
            # Use FINAL AAPL scaler
            # ------------------------------------------------
            #
            # IMPORTANT:
            # The secondary dataset is NOT used for training.
            #
            # The scaler was fitted on AAPL training +
            # validation data.
            # ------------------------------------------------

            X_secondary_scaled = (
                final_scaler.transform(
                    X_secondary
                )
            )

            # ------------------------------------------------
            # Use FINAL AAPL MODEL
            # ------------------------------------------------

            secondary_probability = (
                final_model
                .predict_proba(
                    X_secondary_scaled
                )[:, 1]
            )

            # ------------------------------------------------
            # Apply threshold selected using AAPL validation
            # ------------------------------------------------

            secondary_prediction = (
                secondary_probability >=
                best_threshold
            ).astype(int)

            # ------------------------------------------------
            # Evaluation metrics
            # ------------------------------------------------

            accuracy = accuracy_score(
                y_secondary,
                secondary_prediction
            )

            balanced_accuracy = (
                balanced_accuracy_score(
                    y_secondary,
                    secondary_prediction
                )
            )

            precision = precision_score(
                y_secondary,
                secondary_prediction,
                zero_division=0
            )

            recall = recall_score(
                y_secondary,
                secondary_prediction,
                zero_division=0
            )

            f1 = f1_score(
                y_secondary,
                secondary_prediction,
                zero_division=0
            )

            # ROC-AUC requires both classes
            if y_secondary.nunique() == 2:

                auc = roc_auc_score(
                    y_secondary,
                    secondary_probability
                )

            else:

                auc = np.nan

            # ------------------------------------------------
            # Store result
            # ------------------------------------------------

            secondary_results.append({

                "Ticker": ticker,

                "Rows": len(X_secondary),

                "Accuracy": accuracy,

                "Balanced_Accuracy":
                    balanced_accuracy,

                "Precision": precision,

                "Recall": recall,

                "F1": f1,

                "ROC_AUC": auc
            })

        except Exception as error:

            print(
                f"\nCould not process "
                f"{ticker}: {error}"
            )

    # --------------------------------------------------------
    # Convert results to DataFrame
    # --------------------------------------------------------

    secondary_results = pd.DataFrame(
        secondary_results
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    if len(secondary_results) > 0:

        print(
            "\nSecondary Dataset Results:"
        )

        print(
            secondary_results
            .to_string(index=False)
        )

        print(
            "\nAverage Secondary Dataset Performance:"
        )

        print(
            secondary_results[
                [
                    "Accuracy",
                    "Balanced_Accuracy",
                    "Precision",
                    "Recall",
                    "F1",
                    "ROC_AUC"
                ]
            ].mean()
        )

    else:

        print(
            "\nNo valid secondary stocks "
            "were available for evaluation."
        )


# ============================================================
# 36A. MEANINGFUL FIVE-DAY TARGET EXPERIMENT
# ============================================================

print("\n" + "=" * 70)
print("36A. MEANINGFUL FIVE-DAY TARGET EXPERIMENT")
print("=" * 70)

# ------------------------------------------------------------
# Prepare experimental dataset
# ------------------------------------------------------------

meaningful_df = df[
    features + ["Target_5D_Meaningful"]
].copy()

# Remove neutral observations and rows with missing values
meaningful_df = (
    meaningful_df
    .dropna()
    .reset_index(drop=True)
)

print("\nMeaningful Target Dataset Shape:")
print(meaningful_df.shape)

print("\nMeaningful Target Distribution:")
print(
    meaningful_df["Target_5D_Meaningful"]
    .value_counts()
    .sort_index()
)

# ------------------------------------------------------------
# Features and target
# ------------------------------------------------------------

X_meaningful = (
    meaningful_df[features]
    .astype(float)
)

y_meaningful = (
    meaningful_df["Target_5D_Meaningful"]
    .astype(int)
)

# ------------------------------------------------------------
# Time-based train/test split
# ------------------------------------------------------------

meaningful_split = int(
    len(meaningful_df) * 0.80
)

X_meaningful_train = (
    X_meaningful.iloc[:meaningful_split]
    .copy()
)

X_meaningful_test = (
    X_meaningful.iloc[meaningful_split:]
    .copy()
)

y_meaningful_train = (
    y_meaningful.iloc[:meaningful_split]
    .copy()
)

y_meaningful_test = (
    y_meaningful.iloc[meaningful_split:]
    .copy()
)

# ------------------------------------------------------------
# Scale features
# ------------------------------------------------------------

meaningful_scaler = StandardScaler()

X_meaningful_train_scaled = (
    meaningful_scaler.fit_transform(
        X_meaningful_train
    )
)

X_meaningful_test_scaled = (
    meaningful_scaler.transform(
        X_meaningful_test
    )
)

# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------

meaningful_model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=RANDOM_STATE
)

meaningful_model.fit(
    X_meaningful_train_scaled,
    y_meaningful_train
)

# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------

meaningful_predictions = (
    meaningful_model.predict(
        X_meaningful_test_scaled
    )
)

meaningful_probabilities = (
    meaningful_model.predict_proba(
        X_meaningful_test_scaled
    )[:, 1]
)

# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

meaningful_accuracy = accuracy_score(
    y_meaningful_test,
    meaningful_predictions
)

meaningful_balanced_accuracy = (
    balanced_accuracy_score(
        y_meaningful_test,
        meaningful_predictions
    )
)

meaningful_precision = precision_score(
    y_meaningful_test,
    meaningful_predictions,
    zero_division=0
)

meaningful_recall = recall_score(
    y_meaningful_test,
    meaningful_predictions,
    zero_division=0
)

meaningful_f1 = f1_score(
    y_meaningful_test,
    meaningful_predictions,
    zero_division=0
)

meaningful_auc = roc_auc_score(
    y_meaningful_test,
    meaningful_probabilities
)

# ------------------------------------------------------------
# Baseline
# ------------------------------------------------------------

meaningful_baseline_accuracy = (
    y_meaningful_test
    .value_counts(normalize=True)
    .max()
)

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

print("\nMeaningful Five-Day Baseline Accuracy:")
print(
    f"{meaningful_baseline_accuracy:.4f}"
)

print("\nMeaningful Five-Day Logistic Regression:")

print(
    f"Accuracy          : "
    f"{meaningful_accuracy:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{meaningful_balanced_accuracy:.4f}"
)

print(
    f"Precision         : "
    f"{meaningful_precision:.4f}"
)

print(
    f"Recall            : "
    f"{meaningful_recall:.4f}"
)

print(
    f"F1 Score          : "
    f"{meaningful_f1:.4f}"
)

print(
    f"ROC-AUC           : "
    f"{meaningful_auc:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y_meaningful_test,
        meaningful_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_meaningful_test,
        meaningful_predictions
    )
)

print(
    "\nMeaningful Target Experiment Completed."
)
# ============================================================
# 36B. MEANINGFUL TARGET - TIME-BASED VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("36B. MEANINGFUL TARGET - TIME-BASED VALIDATION")
print("=" * 70)

# ------------------------------------------------------------
# Prepare dataset
# ------------------------------------------------------------

meaningful_validation_df = df[
    features + ["Target_5D_Meaningful"]
].copy()

meaningful_validation_df = (
    meaningful_validation_df
    .dropna()
    .reset_index(drop=True)
)

X_meaningful_full = (
    meaningful_validation_df[features]
    .astype(float)
)

y_meaningful_full = (
    meaningful_validation_df[
        "Target_5D_Meaningful"
    ]
    .astype(int)
)

# ------------------------------------------------------------
# Time-based split
#
# 64% training
# 16% validation
# 20% test
# ------------------------------------------------------------

meaningful_train_end = int(
    len(meaningful_validation_df) * 0.64
)

meaningful_validation_end = int(
    len(meaningful_validation_df) * 0.80
)

X_meaningful_train = (
    X_meaningful_full
    .iloc[:meaningful_train_end]
    .copy()
)

X_meaningful_validation = (
    X_meaningful_full
    .iloc[
        meaningful_train_end:
        meaningful_validation_end
    ]
    .copy()
)

X_meaningful_test = (
    X_meaningful_full
    .iloc[meaningful_validation_end:]
    .copy()
)

y_meaningful_train = (
    y_meaningful_full
    .iloc[:meaningful_train_end]
    .copy()
)

y_meaningful_validation = (
    y_meaningful_full
    .iloc[
        meaningful_train_end:
        meaningful_validation_end
    ]
    .copy()
)

y_meaningful_test = (
    y_meaningful_full
    .iloc[meaningful_validation_end:]
    .copy()
)

print("\nTraining Shape:")
print(X_meaningful_train.shape)

print("\nValidation Shape:")
print(X_meaningful_validation.shape)

print("\nTesting Shape:")
print(X_meaningful_test.shape)

# ------------------------------------------------------------
# Scale using training data only
# ------------------------------------------------------------

meaningful_validation_scaler = StandardScaler()

X_meaningful_train_scaled = (
    meaningful_validation_scaler
    .fit_transform(
        X_meaningful_train
    )
)

X_meaningful_validation_scaled = (
    meaningful_validation_scaler
    .transform(
        X_meaningful_validation
    )
)

X_meaningful_test_scaled = (
    meaningful_validation_scaler
    .transform(
        X_meaningful_test
    )
)

# ------------------------------------------------------------
# Train Logistic Regression
# ------------------------------------------------------------

meaningful_validation_model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=RANDOM_STATE
)

meaningful_validation_model.fit(
    X_meaningful_train_scaled,
    y_meaningful_train
)

# ------------------------------------------------------------
# Validation predictions
# ------------------------------------------------------------

meaningful_validation_probability = (
    meaningful_validation_model
    .predict_proba(
        X_meaningful_validation_scaled
    )[:, 1]
)

# ------------------------------------------------------------
# Test predictions
# ------------------------------------------------------------

meaningful_test_probability = (
    meaningful_validation_model
    .predict_proba(
        X_meaningful_test_scaled
    )[:, 1]
)

meaningful_test_prediction = (
    meaningful_test_probability >= 0.50
).astype(int)

# ------------------------------------------------------------
# Test metrics
# ------------------------------------------------------------

meaningful_validation_accuracy = accuracy_score(
    y_meaningful_test,
    meaningful_test_prediction
)

meaningful_validation_balanced_accuracy = (
    balanced_accuracy_score(
        y_meaningful_test,
        meaningful_test_prediction
    )
)

meaningful_validation_precision = precision_score(
    y_meaningful_test,
    meaningful_test_prediction,
    zero_division=0
)

meaningful_validation_recall = recall_score(
    y_meaningful_test,
    meaningful_test_prediction,
    zero_division=0
)

meaningful_validation_f1 = f1_score(
    y_meaningful_test,
    meaningful_test_prediction,
    zero_division=0
)

meaningful_validation_auc = roc_auc_score(
    y_meaningful_test,
    meaningful_test_probability
)

# ------------------------------------------------------------
# Baseline
# ------------------------------------------------------------

meaningful_validation_baseline = (
    y_meaningful_test
    .value_counts(normalize=True)
    .max()
)

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

print("\nMeaningful Target Baseline Accuracy:")
print(
    f"{meaningful_validation_baseline:.4f}"
)

print("\nMeaningful Target Time-Based Model:")

print(
    f"Accuracy          : "
    f"{meaningful_validation_accuracy:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{meaningful_validation_balanced_accuracy:.4f}"
)

print(
    f"Precision         : "
    f"{meaningful_validation_precision:.4f}"
)

print(
    f"Recall            : "
    f"{meaningful_validation_recall:.4f}"
)

print(
    f"F1 Score          : "
    f"{meaningful_validation_f1:.4f}"
)

print(
    f"ROC-AUC           : "
    f"{meaningful_validation_auc:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y_meaningful_test,
        meaningful_test_prediction,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_meaningful_test,
        meaningful_test_prediction
    )
)
# ============================================================
# 36C. MEANINGFUL TARGET THRESHOLD TUNING
# ============================================================

print("\n" + "=" * 70)
print("36C. MEANINGFUL TARGET THRESHOLD TUNING")
print("=" * 70)

# ------------------------------------------------------------
# Validation probabilities
# ------------------------------------------------------------

meaningful_validation_probabilities = (
    meaningful_validation_model
    .predict_proba(
        X_meaningful_validation_scaled
    )[:, 1]
)

# ------------------------------------------------------------
# Test different probability thresholds
# ------------------------------------------------------------

meaningful_threshold_results = []

meaningful_thresholds = np.arange(
    0.30,
    0.71,
    0.01
)

for threshold in meaningful_thresholds:

    validation_predictions = (
        meaningful_validation_probabilities
        >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_meaningful_validation,
        validation_predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_meaningful_validation,
            validation_predictions
        )
    )

    precision = precision_score(
        y_meaningful_validation,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_meaningful_validation,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_meaningful_validation,
        validation_predictions,
        zero_division=0
    )

    meaningful_threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

meaningful_threshold_df = pd.DataFrame(
    meaningful_threshold_results
)

# ------------------------------------------------------------
# Select threshold using validation balanced accuracy
# ------------------------------------------------------------

meaningful_best_row = (
    meaningful_threshold_df.loc[
        meaningful_threshold_df[
            "Balanced_Accuracy"
        ].idxmax()
    ]
)

meaningful_best_threshold = float(
    meaningful_best_row["Threshold"]
)

print(
    f"\nBest Meaningful Target Threshold: "
    f"{meaningful_best_threshold:.2f}"
)

print("\nValidation Performance:")

print(
    f"Accuracy          : "
    f"{meaningful_best_row['Accuracy']:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{meaningful_best_row['Balanced_Accuracy']:.4f}"
)

print(
    f"Precision         : "
    f"{meaningful_best_row['Precision']:.4f}"
)

print(
    f"Recall            : "
    f"{meaningful_best_row['Recall']:.4f}"
)

print(
    f"F1 Score          : "
    f"{meaningful_best_row['F1']:.4f}"
)

# ------------------------------------------------------------
# Apply selected threshold to untouched test set
# ------------------------------------------------------------

meaningful_final_predictions = (
    meaningful_test_probability
    >= meaningful_best_threshold
).astype(int)

# ------------------------------------------------------------
# Final test metrics
# ------------------------------------------------------------

meaningful_final_accuracy = accuracy_score(
    y_meaningful_test,
    meaningful_final_predictions
)

meaningful_final_balanced_accuracy = (
    balanced_accuracy_score(
        y_meaningful_test,
        meaningful_final_predictions
    )
)

meaningful_final_precision = precision_score(
    y_meaningful_test,
    meaningful_final_predictions,
    zero_division=0
)

meaningful_final_recall = recall_score(
    y_meaningful_test,
    meaningful_final_predictions,
    zero_division=0
)

meaningful_final_f1 = f1_score(
    y_meaningful_test,
    meaningful_final_predictions,
    zero_division=0
)

meaningful_final_auc = roc_auc_score(
    y_meaningful_test,
    meaningful_test_probability
)

# ------------------------------------------------------------
# Final results
# ------------------------------------------------------------

print("\nFinal Test Performance:")

print(
    f"Accuracy          : "
    f"{meaningful_final_accuracy:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{meaningful_final_balanced_accuracy:.4f}"
)

print(
    f"Precision         : "
    f"{meaningful_final_precision:.4f}"
)

print(
    f"Recall            : "
    f"{meaningful_final_recall:.4f}"
)

print(
    f"F1 Score          : "
    f"{meaningful_final_f1:.4f}"
)

print(
    f"ROC-AUC           : "
    f"{meaningful_final_auc:.4f}"
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_meaningful_test,
        meaningful_final_predictions
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_meaningful_test,
        meaningful_final_predictions,
        zero_division=0
    )
)
# ============================================================
# 36D. MEANINGFUL TARGET RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("36D. MEANINGFUL TARGET RANDOM FOREST")
print("=" * 70)

# ------------------------------------------------------------
# Train Random Forest on training data
# ------------------------------------------------------------

meaningful_rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1
)

meaningful_rf_model.fit(
    X_meaningful_train,
    y_meaningful_train
)

# ------------------------------------------------------------
# Validation probabilities
# ------------------------------------------------------------

meaningful_rf_validation_probability = (
    meaningful_rf_model
    .predict_proba(
        X_meaningful_validation
    )[:, 1]
)

# ------------------------------------------------------------
# Test probabilities
# ------------------------------------------------------------

meaningful_rf_test_probability = (
    meaningful_rf_model
    .predict_proba(
        X_meaningful_test
    )[:, 1]
)

# ------------------------------------------------------------
# Validation threshold tuning
# ------------------------------------------------------------

meaningful_rf_threshold_results = []

for threshold in np.arange(
    0.30,
    0.71,
    0.01
):

    validation_prediction = (
        meaningful_rf_validation_probability
        >= threshold
    ).astype(int)

    balanced_accuracy = (
        balanced_accuracy_score(
            y_meaningful_validation,
            validation_prediction
        )
    )

    meaningful_rf_threshold_results.append({
        "Threshold": threshold,
        "Balanced_Accuracy": balanced_accuracy
    })

meaningful_rf_threshold_df = pd.DataFrame(
    meaningful_rf_threshold_results
)

meaningful_rf_best_row = (
    meaningful_rf_threshold_df.loc[
        meaningful_rf_threshold_df[
            "Balanced_Accuracy"
        ].idxmax()
    ]
)

meaningful_rf_best_threshold = float(
    meaningful_rf_best_row["Threshold"]
)

# ------------------------------------------------------------
# Final test predictions
# ------------------------------------------------------------

meaningful_rf_predictions = (
    meaningful_rf_test_probability
    >= meaningful_rf_best_threshold
).astype(int)

# ------------------------------------------------------------
# Final test metrics
# ------------------------------------------------------------

meaningful_rf_accuracy = accuracy_score(
    y_meaningful_test,
    meaningful_rf_predictions
)

meaningful_rf_balanced_accuracy = (
    balanced_accuracy_score(
        y_meaningful_test,
        meaningful_rf_predictions
    )
)

meaningful_rf_precision = precision_score(
    y_meaningful_test,
    meaningful_rf_predictions,
    zero_division=0
)

meaningful_rf_recall = recall_score(
    y_meaningful_test,
    meaningful_rf_predictions,
    zero_division=0
)

meaningful_rf_f1 = f1_score(
    y_meaningful_test,
    meaningful_rf_predictions,
    zero_division=0
)

meaningful_rf_auc = roc_auc_score(
    y_meaningful_test,
    meaningful_rf_test_probability
)

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

print(
    f"\nBest Random Forest Threshold: "
    f"{meaningful_rf_best_threshold:.2f}"
)

print("\nRandom Forest Test Performance:")

print(
    f"Accuracy          : "
    f"{meaningful_rf_accuracy:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{meaningful_rf_balanced_accuracy:.4f}"
)

print(
    f"Precision         : "
    f"{meaningful_rf_precision:.4f}"
)

print(
    f"Recall            : "
    f"{meaningful_rf_recall:.4f}"
)

print(
    f"F1 Score          : "
    f"{meaningful_rf_f1:.4f}"
)

print(
    f"ROC-AUC           : "
    f"{meaningful_rf_auc:.4f}"
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_meaningful_test,
        meaningful_rf_predictions
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_meaningful_test,
        meaningful_rf_predictions,
        zero_division=0
    )
)
# ============================================================
# 37. FINAL PROJECT SUMMARY
# ============================================================

print("\n\n" + "=" * 70)
print("FINAL PROJECT SUMMARY")
print("=" * 70)


print("\nMAIN DATASET:")
print("AAPL Historical Stock Data")


# ------------------------------------------------------------
# NEXT-DAY PREDICTION
# ------------------------------------------------------------

print("\nNEXT-DAY PREDICTION:")

print(
    f"Always-UP Baseline Accuracy : "
    f"{baseline_accuracy:.4f}"
)

print(
    f"Logistic Regression Accuracy: "
    f"{logistic_accuracy:.4f}"
)

print(
    f"Logistic Regression ROC-AUC : "
    f"{logistic_auc:.4f}"
)

print(
    f"Random Forest Accuracy      : "
    f"{rf_accuracy:.4f}"
)

print(
    f"Random Forest ROC-AUC       : "
    f"{rf_auc:.4f}"
)


# ------------------------------------------------------------
# ORIGINAL FIVE-DAY PREDICTION
# ------------------------------------------------------------

print("\nORIGINAL FIVE-DAY PREDICTION:")

print(
    f"Always-UP Baseline Accuracy : "
    f"{baseline_5d_accuracy:.4f}"
)

print(
    f"Logistic Regression Accuracy: "
    f"{accuracy_5d_log:.4f}"
)

print(
    f"Logistic Regression ROC-AUC : "
    f"{auc_5d_log:.4f}"
)

print(
    f"Random Forest Accuracy      : "
    f"{accuracy_5d_rf:.4f}"
)

print(
    f"Random Forest ROC-AUC       : "
    f"{auc_5d_rf:.4f}"
)

print(
    f"Final Model Accuracy        : "
    f"{final_accuracy:.4f}"
)

print(
    f"Final Balanced Accuracy     : "
    f"{final_balanced_accuracy:.4f}"
)

print(
    f"Final F1 Score              : "
    f"{final_f1:.4f}"
)

print(
    f"Final ROC-AUC               : "
    f"{final_auc:.4f}"
)

print(
    f"Selected Threshold          : "
    f"{best_threshold:.2f}"
)


# ------------------------------------------------------------
# MEANINGFUL FIVE-DAY TARGET
# ------------------------------------------------------------

print("\nMEANINGFUL FIVE-DAY TARGET:")

print(
    f"Baseline Accuracy          : "
    f"{meaningful_validation_baseline:.4f}"
)

print(
    f"Logistic Regression Accuracy: "
    f"{meaningful_final_accuracy:.4f}"
)

print(
    f"Logistic Regression "
    f"Balanced Accuracy         : "
    f"{meaningful_final_balanced_accuracy:.4f}"
)

print(
    f"Logistic Regression F1     : "
    f"{meaningful_final_f1:.4f}"
)

print(
    f"Logistic Regression ROC-AUC: "
    f"{meaningful_final_auc:.4f}"
)

print(
    f"Selected Threshold         : "
    f"{meaningful_best_threshold:.2f}"
)

print(
    f"Random Forest Accuracy     : "
    f"{meaningful_rf_accuracy:.4f}"
)

print(
    f"Random Forest ROC-AUC      : "
    f"{meaningful_rf_auc:.4f}"
)


# ------------------------------------------------------------
# FINAL INTERPRETATION
# ------------------------------------------------------------

print("\nFINAL INTERPRETATION:")

print(
    "The original five-day models did not outperform "
    "the majority-class baseline in accuracy."
)

print(
    "The meaningful five-day target produced stronger "
    "ROC-AUC than the original five-day target."
)

print(
    f"Best meaningful-target ROC-AUC: "
    f"{meaningful_final_auc:.4f}"
)

print(
    "However, the meaningful-target model also remained "
    "below its accuracy baseline."
)

print(
    "Therefore, the results indicate modest predictive "
    "signal rather than strong predictive accuracy."
)

# ============================================================
# 38. GENERATED FILES
# ============================================================

print("\nGenerated Visualization Files:")

print(
    "- historical_closing_price.png"
)

print(
    "- daily_returns.png"
)

print(
    "- trading_volume.png"
)

print(
    "- random_forest_feature_importance_5d.png"
)

print(
    "- roc_curve_5d_comparison.png"
)


# ============================================================
# 39. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("PROJECT PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nAAPL modeling completed."
)

print(
    "Secondary dataset generalization "
    "evaluation completed."
)

print(
    "\nNext step: review the final model "
    "results before adding any further complexity."
)

print("=" * 70)