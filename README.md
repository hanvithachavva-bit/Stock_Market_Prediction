# AAPL Stock Market Prediction

## 1. Project Overview

This project analyzes historical Apple Inc. (AAPL) stock data and develops machine learning models to predict stock price direction.

The project evaluates both:

- Next-day stock movement
- Five-day stock movement

The analysis combines exploratory data analysis, feature engineering, statistical diagnostics, machine learning, model comparison, and generalization testing.

---

## 2. Dataset

The main dataset contains historical AAPL stock market data with the following variables:

- Date
- Open
- High
- Low
- Close
- Adjusted Close
- Volume

Dataset period:

**December 12, 1980 to April 1, 2020**

The main dataset contains **9,909 observations**.

---

## 3. Data Analysis

The project performs:

- Dataset structure and datatype analysis
- Missing-value analysis
- Date-range analysis
- Daily return analysis
- Trading volume analysis
- Extreme return analysis
- Examination of periods surrounding the largest negative return

The data contains no missing values in the original OHLCV dataset.

---

## 4. Feature Engineering

Several technical features were created from historical stock data.

### Moving Averages

- SMA_10
- SMA_20
- SMA_50

### Return Features

- Daily_Return
- Return_Lag_1
- Return_Lag_2
- Return_Lag_5
- Return_5D
- Return_10D

### Volatility and Volume

- Volatility_20
- Volume_Change

### RSI

- RSI_14

### Price-to-Moving-Average Ratios

- Price_SMA10_Ratio
- Price_SMA20_Ratio
- Price_SMA50_Ratio

These features are used as inputs for the machine learning models.

---

## 5. Prediction Targets

### Next-Day Prediction

The first prediction task classifies whether the stock moves UP or DOWN on the following trading day.

### Five-Day Prediction

The second prediction task predicts whether the stock moves UP or DOWN over a five-day horizon.

An additional meaningful-movement target was also evaluated using a ±1% five-day return threshold.

---

## 6. Machine Learning Models

The project evaluates:

### Logistic Regression

Used as a linear classification model and baseline machine learning approach.

### Random Forest

Used to capture possible nonlinear relationships between the engineered features and the prediction target.

### Balanced Logistic Regression

A class-balanced Logistic Regression model was additionally evaluated.

Probability threshold tuning was performed using validation data to select a threshold based on balanced accuracy.

---

## 7. Model Evaluation

The models were evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Classification Report

ROC curves were also generated to compare model discrimination performance.

---

## 8. Feature Analysis

Feature-target correlations were examined.

The strongest individual linear relationship with the meaningful five-day target was relatively weak.

The largest absolute correlation was approximately:

**0.058 for Volatility_20**

This indicates that no individual engineered feature had a strong linear relationship with the target.

UP-versus-DOWN feature comparisons were also performed.

---

## 9. Five-Day Model Results

For the meaningful five-day target:

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Always-UP Baseline | 59.08% | — |
| Logistic Regression | 55.62% | 0.5611 |
| Random Forest | 51.18% | 0.5158 |
| Balanced Logistic + Tuned Threshold | 55.62% | 0.5611 |

The final balanced Logistic Regression model used a probability threshold of 0.51, selected using validation data based on balanced accuracy.

Final meaningful-target performance:

- Accuracy: 55.62%
- Balanced Accuracy: 53.57%
- Precision: 61.86%
- Recall: 64.85%
- F1 Score: 63.32%
- ROC-AUC: 0.5611

The model did not outperform the majority-class baseline in accuracy, but the ROC-AUC indicates modest predictive signal.
## 10. Interpretation

The results indicate that predicting short-term stock direction using the available historical technical features is difficult.

The meaningful five-day Logistic Regression model achieved an ROC-AUC of approximately 0.56, indicating only modest predictive discrimination.

However, its accuracy did not outperform the majority-class baseline.

Therefore, the project does not claim that the model can reliably predict stock movements.

Instead, the results demonstrate the importance of:

- Proper time-based evaluation
- Baseline comparison
- Validation and test-set separation
- Threshold tuning
- Multiple evaluation metrics
- Honest interpretation of model performance

---

## 11. Visualizations

The project generates the following visualizations:

- Historical closing price
- Daily returns
- Trading volume
- Random Forest feature importance
- Five-day ROC curve comparison

---

## 12. Generalization Testing

A secondary stock dataset was used to evaluate whether the modeling approach generalizes beyond the main AAPL dataset.

The secondary dataset evaluation was completed as part of the project pipeline.

---

## 13. Project Structure

```text
Stock_Market_Prediction/
│
├── stock_prediction.py
│
├── data/
│   ├── AAPL.csv
│   └── Stocks/
│
├── historical_closing_price.png
├── daily_returns.png
├── trading_volume.png
├── random_forest_feature_importance_5d.png
├── roc_curve_5d_comparison.png
│
├── five_day_feature_correlations.csv
└── five_day_feature_means.csv