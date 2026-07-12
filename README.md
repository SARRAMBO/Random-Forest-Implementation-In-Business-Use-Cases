# Random-Forest-Implementation-In-Business-Use-Cases

# 🌳 Machine Learning Pipelines: Classification & Regression

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Modern-orange.svg)
![Pandas](https://img.shields.io/badge/Pandas-Data_Manipulation-green.svg)

## 📖 Overview
This repository contains end-to-end implementations of machine learning pipelines for two distinct business problems: a **Classification** task and a **Regression** task. The project heavily focuses on data preprocessing, feature engineering, pipeline building using `ColumnTransformer`, and hyperparameter tuning using `RandomizedSearchCV` to optimize Tree-Based models. 

---

## 💼 Project 1: Travel Package Purchase Prediction (Classification)

### 🎯 Problem Statement
"Trips & Travel.Com" wants to launch a new "Wellness Tourism Package". Currently, random marketing outreach results in high costs. The goal is to predict which customers are most likely to purchase the new package based on historical data, allowing for targeted and efficient marketing.

### 🛠️ Data Preprocessing & Feature Engineering
* **Dataset:** 4,888 customer records across 20 features.
* **Imputation:** Handled missing values by imputing the median for continuous features (Age, DurationOfPitch, MonthlyIncome) and the mode for discrete/categorical features.
* **Feature Engineering:** Created a new feature `TotalVisiting` by combining `NumberOfPersonVisiting` and `NumberOfChildrenVisiting` to reduce dimensionality.
* **Encoding & Scaling:** Utilized `ColumnTransformer` to apply `OneHotEncoder` on categorical features and `StandardScaler` on numerical features to prevent data leakage.

### 🚀 Model Evaluation & Business Strategy
Because missing out on a potential buyer (False Negative) is costly for the campaign, **Recall** was heavily emphasized alongside the ROC AUC score.
* **Algorithms Tested:** KNN, SVC, Logistic Regression, Decision Tree, Random Forest.
* **Winner:** **Tuned Random Forest Classifier** (1000 estimators, max depth 20).
* **Final Performance (Test Set):**
  * **Accuracy:** 92.54%
  * **Precision:** 96.83%
  * **ROC AUC:** 0.8168

---

## 🚗 Project 2: Used Car Price Prediction (Regression)

### 🎯 Problem Statement
Using data scraped from CarDekho, the objective is to build a regression model that accurately predicts the selling price of a used car based on its specifications. This tool can be used to offer dynamic pricing suggestions to sellers based on current market conditions.

### 🛠️ Data Preprocessing & Advanced Encoding
* **Dataset:** 15,411 rows and 13 columns (Features: vehicle_age, km_driven, fuel_type, transmission, mileage, engine, max_power, etc.).
* **Handling High Cardinality:** The `model` feature contained 120 unique car models. The top 5 models were kept, and the rest were grouped into an "Others" category.
* **Pipeline Construction:** * High-cardinality categoricals: **Target Encoding** (`TargetEncoder`).
  * Low-cardinality categoricals: **One-Hot Encoding** (`OneHotEncoder`).
  * Continuous features: **Standard Scaling** (`StandardScaler`).

### 🚀 Model Evaluation
* **Algorithms Tested:** Linear Regression, Lasso, Ridge, K-Neighbors, Decision Tree, Random Forest.
* **Winner:** **Tuned Random Forest Regressor**.
* **Final Performance (Test Set):**
  * **R² Score:** 0.8441 (Explains ~84% of the variance in car prices)
  * **RMSE:** 307,918.22
  * **MAE:** 104,054.79

---

## 💡 Key Takeaways
1. **Pipelines are Powerful:** By wrapping transformations in scikit-learn's `ColumnTransformer`, we avoided data leakage and kept the codebase clean.
2. **Target Encoding:** Proved highly effective for managing categorical features with a large number of unique values (like Car Models) without creating massive, sparse matrices.
3. **Hyperparameter Tuning:** Utilizing `RandomizedSearchCV` allowed for efficient traversal of the parameter grid, significantly boosting the performance of the baseline tree models.

## 💻 Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn, Plotly
* **Machine Learning:** Scikit-Learn (Ensembles, Linear Models, SVM, Preprocessing)
