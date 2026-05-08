# 📈 Sales Prediction using Machine Learning

A complete machine learning pipeline to predict product sales based on advertising budgets across **TV**, **Radio**, and **Newspaper** channels.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Visualizations](#visualizations)
- [Sample Predictions](#sample-predictions)
- [Key Insights](#key-insights)

---

## Overview

This project applies supervised machine learning regression techniques to forecast sales from advertising spend. By understanding how advertising budgets influence sales, businesses can:

- Allocate marketing budgets more effectively
- Identify the most impactful advertising channels
- Forecast sales outcomes before committing spend

---

## Dataset

**File:** `advertising.csv`  
**Source:** Classic Advertising dataset (200 observations)

| Column      | Description                          | Unit       |
|-------------|--------------------------------------|------------|
| `TV`        | TV advertising budget                | $000s      |
| `Radio`     | Radio advertising budget             | $000s      |
| `Newspaper` | Newspaper advertising budget         | $000s      |
| `Sales`     | Product sales (target variable)      | Units      |

### Statistical Summary

| Statistic | TV     | Radio  | Newspaper | Sales  |
|-----------|--------|--------|-----------|--------|
| Count     | 200    | 200    | 200       | 200    |
| Mean      | 147.04 | 23.26  | 30.55     | 15.13  |
| Std Dev   | 85.85  | 14.85  | 21.78     | 5.28   |
| Min       | 0.70   | 0.00   | 0.30      | 1.60   |
| Max       | 296.40 | 49.60  | 114.00    | 27.00  |

**No missing values** in the dataset.

---

## Project Structure

```
sales-prediction/
│
├── advertising.csv            # Raw dataset
├── sales_prediction.py        # Main ML pipeline script
├── README.md                  # This file
│
└── outputs/
    ├── eda_plots.png           # Exploratory Data Analysis charts
    ├── model_comparison.png    # Side-by-side model metric comparison
    ├── actual_vs_predicted.png # Best model: actual vs predicted + residuals
    └── feature_importance.png  # Random Forest feature importances
```

---

## Installation

### Prerequisites

- Python 3.8+
- pip

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Usage

```bash
python sales_prediction.py
```

The script will:
1. Load and explore the dataset
2. Generate EDA visualizations
3. Train three regression models
4. Evaluate and compare model performance
5. Save all plots to the `outputs/` folder
6. Print sample predictions

---

## Models

Three regression algorithms are trained and compared:

### 1. Linear Regression
- Baseline model using scaled features
- Fast, interpretable
- Assumes linear relationship between features and target

### 2. Random Forest Regressor
- Ensemble of 100 decision trees
- Handles non-linear relationships
- Provides feature importance scores

### 3. Gradient Boosting Regressor
- Sequential ensemble method
- Optimizes residuals at each step
- Generally highest accuracy

**Train/Test Split:** 80% / 20% (160 train, 40 test samples), `random_state=42`

---

## Results

| Model               | R² Score | RMSE   | MAE    |
|---------------------|----------|--------|--------|
| Linear Regression   | 0.9059   | 1.7052 | 1.2748 |
| Random Forest       | 0.9535   | 1.1989 | 0.9180 |
| **Gradient Boosting** | **0.9594** | **1.1204** | **0.8301** |

> ✅ **Best Model: Gradient Boosting** — R² = **0.9594**, meaning ~96% of variance in sales is explained by the advertising budgets.

---

## Visualizations

### EDA Plots (`eda_plots.png`)
- Scatter plots of each feature vs Sales with trend lines
- Correlation heatmap
- Sales distribution histogram
- Feature budget box plots

### Model Comparison (`model_comparison.png`)
- Bar charts comparing R², RMSE, and MAE across all three models

### Actual vs Predicted (`actual_vs_predicted.png`)
- Scatter plot of true vs predicted values (best model)
- Residual plot to check prediction errors

### Feature Importance (`feature_importance.png`)
- Horizontal bar chart showing each feature's contribution (Random Forest)

---

## Sample Predictions

Using the best model (Gradient Boosting):

| TV ($000s) | Radio ($000s) | Newspaper ($000s) | Predicted Sales |
|-----------|--------------|------------------|-----------------|
| 200       | 30           | 20               | 18.63           |
| 50        | 10           | 5                | 10.02           |
| 100       | 40           | 15               | 14.40           |
| 250       | 45           | 50               | 24.56           |

---

## Key Insights

1. **TV advertising** has the strongest correlation with sales, making it the most impactful channel.
2. **Radio advertising** is the second most influential feature.
3. **Newspaper advertising** has the weakest correlation — reallocating its budget to TV/Radio may improve returns.
4. **Gradient Boosting** outperforms all other models with ~96% accuracy (R²).
5. The residual plot shows no systematic bias — the model generalizes well.

---

## Technologies Used

| Library       | Purpose                              |
|---------------|--------------------------------------|
| `pandas`      | Data loading and manipulation        |
| `numpy`       | Numerical operations                 |
| `matplotlib`  | Base plotting                        |
| `seaborn`     | Statistical visualizations           |
| `scikit-learn`| ML models, preprocessing, metrics   |

---

## License

This project is open-source and available under the [MIT License](LICENSE).
