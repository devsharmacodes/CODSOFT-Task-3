"""
Sales Prediction using Machine Learning
Dataset: Advertising (TV, Radio, Newspaper) → Sales
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load Data ─────────────────────────────────────────────────────────────
df = pd.read_csv(r'C:\Users\as330\OneDrive\Desktop\GIT\advertising.csv')
print("=" * 60)
print("SALES PREDICTION - ADVERTISING DATASET")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nStatistical summary:\n{df.describe()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# ── 2. EDA Plots ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Exploratory Data Analysis - Advertising Dataset', fontsize=16, fontweight='bold')

colors = ['#4C72B0', '#DD8452', '#55A868']
features = ['TV', 'Radio', 'Newspaper']

# Scatter plots
for i, (feat, col) in enumerate(zip(features, colors)):
    axes[0, i].scatter(df[feat], df['Sales'], alpha=0.6, color=col, edgecolors='white', linewidth=0.5)
    axes[0, i].set_xlabel(f'{feat} Advertising Budget ($000s)', fontsize=11)
    axes[0, i].set_ylabel('Sales (Units)', fontsize=11)
    axes[0, i].set_title(f'{feat} vs Sales', fontsize=12, fontweight='bold')
    # Trend line
    z = np.polyfit(df[feat], df['Sales'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[feat].min(), df[feat].max(), 100)
    axes[0, i].plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)

# Correlation heatmap
corr = df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 0],
            square=True, cbar_kws={'shrink': 0.8})
axes[1, 0].set_title('Correlation Matrix', fontsize=12, fontweight='bold')

# Distribution of Sales
axes[1, 1].hist(df['Sales'], bins=20, color='#4C72B0', edgecolor='white', alpha=0.8)
axes[1, 1].set_xlabel('Sales', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Sales Distribution', fontsize=12, fontweight='bold')

# Feature distributions
df[features].plot(kind='box', ax=axes[1, 2], patch_artist=True,
                  boxprops=dict(facecolor='#4C72B0', alpha=0.7))
axes[1, 2].set_title('Feature Budget Distributions', fontsize=12, fontweight='bold')
axes[1, 2].set_ylabel('Budget ($000s)', fontsize=11)

plt.tight_layout()
plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-3\eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ EDA plots saved.")

# ── 3. Feature Engineering & Split ───────────────────────────────────────────
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ── 4. Train Models ───────────────────────────────────────────────────────────
models = {
    'Linear Regression':     LinearRegression(),
    'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting':     GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

for name, model in models.items():
    if name == 'Linear Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    results[name] = {'RMSE': rmse, 'MAE': mae, 'R²': r2, 'predictions': y_pred}

    print(f"\n{name}")
    print(f"  R²   : {r2:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")

# Best model
best_model_name = max(results, key=lambda k: results[k]['R²'])
print(f"\n✓ Best model: {best_model_name} (R² = {results[best_model_name]['R²']:.4f})")

# ── 5. Model Comparison Plot ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold')

metrics = ['R²', 'RMSE', 'MAE']
bar_colors = ['#4C72B0', '#DD8452', '#55A868']

for ax, metric in zip(axes, metrics):
    vals = [results[m][metric] for m in results]
    bars = ax.bar(results.keys(), vals, color=bar_colors, edgecolor='white', linewidth=0.8)
    ax.set_title(metric, fontsize=13, fontweight='bold')
    ax.set_ylabel(metric)
    ax.tick_params(axis='x', rotation=15)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-3\model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Model comparison plot saved.")

# ── 6. Actual vs Predicted (best model) ──────────────────────────────────────
best_preds = results[best_model_name]['predictions']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Best Model: {best_model_name}', fontsize=14, fontweight='bold')

# Scatter
axes[0].scatter(y_test, best_preds, alpha=0.7, color='#4C72B0', edgecolors='white')
lims = [min(y_test.min(), best_preds.min()) - 1, max(y_test.max(), best_preds.max()) + 1]
axes[0].plot(lims, lims, 'r--', linewidth=2, label='Perfect prediction')
axes[0].set_xlabel('Actual Sales', fontsize=12)
axes[0].set_ylabel('Predicted Sales', fontsize=12)
axes[0].set_title('Actual vs Predicted', fontsize=13, fontweight='bold')
axes[0].legend()

# Residuals
residuals = y_test.values - best_preds
axes[1].scatter(best_preds, residuals, alpha=0.7, color='#DD8452', edgecolors='white')
axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Predicted Sales', fontsize=12)
axes[1].set_ylabel('Residuals', fontsize=12)
axes[1].set_title('Residual Plot', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-3\actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Actual vs Predicted plot saved.")

# ── 7. Feature Importance (Random Forest) ────────────────────────────────────
rf_model = models['Random Forest']
importances = rf_model.feature_importances_
feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(feat_df['Feature'], feat_df['Importance'], color=['#55A868', '#DD8452', '#4C72B0'])
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Feature Importance (Random Forest)', fontsize=13, fontweight='bold')
for bar, val in zip(bars, feat_df['Importance']):
    ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-3\feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Feature importance plot saved.")

# ── 8. Sample Predictions ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS (Gradient Boosting)")
print("=" * 60)
gb_model = models['Gradient Boosting']
samples = pd.DataFrame({
    'TV':        [200, 50,  100, 250],
    'Radio':     [30,  10,  40,  45],
    'Newspaper': [20,  5,   15,  50]
})
sample_preds = gb_model.predict(samples)
samples['Predicted_Sales'] = sample_preds.round(2)
print(samples.to_string(index=False))

print("\n✓ All outputs saved to C:\\Users\\as330\\OneDrive\\Desktop\\GIT\\CODSOFT-Task-3\\")
