# ============================================================
# Crop Yield Prediction — AI Farmer Decision Support System
# Dataset: Custom_Crops_yield_Historical_Dataset.csv
#          (50,765 real Indian agricultural records, 1966–2017)
# Stack: Python, Pandas, Scikit-learn, Matplotlib
# ============================================================
# HOW TO RUN:
#   1. Upload this .py file + CSV to Google Colab
#   2. Run all — no GPU needed, free tier works fine
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ============================================================
# STEP 1: Load Real Dataset
# ============================================================

print("="*65)
print("   CROP YIELD PREDICTION — AI Farmer Decision Support System")
print("="*65)

print("\n[INFO] Loading dataset...")
df = pd.read_csv('Custom_Crops_yield_Historical_Dataset.csv')
df.columns = df.columns.str.strip()

print(f"[INFO] Dataset loaded  : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"[INFO] Crops           : {list(df['Crop'].unique())}")
print(f"[INFO] States          : {df['State Name'].nunique()} Indian states")
print(f"[INFO] Year range      : {df['Year'].min()} — {df['Year'].max()}")
print(f"[INFO] Missing values  : {df.isnull().sum().sum()} (clean!)")

# ============================================================
# STEP 2: EDA Plots
# ============================================================

print("\n[EDA] Generating exploratory plots...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Crop Yield EDA — Indian Agricultural Data (1966–2017)',
             fontsize=14, fontweight='bold')

crop_colors = {'rice': '#3498db', 'maize': '#e74c3c',
               'chickpea': '#f39c12', 'cotton': '#9b59b6'}

# 1. Yield distribution
yield_clip = df[df['Yield_kg_per_ha'] < df['Yield_kg_per_ha'].quantile(0.99)]
axes[0,0].hist(yield_clip['Yield_kg_per_ha'], bins=50,
               color='#2ecc71', alpha=0.8, edgecolor='white')
axes[0,0].axvline(df['Yield_kg_per_ha'].median(), color='red', linestyle='--',
                  label=f"Median: {df['Yield_kg_per_ha'].median():.0f} kg/ha")
axes[0,0].set_title('Yield Distribution')
axes[0,0].set_xlabel('Yield (kg/ha)')
axes[0,0].set_ylabel('Count')
axes[0,0].legend(fontsize=8)

# 2. Median yield by crop
crop_med  = df.groupby('Crop')['Yield_kg_per_ha'].median().sort_values()
bar_cols  = [crop_colors.get(c, '#95a5a6') for c in crop_med.index]
bars = axes[0,1].barh(crop_med.index, crop_med.values, color=bar_cols, alpha=0.85)
axes[0,1].set_title('Median Yield by Crop')
axes[0,1].set_xlabel('Yield (kg/ha)')
for bar, val in zip(bars, crop_med.values):
    axes[0,1].text(val + 5, bar.get_y() + bar.get_height()/2,
                   f'{val:.0f}', va='center', fontsize=9)

# 3. Rainfall vs Yield coloured by crop
for crop in df['Crop'].unique():
    sub = df[df['Crop'] == crop]
    axes[0,2].scatter(sub['Rainfall_mm'],
                      sub['Yield_kg_per_ha'].clip(upper=sub['Yield_kg_per_ha'].quantile(0.99)),
                      alpha=0.15, s=4, label=crop, color=crop_colors.get(crop, 'grey'))
axes[0,2].set_title('Rainfall vs Yield')
axes[0,2].set_xlabel('Annual Rainfall (mm)')
axes[0,2].set_ylabel('Yield (kg/ha)')
axes[0,2].legend(fontsize=8, markerscale=3)

# 4. Yield trend over years
year_trend = df.groupby('Year')['Yield_kg_per_ha'].median()
axes[1,0].plot(year_trend.index, year_trend.values, color='#2c3e50', linewidth=2)
axes[1,0].fill_between(year_trend.index, year_trend.values, alpha=0.2, color='#2c3e50')
axes[1,0].set_title('Yield Trend (1966–2017)')
axes[1,0].set_xlabel('Year')
axes[1,0].set_ylabel('Median Yield (kg/ha)')

# 5. Temperature vs Yield
axes[1,1].scatter(df['Temperature_C'],
                  df['Yield_kg_per_ha'].clip(upper=df['Yield_kg_per_ha'].quantile(0.99)),
                  alpha=0.1, s=4, color='#e74c3c')
axes[1,1].set_title('Temperature vs Yield')
axes[1,1].set_xlabel('Temperature (°C)')
axes[1,1].set_ylabel('Yield (kg/ha)')

# 6. Top 10 states by yield
state_med = df.groupby('State Name')['Yield_kg_per_ha'].median().sort_values(ascending=False).head(10)
axes[1,2].barh(state_med.index[::-1], state_med.values[::-1], color='#1abc9c', alpha=0.85)
axes[1,2].set_title('Top 10 States by Yield')
axes[1,2].set_xlabel('Median Yield (kg/ha)')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("[EDA] Saved 'eda_plots.png'")

# ============================================================
# STEP 3: Feature Engineering
# ============================================================

print("\n[PREPROCESSING] Engineering features...")

le_crop  = LabelEncoder()
le_state = LabelEncoder()
le_dist  = LabelEncoder()
df['Crop_enc']  = le_crop.fit_transform(df['Crop'])
df['State_enc'] = le_state.fit_transform(df['State Name'])
df['Dist_enc']  = le_dist.fit_transform(df['Dist Name'])

# NOTE: N_req_kg_per_ha / P_req / K_req columns are calculated FROM yield
# in the dataset (not real farmer inputs) — excluded to avoid data leakage.
# We only use inputs a farmer would actually know before growing a crop.

df['Temp_deviation']    = abs(df['Temperature_C'] - 25)     # deviation from optimal 25°C
df['Rain_per_humidity'] = df['Rainfall_mm'] / (df['Humidity_%'] + 1)
df['Solar_temp_index']  = df['Solar_Radiation_MJ_m2_day'] * df['Temperature_C']
df['Decade']            = (df['Year'] // 10) * 10

print("[PREPROCESSING] Engineered: Temp_deviation, Rain_per_humidity, Solar_temp_index, Decade")

feature_cols = [
    'Rainfall_mm', 'Temperature_C', 'Humidity_%',
    'Wind_Speed_m_s', 'Solar_Radiation_MJ_m2_day',
    'pH', 'Area_ha', 'Year',
    'Temp_deviation', 'Rain_per_humidity', 'Solar_temp_index', 'Decade',
    'Crop_enc', 'State_enc', 'Dist_enc'
]

X = df[feature_cols]
y = df['Yield_kg_per_ha'].clip(upper=df['Yield_kg_per_ha'].quantile(0.99))

print(f"[PREPROCESSING] Features: {len(feature_cols)} | Samples: {len(X):,}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"[PREPROCESSING] Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# ============================================================
# STEP 4: Train Multiple Models
# ============================================================

print(f"\n[TRAINING] Fitting models...\n")
print(f"{'Model':<25} | {'R² Score':>9} | {'MAE (kg/ha)':>12} | {'RMSE':>10}")
print("-"*62)

def make_pipe(model):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
        ('model',   model)
    ])

models = {
    'Linear Regression':  make_pipe(LinearRegression()),
    'Ridge Regression':   make_pipe(Ridge(alpha=10.0)),
    'Decision Tree':      make_pipe(DecisionTreeRegressor(max_depth=10, random_state=42)),
    'Random Forest':      make_pipe(RandomForestRegressor(n_estimators=100, max_depth=15,
                                                          min_samples_leaf=3,
                                                          random_state=42, n_jobs=-1)),
    'Gradient Boosting':  make_pipe(GradientBoostingRegressor(n_estimators=150,
                                                               learning_rate=0.1,
                                                               max_depth=6,
                                                               random_state=42)),
}

results = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2   = r2_score(y_test, preds)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse, 'pipe': pipe, 'preds': preds}
    print(f"  {name:<23} | {r2*100:>8.2f}% | {mae:>12.1f} | {rmse:>10.1f}")

# ============================================================
# STEP 5: Best Model + Cross Validation
# ============================================================

best_name   = max(results, key=lambda k: results[k]['R2'])
best        = results[best_name]
y_pred_best = best['preds']

print("\n" + "="*62)
print(f"  BEST MODEL : {best_name}")
print(f"  R² Score   : {best['R2']*100:.2f}%")
print(f"  MAE        : {best['MAE']:.2f} kg/ha")
print(f"  RMSE       : {best['RMSE']:.2f} kg/ha")
print("="*62)

print(f"\n[CV] 5-fold cross-validation on {best_name}...")
cv = cross_val_score(best['pipe'], X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
print(f"[CV] Fold scores : {[f'{s*100:.1f}%' for s in cv]}")
print(f"[CV] Mean R²     : {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")

# ============================================================
# STEP 6: Feature Importance
# ============================================================

final_model = best['pipe'].named_steps['model']
if hasattr(final_model, 'feature_importances_'):
    feat_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': final_model.feature_importances_
    }).sort_values('Importance', ascending=True).tail(12)

    plt.figure(figsize=(10, 6))
    imp_colors = ['#e74c3c' if v > feat_df['Importance'].quantile(0.75) else '#3498db'
                  for v in feat_df['Importance']]
    plt.barh(feat_df['Feature'], feat_df['Importance'], color=imp_colors, alpha=0.85)
    plt.title(f'Feature Importances — {best_name}', fontsize=13, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\n[FEATURES] Top 5 predictors:")
    for _, row in feat_df.tail(5).iloc[::-1].iterrows():
        print(f"   {row['Feature']:30s}: {row['Importance']:.4f}")

# ============================================================
# STEP 7: Evaluation Plots
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Model Evaluation — {best_name}', fontsize=13, fontweight='bold')

axes[0].scatter(y_test, y_pred_best, alpha=0.15, s=6, color='#3498db')
lim = min(y_test.max(), y_pred_best.max())
axes[0].plot([0, lim], [0, lim], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Yield (kg/ha)')
axes[0].set_ylabel('Predicted Yield (kg/ha)')
axes[0].set_title(f'Actual vs Predicted  |  R² = {best["R2"]*100:.2f}%', fontweight='bold')
axes[0].legend()

residuals = y_test.values - y_pred_best
axes[1].scatter(y_pred_best, residuals, alpha=0.15, s=6, color='#e74c3c')
axes[1].axhline(0, color='black', linestyle='--', lw=1.5)
axes[1].set_xlabel('Predicted Yield (kg/ha)')
axes[1].set_ylabel('Residuals (kg/ha)')
axes[1].set_title('Residual Analysis', fontweight='bold')

plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.show()

# Model comparison
summary_df = pd.DataFrame({
    'Model': list(results.keys()),
    'R2':   [results[m]['R2']*100 for m in results],
    'MAE':  [results[m]['MAE'] for m in results]
}).sort_values('R2', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Model Comparison', fontsize=13, fontweight='bold')
bar_clr = ['#f39c12' if m == best_name else '#95a5a6' for m in summary_df['Model']]

b1 = axes[0].bar(summary_df['Model'], summary_df['R2'], color=bar_clr, alpha=0.9, edgecolor='black')
axes[0].set_ylabel('R² Score (%)')
axes[0].set_title('R² Score (higher = better)')
axes[0].set_xticklabels(summary_df['Model'], rotation=15, ha='right')
for bar, val in zip(b1, summary_df['R2']):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

b2 = axes[1].bar(summary_df['Model'], summary_df['MAE'], color=bar_clr, alpha=0.9, edgecolor='black')
axes[1].set_ylabel('MAE kg/ha (lower = better)')
axes[1].set_title('Mean Absolute Error')
axes[1].set_xticklabels(summary_df['Model'], rotation=15, ha='right')
for bar, val in zip(b2, summary_df['MAE']):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.0f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("[OUTPUT] All plots saved.")

# ============================================================
# STEP 8: AI Farmer Recommendation Engine
# ============================================================

print("\n" + "="*65)
print("   AI FARMER RECOMMENDATION ENGINE")
print("="*65)

def farmer_recommendation(crop, state, rainfall, temperature,
                           humidity, ph, area, year=2024,
                           wind=2.0, solar=18):
    """
    Takes real farm conditions as input.
    Returns predicted yield + actionable advice + govt schemes.
    This is the core of the farmer decision support system.
    """
    try:
        crop_enc  = le_crop.transform([crop.lower()])[0]
    except:
        print(f"  [WARN] Crop '{crop}' not found. Available: {list(le_crop.classes_)}")
        crop_enc = 0
    try:
        state_enc = le_state.transform([state])[0]
    except:
        state_enc = 0

    dist_enc       = 0
    temp_dev       = abs(temperature - 25)
    rain_humid     = rainfall / (humidity + 1)
    solar_temp_idx = solar * temperature
    decade         = (year // 10) * 10

    row = pd.DataFrame([{
        'Rainfall_mm': rainfall, 'Temperature_C': temperature,
        'Humidity_%': humidity, 'Wind_Speed_m_s': wind,
        'Solar_Radiation_MJ_m2_day': solar, 'pH': ph,
        'Area_ha': area, 'Year': year,
        'Temp_deviation': temp_dev, 'Rain_per_humidity': rain_humid,
        'Solar_temp_index': solar_temp_idx, 'Decade': decade,
        'Crop_enc': crop_enc, 'State_enc': state_enc, 'Dist_enc': dist_enc
    }])

    predicted_yield = best['pipe'].predict(row)[0]
    crop_median     = df[df['Crop'] == crop.lower()]['Yield_kg_per_ha'].median()
    perf            = (predicted_yield / crop_median - 1) * 100

    print(f"\n{'─'*58}")
    print(f"  📋 FARM ANALYSIS REPORT")
    print(f"{'─'*58}")
    print(f"  Crop  : {crop.title():15s}  State : {state}")
    print(f"  Area  : {area} ha           Year  : {year}")
    print(f"\n  🌾 Predicted Yield : {predicted_yield:,.0f} kg/ha")
    print(f"  📊 Historical Avg  : {crop_median:,.0f} kg/ha")
    tag = f"+{perf:.1f}% above average ✅" if perf >= 0 else f"{perf:.1f}% below average ⚠️"
    print(f"  📈 Performance     : {tag}")

    print(f"\n  💡 RECOMMENDATIONS:")

    # pH advice
    if ph < 5.5:
        print(f"  🔴 pH {ph} — very acidic. Apply agricultural lime immediately.")
    elif ph < 6.5:
        print(f"  🟡 pH {ph} — slightly acidic. Lime recommended.")
    elif ph > 8.0:
        print(f"  🔴 pH {ph} — too alkaline. Add sulfur or organic compost.")
    else:
        print(f"  🟢 pH {ph} — optimal ✅")

    # Rainfall advice
    if rainfall < 400:
        print(f"  🔴 Rainfall {rainfall}mm — low. Drip/sprinkler irrigation recommended.")
    elif rainfall > 1800:
        print(f"  🟡 Rainfall {rainfall}mm — high. Ensure proper field drainage.")
    else:
        print(f"  🟢 Rainfall {rainfall}mm — adequate ✅")

    # Temperature advice
    if temperature > 38:
        print(f"  🔴 {temperature}°C — heat stress risk. Use heat-tolerant variety.")
    elif temperature < 12:
        print(f"  🔴 {temperature}°C — frost risk. Use mulching to protect roots.")
    else:
        print(f"  🟢 Temperature {temperature}°C — safe range ✅")

    # Crop-specific fertilizer tip
    tips = {
        'rice':     "Apply urea in 3 splits — basal, tillering, panicle initiation.",
        'maize':    "Apply DAP at sowing + urea top-dress at knee height.",
        'chickpea': "Low N needed — chickpea fixes its own nitrogen. Focus on P and K.",
        'cotton':   "High K demand — apply MOP (Muriate of Potash) at boll formation."
    }
    print(f"\n  🌱 FERTILIZER TIP:")
    print(f"     {tips.get(crop.lower(), 'Follow state agriculture department guidelines.')}")

    print(f"\n  🏛️  GOVT SCHEMES TO EXPLORE:")
    print(f"     • PM-KISAN          — ₹6,000/year direct income support")
    print(f"     • Kisan Credit Card — Crop loans at 4% interest rate")
    print(f"     • PM Fasal Bima     — Insurance against drought/flood/pest")
    print(f"     • SMAM Scheme       — 50–80% subsidy on farm equipment")
    print(f"     • eNAM Portal       — Sell produce online at best price")
    print(f"{'─'*58}")
    return predicted_yield

# ============================================================
# STEP 9: Demo — 4 Farmer Scenarios
# ============================================================

print("\n[DEMO] Running sample farmer advisory queries...")

farmer_recommendation('rice',     'Punjab',      rainfall=950, temperature=28,
                      humidity=70, ph=6.8, area=3.5)

farmer_recommendation('cotton',   'Maharashtra', rainfall=580, temperature=34,
                      humidity=55, ph=7.3, area=5.0)

farmer_recommendation('maize',    'Karnataka',   rainfall=780, temperature=26,
                      humidity=68, ph=6.2, area=2.5)

farmer_recommendation('chickpea', 'Rajasthan',   rainfall=320, temperature=22,
                      humidity=40, ph=7.8, area=4.0)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "="*65)
print("  PROJECT COMPLETE — SUMMARY")
print("="*65)
print(f"  Dataset     : 50,765 real Indian agricultural records (1966–2017)")
print(f"  Best Model  : {best_name}")
print(f"  R² Score    : {best['R2']*100:.2f}%")
print(f"  MAE         : {best['MAE']:.2f} kg/ha")
print(f"  Plots saved : eda_plots.png | feature_importance.png")
print(f"                actual_vs_predicted.png | model_comparison.png")
print("="*65)
