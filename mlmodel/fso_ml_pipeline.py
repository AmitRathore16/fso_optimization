
# =============================================================
# FSO COMMUNICATION SYSTEM OPTIMIZER — Complete ML Pipeline
# =============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, time, joblib, os
warnings.filterwarnings('ignore')

from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               RandomForestClassifier)
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                      RandomizedSearchCV, cross_val_score)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_auc_score, roc_curve)
from xgboost import XGBRegressor, XGBClassifier

# ─────────────────────────────────────────────────────────────
# STEP 1 — DATA LOADING AND PREPROCESSING
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1 — DATA LOADING AND PREPROCESSING")
print("="*60)

# Load dataset (tab-separated XLS saved as text)
df = pd.read_csv('DATA1.xls', sep='\t', on_bad_lines='skip')
print(f"Raw shape after load: {df.shape}")
print(f"Columns detected: {df.columns.tolist()}")

# Assign column names robustly
expected_cols = ['Modulation','Attenuation','Gain','BeamDiv',
                 'Distance','QFactor','BER','RxPower']
if df.shape[1] == 9:
    df.columns = expected_cols + ['extra']
    df = df.drop('extra', axis=1)
elif df.shape[1] == 8:
    df.columns = expected_cols
else:
    # Try to use first 8 columns
    df = df.iloc[:, :8]
    df.columns = expected_cols

print(f"Dataset shape after column assignment: {df.shape}")

# Convert numeric columns
for col in ['Attenuation','Gain','BeamDiv','Distance','QFactor','BER','RxPower']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Handle missing / bad data
df['QFactor'] = df['QFactor'].replace(0, np.nan)
df = df.dropna(subset=['QFactor'])
df = df[df['QFactor'] > 0].reset_index(drop=True)
print(f"Shape after dropping invalid QFactor rows: {df.shape}")

# Encode Modulation: OOK=0, BPSK=1, DPSK=2
mod_map = {'OOK': 0, 'BPSK': 1, 'DPSK': 2,
           'ook': 0, 'bpsk': 1, 'dpsk': 2}
df['Modulation_enc'] = df['Modulation'].map(mod_map)
df = df.dropna(subset=['Modulation_enc'])
df['Modulation_enc'] = df['Modulation_enc'].astype(int)

# Feature engineering
df['Link_Budget'] = df['Gain'] - (df['Attenuation'] * df['Distance'])
df['Q_Class']    = (df['QFactor'] >= 6).astype(int)
df['BER']        = df['BER'].replace(0, 1e-40)
df['log_BER']    = np.log10(df['BER'].clip(lower=1e-40))

print(f"\nClass distribution (Q>=6 vs Q<6):")
print(df['Q_Class'].value_counts())

print(f"\nFeature correlations with QFactor:")
num_cols = ['Modulation_enc','Gain','BeamDiv','Distance','Attenuation',
            'Link_Budget','QFactor']
print(df[num_cols].corr()['QFactor'].sort_values(ascending=False).to_string())

# Define features and targets
FEATURES = ['Modulation_enc','Gain','BeamDiv','Distance','Attenuation']
X = df[FEATURES].values
y_reg = df['QFactor'].values
y_cls = df['Q_Class'].values

# Stratified train/test split by Modulation
X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
    X, y_reg, y_cls, test_size=0.2, random_state=42,
    stratify=df['Modulation_enc'])

# Feature scaling
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\nTrain size: {X_train_s.shape}, Test size: {X_test_s.shape}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — TRAIN MULTIPLE ML MODELS
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2 — TRAINING MODELS")
print("="*60)

reg_models = {
    'Random Forest':    RandomForestRegressor(n_estimators=200, max_depth=None,
                            min_samples_split=2, random_state=42, n_jobs=-1),
    'XGBoost':          XGBRegressor(n_estimators=200, learning_rate=0.1,
                            max_depth=6, random_state=42,
                            eval_metric='rmse', verbosity=0),
    'Gradient Boosting':GradientBoostingRegressor(n_estimators=200,
                            learning_rate=0.1, max_depth=4, random_state=42),
    'SVR':              SVR(kernel='rbf', C=100, epsilon=0.1),
    'MLP Regressor':    MLPRegressor(hidden_layer_sizes=(128,64,32),
                            activation='relu', max_iter=500, random_state=42),
    'KNN Regressor':    KNeighborsRegressor(n_neighbors=5),
    'Decision Tree':    DecisionTreeRegressor(max_depth=10, random_state=42),
}

cls_models = {
    'RF Classifier':   RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    'XGB Classifier':  XGBClassifier(n_estimators=200, random_state=42,
                           eval_metric='logloss', verbosity=0),
    'Logistic Reg':    LogisticRegression(max_iter=1000, random_state=42),
    'SVM Classifier':  SVC(kernel='rbf', C=100, probability=True, random_state=42),
}

reg_results  = []
trained_regs = {}

for name, model in reg_models.items():
    print(f"  Training {name}...", end=' ', flush=True)
    t0 = time.time()
    model.fit(X_train_s, yr_train)
    elapsed = time.time() - t0
    preds = model.predict(X_test_s)
    mae  = mean_absolute_error(yr_test, preds)
    rmse = np.sqrt(mean_squared_error(yr_test, preds))
    r2   = r2_score(yr_test, preds)
    mask = yr_test != 0
    mape = np.mean(np.abs((yr_test[mask] - preds[mask]) / yr_test[mask])) * 100
    reg_results.append({'Model': name, 'MAE': round(mae,4), 'RMSE': round(rmse,4),
                        'R2': round(r2,4), 'MAPE%': round(mape,2),
                        'Train_Time_s': round(elapsed,2)})
    trained_regs[name] = (model, preds)
    print(f"R²={r2:.4f}  time={elapsed:.1f}s")

cls_results  = []
trained_cls  = {}

for name, model in cls_models.items():
    print(f"  Training {name}...", end=' ', flush=True)
    t0 = time.time()
    model.fit(X_train_s, yc_train)
    elapsed = time.time() - t0
    preds = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)[:,1]
    acc   = accuracy_score(yc_test, preds)
    prec  = precision_score(yc_test, preds, zero_division=0)
    rec   = recall_score(yc_test, preds, zero_division=0)
    f1    = f1_score(yc_test, preds, zero_division=0)
    auc   = roc_auc_score(yc_test, proba)
    cls_results.append({'Model': name, 'Accuracy': round(acc,4),
                        'Precision': round(prec,4), 'Recall': round(rec,4),
                        'F1': round(f1,4), 'ROC_AUC': round(auc,4),
                        'Train_Time_s': round(elapsed,2)})
    trained_cls[name] = (model, preds, proba)
    print(f"Acc={acc:.4f}  AUC={auc:.4f}  time={elapsed:.1f}s")

# ─────────────────────────────────────────────────────────────
# STEP 3 — MODEL EVALUATION & PLOTS
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3 — MODEL EVALUATION")
print("="*60)

reg_df = pd.DataFrame(reg_results).sort_values('R2', ascending=False)
print("\nREGRESSION MODEL COMPARISON (sorted by R²):")
print(reg_df.to_string(index=False))

cls_df = pd.DataFrame(cls_results).sort_values('ROC_AUC', ascending=False)
print("\nCLASSIFICATION MODEL COMPARISON (sorted by AUC):")
print(cls_df.to_string(index=False))

best_reg_name = reg_df.iloc[0]['Model']
best_model, best_preds = trained_regs[best_reg_name]
print(f"\nBest regression model: {best_reg_name}")

os.makedirs('plots', exist_ok=True)

# Plot 1 — Actual vs Predicted
fig, ax = plt.subplots(figsize=(7,6))
ax.scatter(yr_test, best_preds, alpha=0.4, s=15, color='steelblue')
lims = [min(yr_test.min(), best_preds.min()), max(yr_test.max(), best_preds.max())]
ax.plot(lims, lims, 'r--', lw=2, label='Perfect fit')
ax.set_xlabel('Actual Q Factor'); ax.set_ylabel('Predicted Q Factor')
ax.set_title(f'Actual vs Predicted — {best_reg_name}')
ax.legend(); plt.tight_layout()
plt.savefig('plots/actual_vs_predicted.png', dpi=150); plt.close()
print("Saved: plots/actual_vs_predicted.png")

# Plot 2 — Residuals
residuals = yr_test - best_preds
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(best_preds, residuals, alpha=0.4, s=15, color='coral')
axes[0].axhline(0, color='k', lw=2, ls='--')
axes[0].set_xlabel('Predicted Q'); axes[0].set_ylabel('Residual')
axes[0].set_title('Residual Plot')
axes[1].hist(residuals, bins=50, color='steelblue', edgecolor='white')
axes[1].set_xlabel('Residual'); axes[1].set_title('Residual Distribution')
plt.tight_layout()
plt.savefig('plots/residuals.png', dpi=150); plt.close()
print("Saved: plots/residuals.png")

# Plot 3 — Feature Importance
if hasattr(best_model, 'feature_importances_'):
    fi = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7,5))
    fi.plot(kind='barh', ax=ax, color='teal')
    ax.set_title(f'Feature Importance — {best_reg_name}')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png', dpi=150); plt.close()
    print("Saved: plots/feature_importance.png")
    print("\nFeature Importance Ranking:")
    print(fi.sort_values(ascending=False).to_string())

# Plot 4 — Confusion Matrix (best classifier)
best_cls_name = cls_df.iloc[0]['Model']
best_cls_model, best_cls_preds, best_cls_proba = trained_cls[best_cls_name]
cm = confusion_matrix(yc_test, best_cls_preds)
fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Q<6','Q>=6'], yticklabels=['Q<6','Q>=6'])
ax.set_title(f'Confusion Matrix — {best_cls_name}')
ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('plots/confusion_matrix.png', dpi=150); plt.close()
print("Saved: plots/confusion_matrix.png")

# Plot 5 — ROC Curves
fig, ax = plt.subplots(figsize=(7,6))
for name, (mdl, _, proba) in trained_cls.items():
    fpr, tpr, _ = roc_curve(yc_test, proba)
    auc_val = roc_auc_score(yc_test, proba)
    ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC={auc_val:.3f})')
ax.plot([0,1],[0,1],'k--')
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC Curve Comparison'); ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('plots/roc_curves.png', dpi=150); plt.close()
print("Saved: plots/roc_curves.png")

# ─────────────────────────────────────────────────────────────
# STEP 4 — HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4 — HYPERPARAMETER TUNING")
print("="*60)

if 'Random Forest' in best_reg_name:
    param_dist = {
        'n_estimators':     [100, 200, 300, 500],
        'max_depth':        [None, 10, 20, 30],
        'min_samples_split':[2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }
    base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
elif 'XGBoost' in best_reg_name:
    param_dist = {
        'n_estimators':    [100, 200, 300],
        'learning_rate':   [0.01, 0.05, 0.1, 0.2],
        'max_depth':       [3, 4, 5, 6, 8],
        'subsample':       [0.8, 0.9, 1.0],
        'colsample_bytree':[0.8, 0.9, 1.0],
    }
    base_model = XGBRegressor(random_state=42, eval_metric='rmse', verbosity=0)
else:
    param_dist = {'max_depth': [None, 5, 10, 20]}
    base_model = DecisionTreeRegressor(random_state=42)

print(f"Running RandomizedSearchCV for {best_reg_name} (n_iter=50, cv=5)...")
rscv = RandomizedSearchCV(base_model, param_dist, n_iter=50, cv=5,
                           scoring='r2', random_state=42, n_jobs=-1, verbose=1)
rscv.fit(X_train_s, yr_train)

print(f"\nBest parameters: {rscv.best_params_}")
print(f"Best CV R²:       {rscv.best_score_:.4f}")
tuned_r2 = r2_score(yr_test, rscv.predict(X_test_s))
baseline_r2 = reg_df.iloc[0]['R2']
print(f"Test R² (tuned):  {tuned_r2:.4f}")
print(f"Improvement:      {tuned_r2 - baseline_r2:+.4f}")

best_model = rscv.best_estimator_

# ─────────────────────────────────────────────────────────────
# STEP 5 — OPTIMIZATION ENGINE
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 5 — OPTIMIZATION ENGINE")
print("="*60)

def find_optimal_fso_parameters(distance_km, attenuation_dbkm, model, scaler):
    """
    Find optimal Gain + BeamDiv + Modulation for Q >= 6 with minimum resources.
    Priority: lowest gain → simplest modulation → widest beam divergence.
    """
    modulations = ['OOK', 'BPSK', 'DPSK']   # priority order
    gains       = [0, 2, 4, 6, 8, 10]        # low to high
    beam_divs   = [2.0, 1.5, 1.0, 0.5]       # wide to narrow
    mod_enc     = {'OOK': 0, 'BPSK': 1, 'DPSK': 2}

    # Warn if outside training range
    if distance_km > 5.0:
        print("  [WARN] Distance > 5 km (outside training range)")
    if attenuation_dbkm > 20.0:
        print("  [WARN] Attenuation > 20 dB/km (outside training range)")

    results = []
    for mod in modulations:
        for gain in gains:
            for bd in beam_divs:
                X = np.array([[mod_enc[mod], gain, bd,
                               distance_km, attenuation_dbkm]])
                X_s = scaler.transform(X)
                q   = model.predict(X_s)[0]
                results.append({
                    'Modulation':    mod,
                    'Gain_dB':       gain,
                    'BeamDiv_mrad':  bd,
                    'Predicted_Q':   round(float(q), 4),
                    'Q_Acceptable':  q >= 6.0,
                })

    valid = [r for r in results if r['Q_Acceptable']]

    if not valid:
        return {
            'status':       'LINK_FAILED',
            'message':      'No valid combination found for Q >= 6',
            'best_available': max(results, key=lambda x: x['Predicted_Q']),
        }

    # Minimum-resource: closest Q to 6.0 from above
    optimal = min(valid, key=lambda x: x['Predicted_Q'])

    return {
        'status':                  'SUCCESS',
        'Distance_km':             distance_km,
        'Attenuation_dBkm':        attenuation_dbkm,
        'Optimal_Modulation':      optimal['Modulation'],
        'Optimal_Gain_dB':         optimal['Gain_dB'],
        'Optimal_BeamDiv_mrad':    optimal['BeamDiv_mrad'],
        'Predicted_Q_Factor':      optimal['Predicted_Q'],
        'Predicted_BER':           10**(-optimal['Predicted_Q']),
        'All_Valid_Combinations':  valid,
        'Total_Combinations_Tested': len(results),
    }

# ─────────────────────────────────────────────────────────────
# STEP 6 — WEATHER API INTEGRATION
# ─────────────────────────────────────────────────────────────

def get_attenuation_from_weather(city_name,
                                  api_key='your_openweathermap_api_key'):
    """Calls OpenWeatherMap API; converts visibility → FSO attenuation."""
    import requests
    url = (f'http://api.openweathermap.org/data/2.5/weather'
           f'?q={city_name}&appid={api_key}')
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
        visibility_m  = data.get('visibility', 10000)
        visibility_km = visibility_m / 1000
        weather_desc  = data['weather'][0]['description']
    except Exception as e:
        print(f"  [WARN] API error: {e}. Using default visibility=10 km.")
        visibility_km, weather_desc = 10.0, 'unknown'

    if   visibility_km > 50:   att = 0.1
    elif visibility_km > 30:   att = 0.15
    elif visibility_km > 20:   att = 0.2
    elif visibility_km > 10:   att = 0.5
    elif visibility_km > 5:    att = 1.0
    elif visibility_km > 2:    att = 3.0
    elif visibility_km > 1:    att = 10.0
    elif visibility_km > 0.5:  att = 20.0
    else:                       att = 30.0

    return att, visibility_km, weather_desc

# ─────────────────────────────────────────────────────────────
# STEP 7 — COMPLETE SYSTEM DEMO
# ─────────────────────────────────────────────────────────────

def fso_system_demo(distance_km, city_name=None, attenuation_manual=None):
    print("\n" + "="*60)
    print("FSO COMMUNICATION SYSTEM OPTIMIZER")
    print("ML-Based Multi-Parameter Optimization")
    print("="*60)

    if city_name:
        att, vis, weather = get_attenuation_from_weather(city_name)
        print(f"City:           {city_name}")
        print(f"Weather:        {weather}")
        print(f"Visibility:     {vis:.1f} km")
        print(f"Attenuation:    {att} dB/km")
    else:
        att = attenuation_manual
        print(f"Manual Attenuation: {att} dB/km")

    print(f"Distance:       {distance_km} km")
    print("-"*60)

    result = find_optimal_fso_parameters(
        distance_km, att, best_model, scaler)

    if result['status'] == 'SUCCESS':
        print("[OK] OPTIMAL CONFIGURATION FOUND:")
        print(f"    Modulation:       {result['Optimal_Modulation']}")
        print(f"    EDFA Gain:        {result['Optimal_Gain_dB']} dB")
        print(f"    Beam Divergence:  {result['Optimal_BeamDiv_mrad']} mrad")
        print(f"    Predicted Q:      {result['Predicted_Q_Factor']}")
        print(f"    Predicted BER:    {result['Predicted_BER']:.2e}")
        print(f"    Valid options:    {len(result['All_Valid_Combinations'])}")
        print("    STATUS: LINK QUALITY ACCEPTABLE (PASS)")
    else:
        print("[WARN] WARNING: LINK QUALITY POOR")
        ba = result['best_available']
        print(f"    Best Q available: {ba['Predicted_Q']}")
        print(f"    ({ba['Modulation']}, Gain={ba['Gain_dB']}dB, BD={ba['BeamDiv_mrad']}mrad)")
        print("    Recommendation: Reduce distance or use relay node")

    print("="*60)
    return result

# ─────────────────────────────────────────────────────────────
# Run Demo Cases
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("DEMO — 3 TEST SCENARIOS")
print("="*60)

fso_system_demo(distance_km=1.0, attenuation_manual=0.1)   # clear sky
fso_system_demo(distance_km=3.0, attenuation_manual=10.0)  # fog
fso_system_demo(distance_km=5.0, attenuation_manual=20.0)  # dense fog

# ─────────────────────────────────────────────────────────────
# STEP 8 — SAVE AND EXPORT
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 8 — SAVING ARTIFACTS")
print("="*60)

joblib.dump(best_model, 'fso_ml_model.pkl')
joblib.dump(scaler,     'fso_scaler.pkl')
print("Saved: fso_ml_model.pkl, fso_scaler.pkl")

all_results_df = pd.concat([
    reg_df.assign(Type='Regression'),
    cls_df.assign(Type='Classification')
], ignore_index=True)
all_results_df.to_excel('FSO_ML_Results.xlsx', index=False)
print("Saved: FSO_ML_Results.xlsx")

best_r2   = r2_score(yr_test, best_model.predict(X_test_s))
best_mae  = mean_absolute_error(yr_test, best_model.predict(X_test_s))
best_rmse = np.sqrt(mean_squared_error(yr_test, best_model.predict(X_test_s)))

with open('model_report.txt', 'w') as f:
    f.write(f"Best Model: {best_reg_name}\n")
    f.write(f"R2 Score:   {best_r2:.4f}\n")
    f.write(f"MAE:        {best_mae:.4f}\n")
    f.write(f"RMSE:       {best_rmse:.4f}\n")
    f.write(f"\nBest Hyperparameters:\n{rscv.best_params_}\n")
    f.write(f"\nFeature Order: {FEATURES}\n")
print("Saved: model_report.txt")

# ─────────────────────────────────────────────────────────────
# SAMPLE PREDICTIONS — 5 test cases
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SAMPLE PREDICTIONS (5 test cases from hold-out set)")
print("="*60)
sample_idx = np.linspace(0, len(X_test)-1, 5, dtype=int)
sample_preds = best_model.predict(scaler.transform(X_test[sample_idx]))
for i, idx in enumerate(sample_idx):
    mod_name = {0:'OOK',1:'BPSK',2:'DPSK'}.get(int(X_test[idx][0]), '?')
    print(f"  [{i+1}] Mod={mod_name:4s}  Gain={X_test[idx][1]:.0f}dB  "
          f"BD={X_test[idx][2]:.1f}mrad  Dist={X_test[idx][3]:.1f}km  "
          f"Att={X_test[idx][4]:.1f}dB/km  "
          f"Actual Q={yr_test[idx]:.3f}  Predicted Q={sample_preds[i]:.3f}")

print("\nDONE: Pipeline complete. All files saved.")
