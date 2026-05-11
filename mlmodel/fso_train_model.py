
# =============================================================
# FSO ML MODEL TRAINER — Careful, Accurate Training
# Trains a Q-Factor regressor on DATA1.xls
# Saves: fso_ml_model.pkl, fso_scaler.pkl, model_report.txt
# =============================================================

import os, sys, joblib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.ensemble          import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection   import (train_test_split, KFold, cross_val_score,
                                        RandomizedSearchCV)
from sklearn.preprocessing     import StandardScaler
from sklearn.metrics           import mean_absolute_error, mean_squared_error, r2_score
from xgboost                   import XGBRegressor

# ─── Paths ───────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE, 'DATA1.xls')
MODEL_OUT  = os.path.join(BASE, 'fso_ml_model.pkl')
SCALER_OUT = os.path.join(BASE, 'fso_scaler.pkl')
REPORT_OUT = os.path.join(BASE, 'model_report.txt')

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD & CLEAN DATA
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1 — LOAD & CLEAN DATA")
print("="*60)

df = pd.read_csv(DATA_PATH, sep='\t', on_bad_lines='skip')
print(f"Raw shape: {df.shape}")

COLS = ['Modulation','Attenuation','Gain','BeamDiv','Distance','QFactor','BER','RxPower']
if df.shape[1] == 9:
    df.columns = COLS + ['extra']
    df = df.drop('extra', axis=1)
elif df.shape[1] == 8:
    df.columns = COLS
else:
    df = df.iloc[:, :8]
    df.columns = COLS

for c in COLS[1:]:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df['QFactor'] = df['QFactor'].replace(0, np.nan)
df = df.dropna(subset=['QFactor', 'Attenuation', 'Gain', 'BeamDiv', 'Distance'])
df = df[df['QFactor'] > 0].reset_index(drop=True)
print(f"Clean rows: {len(df)}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — ENCODE MODULATION
# Data uses lowercase: ook / bpsk / dpsk
# Optimizer uses:      OOK=0, BPSK=1, DPSK=2
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2 — FEATURE ENGINEERING")
print("="*60)

MOD_MAP = {
    'ook': 0,  'OOK': 0,
    'bpsk': 1, 'BPSK': 1,
    'dpsk': 2, 'DPSK': 2,
}
df['Modulation_enc'] = df['Modulation'].map(MOD_MAP)
df = df.dropna(subset=['Modulation_enc'])
df['Modulation_enc'] = df['Modulation_enc'].astype(int)

print(f"Modulation counts:\n{df['Modulation'].value_counts().to_string()}")
print(f"\nQ-Factor stats:\n{df['QFactor'].describe().round(4).to_string()}")
print(f"\nAttenuation: {df['Attenuation'].min():.2f} – {df['Attenuation'].max():.2f} dB/km")
print(f"Distance:    {df['Distance'].min():.2f} – {df['Distance'].max():.2f} km")
print(f"Gain:        {df['Gain'].min():.2f} – {df['Gain'].max():.2f} dB")
print(f"BeamDiv:     {df['BeamDiv'].min():.2f} – {df['BeamDiv'].max():.2f} mrad")

# ─────────────────────────────────────────────────────────────
# STEP 3 — PREPARE FEATURES & TARGET
# Feature order MUST match fso_live_optimizer.py exactly:
#   ['Modulation_enc', 'Gain', 'BeamDiv', 'Distance', 'Attenuation']
# ─────────────────────────────────────────────────────────────
FEATURES = ['Modulation_enc', 'Gain', 'BeamDiv', 'Distance', 'Attenuation']
TARGET   = 'QFactor'

X = df[FEATURES].values
y = df[TARGET].values

print(f"\nFeature order: {FEATURES}")
print(f"Dataset: X={X.shape}, y={y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=df['Modulation_enc'].values
)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"Train: {X_train_s.shape}  |  Test: {X_test_s.shape}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — BASELINE COMPARISON (5-fold CV)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4 — BASELINE MODEL COMPARISON")
print("="*60)

candidates = {
    'RandomForest':     RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    'XGBoost':          XGBRegressor(n_estimators=300, learning_rate=0.1,
                            max_depth=6, subsample=0.9, colsample_bytree=0.9,
                            random_state=42, eval_metric='rmse', verbosity=0),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.1,
                            max_depth=5, subsample=0.9, random_state=42),
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
baseline_results = {}

for name, model in candidates.items():
    cv  = cross_val_score(model, X_train_s, y_train, cv=kf, scoring='r2', n_jobs=-1)
    model.fit(X_train_s, y_train)
    p   = model.predict(X_test_s)
    r2  = r2_score(y_test, p)
    mae = mean_absolute_error(y_test, p)
    rmse= np.sqrt(mean_squared_error(y_test, p))
    baseline_results[name] = dict(r2=r2, mae=mae, rmse=rmse,
                                   cv_mean=cv.mean(), model=model)
    print(f"  {name:20s}  Test R²={r2:.4f}  MAE={mae:.4f}  "
          f"CV R²={cv.mean():.4f}±{cv.std():.4f}")

best_name = max(baseline_results, key=lambda k: baseline_results[k]['r2'])
print(f"\nBest baseline: {best_name}  (R²={baseline_results[best_name]['r2']:.4f})")

# ─────────────────────────────────────────────────────────────
# STEP 5 — HYPERPARAMETER TUNING (n_iter=60, cv=5)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 5 — HYPERPARAMETER TUNING")
print("="*60)

if best_name == 'XGBoost':
    param_dist = {
        'n_estimators':     [200, 300, 500, 700],
        'learning_rate':    [0.01, 0.05, 0.1, 0.15],
        'max_depth':        [3, 4, 5, 6, 7],
        'subsample':        [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5],
        'gamma':            [0, 0.1, 0.2],
    }
    base = XGBRegressor(random_state=42, eval_metric='rmse', verbosity=0)

elif best_name == 'RandomForest':
    param_dist = {
        'n_estimators':      [200, 300, 500],
        'max_depth':         [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf':  [1, 2, 4],
        'max_features':      ['sqrt', 'log2', 0.5],
    }
    base = RandomForestRegressor(random_state=42, n_jobs=-1)

else:  # GradientBoosting
    param_dist = {
        'n_estimators':     [200, 300, 500],
        'learning_rate':    [0.01, 0.05, 0.1, 0.15],
        'max_depth':        [3, 4, 5, 6],
        'subsample':        [0.7, 0.8, 0.9, 1.0],
        'min_samples_leaf': [1, 2, 4],
    }
    base = GradientBoostingRegressor(random_state=42)

print(f"Tuning {best_name} with RandomizedSearchCV (n_iter=60, cv=5)...")
rscv = RandomizedSearchCV(
    base, param_dist,
    n_iter=60, cv=5, scoring='r2',
    random_state=42, n_jobs=-1, verbose=1
)
rscv.fit(X_train_s, y_train)

final_model  = rscv.best_estimator_
tuned_preds  = final_model.predict(X_test_s)
tuned_r2     = r2_score(y_test, tuned_preds)
tuned_mae    = mean_absolute_error(y_test, tuned_preds)
tuned_rmse   = np.sqrt(mean_squared_error(y_test, tuned_preds))

print(f"\nBest params:  {rscv.best_params_}")
print(f"CV R²:        {rscv.best_score_:.4f}")
print(f"Test R²:      {tuned_r2:.4f}")
print(f"Test MAE:     {tuned_mae:.4f}")
print(f"Test RMSE:    {tuned_rmse:.4f}")
print(f"Change vs baseline: {tuned_r2 - baseline_results[best_name]['r2']:+.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 6 — SPOT-CHECK PREDICTIONS (sanity test)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6 — SPOT-CHECK PREDICTIONS")
print("="*60)
# Format: [Modulation_enc, Gain, BeamDiv, Distance, Attenuation]
spot_checks = [
    ([0, 0, 0.5, 0.5, 0.1],   "OOK 0dB 0.5mrad 0.5km 0.1dB/km  - actual~27.14"),
    ([0, 0, 0.5, 1.0, 0.1],   "OOK 0dB 0.5mrad 1.0km 0.1dB/km  - actual~13.94"),
    ([1, 6, 1.0, 2.5, 3.0],   "BPSK 6dB 1.0mrad 2.5km 3.0dB/km - expect moderate"),
    ([2, 10, 0.5, 3.0, 15.0], "DPSK 10dB 0.5mrad 3.0km 15dB/km - gain helps"),
    ([2, 0, 2.0, 5.0, 20.0],  "DPSK 0dB 2.0mrad 5.0km 20dB/km  - expect low Q"),
]

print(f"\n  {'Description':<52s}  Predicted Q")
print(f"  {'-'*52}  -----------")
for feat, desc in spot_checks:
    p = final_model.predict(scaler.transform([feat]))[0]
    print(f"  {desc:<52s}  {p:.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 7 — FINAL 5-FOLD CV on full dataset
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 7 — FINAL CROSS-VALIDATION (full dataset)")
print("="*60)

X_all_s  = scaler.transform(X)
cv_final = cross_val_score(final_model, X_all_s, y,
                            cv=KFold(n_splits=5, shuffle=True, random_state=99),
                            scoring='r2', n_jobs=-1)
print(f"CV R² per fold: {[f'{s:.4f}' for s in cv_final]}")
print(f"Mean CV R²:     {cv_final.mean():.4f}  ±{cv_final.std():.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 8 — SAVE MODEL, SCALER, REPORT
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 8 — SAVING ARTIFACTS")
print("="*60)

joblib.dump(final_model, MODEL_OUT)
joblib.dump(scaler,      SCALER_OUT)
print(f"Saved: {MODEL_OUT}")
print(f"Saved: {SCALER_OUT}")

with open(REPORT_OUT, 'w') as f:
    f.write(f"Best Model: {best_name}\n")
    f.write(f"R2 Score (test):       {tuned_r2:.4f}\n")
    f.write(f"MAE (test):            {tuned_mae:.4f}\n")
    f.write(f"RMSE (test):           {tuned_rmse:.4f}\n")
    f.write(f"CV R2 (full dataset):  {cv_final.mean():.4f} +/-{cv_final.std():.4f}\n")
    f.write(f"\nBest Hyperparameters:\n{rscv.best_params_}\n")
    f.write(f"\nFeature Order: {FEATURES}\n")
    f.write(f"Train rows: {X_train.shape[0]}  |  Test rows: {X_test.shape[0]}\n")

print(f"Saved: {REPORT_OUT}")

print("\n" + "="*60)
print("TRAINING COMPLETE")
print(f"  Model:    {best_name}")
print(f"  Test R²:  {tuned_r2:.4f}")
print(f"  Test MAE: {tuned_mae:.4f}")
print(f"  RMSE:     {tuned_rmse:.4f}")
print("="*60)
print("\nReady. Run fso_live_optimizer.py to use the model.\n")
