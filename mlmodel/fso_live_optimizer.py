
# =============================================================
# FSO LIVE OPTIMIZER
# Enter distance + attenuation → ML optimizer
# Usage: python fso_live_optimizer.py
# =============================================================

# pyrefly: ignore [missing-import]
import os, sys, joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD SAVED ML MODEL
# ─────────────────────────────────────────────────────────────
def load_model(model_path='fso_ml_model.pkl', scaler_path='fso_scaler.pkl'):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. "
            "Run fso_ml_pipeline.py first to train and save the model."
        )
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


# ─────────────────────────────────────────────────────────────
# STEP 2 — OPTIMIZATION ENGINE
# ─────────────────────────────────────────────────────────────
def find_optimal_fso_parameters(distance_km, attenuation_dbkm, model, scaler):
    """
    Tries all 72 combinations and returns the minimum-resource
    configuration that achieves Q >= 6.
    """
    modulations = ['OOK', 'BPSK', 'DPSK']
    gains       = [0, 2, 4, 6, 8, 10]
    beam_divs   = [2.0, 1.5, 1.0, 0.5]
    mod_enc     = {'OOK': 0, 'BPSK': 1, 'DPSK': 2}

    if distance_km > 5.0:
        print("  [WARN] Distance > 5 km is outside the training range.")
    if attenuation_dbkm > 20.0:
        print("  [WARN] Attenuation > 20 dB/km is outside the training range.")

    results = []
    for mod in modulations:
        for gain in gains:
            for bd in beam_divs:
                X   = np.array([[mod_enc[mod], gain, bd,
                                  distance_km, attenuation_dbkm]])
                X_s = scaler.transform(X)
                q   = round(float(model.predict(X_s)[0]), 1)   # round to 1 d.p. before criteria check
                results.append({
                    'Modulation':   mod,
                    'Gain_dB':      gain,
                    'BeamDiv_mrad': bd,
                    'Predicted_Q':  q,
                    'BER_pred':     10 ** (-max(q, 0.01)),
                    'Q_OK':         q >= 6.0,
                })

    valid = [r for r in results if r['Q_OK']]

    if not valid:
        best = max(results, key=lambda x: x['Predicted_Q'])
        return {'status': 'LINK_FAILED', 'best_available': best,
                'all_results': results}

    # Minimum resources = closest Q to 6.0 (just good enough)
    optimal = min(valid, key=lambda x: x['Predicted_Q'])
    return {
        'status':             'SUCCESS',
        'Optimal_Modulation': optimal['Modulation'],
        'Optimal_Gain_dB':    optimal['Gain_dB'],
        'Optimal_BeamDiv':    optimal['BeamDiv_mrad'],
        'Predicted_Q':        optimal['Predicted_Q'],
        'Predicted_BER':      optimal['BER_pred'],
        'Valid_Count':        len(valid),
        'all_results':        results,
    }


# ─────────────────────────────────────────────────────────────
# STEP 3 — DISPLAY RESULT
# ─────────────────────────────────────────────────────────────
def print_result_block(distance_km, attenuation_dbkm, result):
    print()
    print("=" * 62)
    print("  FSO OPTIMIZATION RESULT")
    print("=" * 62)
    print(f"  Link Distance      : {distance_km} km")
    print(f"  Attenuation        : {attenuation_dbkm} dB/km")

    if result['status'] == 'SUCCESS':
        print(f"  Status             : [PASS] LINK QUALITY ACCEPTABLE")
        print()
        print("  --- OPTIMAL CONFIGURATION ---")
        print(f"  Modulation         : {result['Optimal_Modulation']}")
        print(f"  EDFA Gain          : {result['Optimal_Gain_dB']} dB")
        print(f"  Beam Divergence    : {result['Optimal_BeamDiv']} mrad")
        print(f"  Predicted Q-Factor : {result['Predicted_Q']:.4f}")
        print(f"  Predicted BER      : {result['Predicted_BER']:.2e}")
        print(f"  Valid Options      : {result['Valid_Count']} / 72 combinations")
        print()
        # Show top 5 valid combos
        valid = [r for r in result['all_results'] if r['Q_OK']]
        valid_sorted = sorted(valid, key=lambda x: x['Predicted_Q'])[:5]
        print("  --- TOP 5 MINIMUM-RESOURCE VALID COMBINATIONS ---")
        print(f"  {'Mod':5s}  {'Gain':6s}  {'BD':8s}  {'Q Factor':10s}  {'BER':12s}")
        print(f"  {'-'*5}  {'-'*6}  {'-'*8}  {'-'*10}  {'-'*12}")
        for r in valid_sorted:
            print(f"  {r['Modulation']:5s}  {r['Gain_dB']:4}dB  "
                  f"{r['BeamDiv_mrad']:5.1f}mrad  "
                  f"{r['Predicted_Q']:10.4f}  "
                  f"{r['BER_pred']:.4e}")
    else:
        ba = result['best_available']
        print(f"  Status             : [FAIL] LINK QUALITY POOR")
        print(f"  Best Q Found       : {ba['Predicted_Q']:.4f} "
              f"({ba['Modulation']}, {ba['Gain_dB']}dB, {ba['BeamDiv_mrad']}mrad)")
        print()
        print("  RECOMMENDATIONS:")
        print("    1. Reduce link distance")
        print("    2. Add a relay/repeater node")
        print("    3. Use higher EDFA gain at transmitter")
        print("    4. Wait for better atmospheric conditions")

    print("=" * 62)


# ─────────────────────────────────────────────────────────────
# MAIN — Entry point
# ─────────────────────────────────────────────────────────────
def main():
    print()
    print("=" * 62)
    print("  FSO COMMUNICATION SYSTEM — OPTIMIZER")
    print("=" * 62)

    # ── Get distance ─────────────────────────────────────────
    while True:
        try:
            distance_km = float(input("\n  Enter link distance (km) [0.1 - 5.0]: ").strip())
            if distance_km <= 0:
                print("  [ERR] Distance must be positive.")
                continue
            break
        except ValueError:
            print("  [ERR] Please enter a valid number.")

    # ── Get atmospheric attenuation ──────────────────────────
    while True:
        try:
            attenuation_dbkm = float(input("  Enter atmospheric attenuation (dB/km): ").strip())
            if attenuation_dbkm < 0:
                print("  [ERR] Attenuation cannot be negative.")
                continue
            break
        except ValueError:
            print("  [ERR] Please enter a valid number.")

    # ── Load ML model ────────────────────────────────────────
    print("\n  Loading ML model...", end=' ')
    try:
        model, scaler = load_model()
        print("OK")
    except FileNotFoundError as e:
        print(f"\n  [ERR] {e}")
        sys.exit(1)

    # ── Run ML optimizer ──────────────────────────────────────
    print(f"\n  Running ML optimization for {distance_km} km link, "
          f"{attenuation_dbkm} dB/km attenuation...")
    result = find_optimal_fso_parameters(distance_km, attenuation_dbkm, model, scaler)

    # ── Print result ──────────────────────────────────────────
    print_result_block(distance_km, attenuation_dbkm, result)

    # ── Save result to CSV ────────────────────────────────────
    out_row = {
        'Distance_km':      distance_km,
        'Attenuation_dBkm': attenuation_dbkm,
        'Status':           result['status'],
        'Modulation':       result.get('Optimal_Modulation', 'N/A'),
        'Gain_dB':          result.get('Optimal_Gain_dB',    'N/A'),
        'BeamDiv_mrad':     result.get('Optimal_BeamDiv',    'N/A'),
        'Predicted_Q':      result.get('Predicted_Q',        'N/A'),
        'Predicted_BER':    result.get('Predicted_BER',      'N/A'),
    }

    log_file = 'fso_live_log.csv'
    df_row   = pd.DataFrame([out_row])
    if os.path.exists(log_file):
        df_row.to_csv(log_file, mode='a', header=False, index=False)
    else:
        df_row.to_csv(log_file, index=False)
    print(f"\n  Result logged to: {log_file}")
    print()


if __name__ == '__main__':
    main()
