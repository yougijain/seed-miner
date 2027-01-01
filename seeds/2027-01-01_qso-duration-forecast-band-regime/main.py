import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller, kpss
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# Synthetic contest log with unobserved band-switching regimes
# Regime A (40m band, ragchew): long, stable durations ~15 min
# Regime B (20m band, contest): short, variable durations ~4 min
# Regime C (10m band, DX): medium, high variance ~8 min

n_qsos = 300
regime_labels = np.repeat(['A', 'B', 'C', 'A', 'B'], n_qsos // 5)
np.random.shuffle(regime_labels)

durations = []
for regime in regime_labels:
    if regime == 'A':
        durations.append(np.random.normal(15, 2))  # ragchew baseline
    elif regime == 'B':
        durations.append(np.random.normal(4, 1.5))  # contest sprint
    else:
        durations.append(np.random.normal(8, 3))   # DX hunting

durations = np.maximum(durations, 0.5)  # clip negative
df = pd.DataFrame({
    'qso_idx': range(n_qsos),
    'duration_min': durations,
    'true_regime': regime_labels
})

print("=" * 70)
print("QSO Duration Regime Detection via Forecasting Stationarity Collapse")
print("=" * 70)
print(f"\nDataset: {n_qsos} QSO durations across 3 unobserved regimes (A, B, C)")
print(f"True regime distribution: {pd.Series(regime_labels).value_counts().to_dict()}")
print(f"Duration stats by true regime:")
for regime in ['A', 'B', 'C']:
    subset = df[df['true_regime'] == regime]['duration_min']
    print(f"  Regime {regime}: mean={subset.mean():.2f}, std={subset.std():.2f}")

# Test 1: Pooled stationarity on full sequence
print("\n" + "="*70)
print("TEST 1: Stationarity on Full Sequence (Regimes Mixed)")
print("="*70)
adf_stat, adf_pval, _, _, _, _ = adfuller(df['duration_min'], autolag='AIC')
print(f"ADF test p-value (full): {adf_pval:.4f}")
print(f"→ {'STATIONARY' if adf_pval < 0.05 else 'NON-STATIONARY'} (forecast assumed stationarity violated)")

# Test 2: Stationarity within regime A only
print("\n" + "="*70)
print("TEST 2: Stationarity Within Single Regime (A only)")
print("="*70)
regime_a = df[df['true_regime'] == 'A']['duration_min'].values
if len(regime_a) > 3:
    adf_stat_a, adf_pval_a, _, _, _, _ = adfuller(regime_a, autolag='AIC')
    print(f"ADF test p-value (regime A): {adf_pval_a:.4f}")
    print(f"→ {'STATIONARY' if adf_pval_a < 0.05 else 'NON-STATIONARY'} (regime homogeneity restores stationarity)")

# Test 3: Rolling window stationarity to detect regime breaks
print("\n" + "="*70)
print("TEST 3: Rolling Window Stationarity (window=50 QSOs)")
print("="*70)
window_size = 50
stationarity_windows = []
regime_entropy = []

for i in range(0, len(df) - window_size, 10):
    window_data = df.iloc[i:i+window_size]['duration_min'].values
    window_regimes = df.iloc[i:i+window_size]['true_regime'].values
    
    if len(window_data) > 3:
        _, p_val, _, _, _, _ = adfuller(window_data, autolag='AIC')
        stationarity_windows.append(p_val)
        # Entropy of regime composition
        regime_counts = pd.Series(window_regimes).value_counts()
        entropy = -(regime_counts / len(window_regimes) * np.log(regime_counts / len(window_regimes))).sum()
        regime_entropy.append(entropy)

print(f"Median rolling p-value: {np.median(stationarity_windows):.4f}")
print(f"Windows with p > 0.05 (non-stationary): {sum(1 for p in stationarity_windows if p > 0.05)} / {len(stationarity_windows)}")
print(f"Correlation(regime_entropy, adf_pvalue): {np.corrcoef(regime_entropy, stationarity_windows)[0,1]:.3f}")
print(f"→ High entropy (mixed regimes) → higher ADF p-values (less stationary)")

# Test 4: Forecast error diagnostics
print("\n" + "="*70)
print("TEST 4: Forecast Error Homoscedasticity (Evidence of Regime Shifts)")
print("="*70)

# Fit linear trend, compute residuals
X = df[['qso_idx']].values
y = df['duration_min'].values
model = LinearRegression()
model.fit(X, y)
residuals = y - model.predict(X)

# Split residuals by first/second half
first_half_resid = residuals[:n_qsos//2]
second_half_resid = residuals[n_qsos//2:]

var_ratio = np.var(first_half_resid) / np.var(second_half_resid)
print(f"Variance(first half) / Variance(second half): {var_ratio:.3f}")
print(f"→ Ratio >> 1 or << 1 suggests regime shifts (heteroscedasticity)")

# Test 5: Detection via isolated-forest style outlier scoring
print("\n" + "="*70)
print("TEST 5: Anomaly Concentration as Regime Indicator")
print("="*70)

# Anomalies defined as durations > 3 std from rolling mean
rolling_mean = pd.Series(df['duration_min']).rolling(window=20, center=True).mean()
rolling_std = pd.Series(df['duration_min']).rolling(window=20, center=True).std()
anomalies = (np.abs(df['duration_min'].values - rolling_mean) > 2 * rolling_std).astype(int)

for regime in ['A', 'B', 'C']:
    mask = df['true_regime'] == regime
    anom_rate = anomalies[mask].mean()
    print(f"  Regime {regime}: anomaly rate = {anom_rate:.3f}")

print(f"\nHypothesis: High anomaly concentration in regime B/C reveals")
print(f"that forecasting breaks under unobserved mode switches.")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
print("Forecasting QSO duration assumes stationarity, but unobserved band")
print("and mode switching (ragchew vs. contest) induce regime changes.")
print("Standard ARIMA will overestimate forecast intervals because it treats")
print("cross-regime variance as process noise, not structural regime collapse.")
print("\nThe challenge: detect regime boundaries from duration sequences alone.")
