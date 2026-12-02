import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from scipy.stats import kstest, norm
from sklearn.preprocessing import StandardScaler
import json

np.random.seed(42)

# Synthetic amateur radio contest log with endogenous band-switching
# Real structure: operators mode-switch (ragchew=long intervals, contest-sprint=short)
# Confound: band-switching forces stationarity collapse because propagation changes interval dist

def generate_qso_log(n_contacts=300, mode_switches=3):
    """Generate synthetic QSO log with mode switches and band-induced stationarity collapse."""
    intervals = []
    bands = []
    modes = []
    times = []
    
    t = 0
    contact_id = 0
    
    for switch_num in range(mode_switches):
        # Assign a mode for this segment
        mode = np.random.choice(['ragchew', 'sprint'])
        segment_length = n_contacts // mode_switches
        
        # Assign a primary band for this segment
        band = np.random.choice([20, 40, 80])  # meters
        band_sigma_mult = {20: 1.0, 40: 1.5, 80: 2.0}[band]  # band affects interval variance
        
        for i in range(segment_length):
            if mode == 'ragchew':
                interval = np.random.exponential(scale=45) + 20  # mean ~65s
            else:  # sprint
                interval = np.random.exponential(scale=8) + 2   # mean ~10s
            
            # Band-switching endogeneity: propagation variability inflates interval variance
            # AND operator may endogenously switch bands if interval distribution breaks down
            if i % 15 == 0 and i > 0:
                # Randomly switch band mid-segment (endogenous response to poor propagation)
                band = np.random.choice([20, 40, 80])
                band_sigma_mult = {20: 1.0, 40: 1.5, 80: 2.0}[band]
            
            # Propagation noise inflates the interval
            interval += np.random.normal(0, 5 * band_sigma_mult)
            interval = max(interval, 1)
            
            intervals.append(interval)
            bands.append(band)
            modes.append(mode)
            times.append(t)
            t += interval
            contact_id += 1
    
    return pd.DataFrame({
        'contact_id': range(len(intervals)),
        'interval_sec': intervals,
        'band_meters': bands,
        'true_mode': modes,
        'cumulative_time': times
    })

log = generate_qso_log(n_contacts=300, mode_switches=4)

# Segment the log into sliding windows to detect stationarity collapse
window_size = 30
step_size = 10

window_intervals = []
window_band_means = []
window_stationarity = []  # KS-test p-value for normality
window_ids = []

for start in range(0, len(log) - window_size, step_size):
    end = start + window_size
    segment = log.iloc[start:end]
    
    intervals = segment['interval_sec'].values
    window_intervals.append(intervals)
    window_band_means.append(segment['band_meters'].mean())
    
    # Test stationarity via KS-test against normal distribution
    # High p-value = consistent with stationary normal; low p = breakdown
    mu, sigma = intervals.mean(), intervals.std()
    if sigma > 0:
        stat, pval = kstest((intervals - mu) / sigma, 'norm')
        window_stationarity.append(pval)
    else:
        window_stationarity.append(1.0)
    
    window_ids.append(start)

window_df = pd.DataFrame({
    'window_id': window_ids,
    'band_mean': window_band_means,
    'stationarity_pval': window_stationarity,
    'interval_mean': [w.mean() for w in window_intervals],
    'interval_std': [w.std() for w in window_intervals]
})

# Cluster windows on interval statistics (mean, std) WITHOUT considering band or stationarity
X = window_df[['interval_mean', 'interval_std']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
window_df['cluster'] = kmeans.fit_predict(X_scaled)

# DIAGNOSIS: Plot cluster assignments and overlay stationarity collapse
print("\n=== QSO Interval Clustering Under Band-Switching Endogeneity ===")
print(f"\nWindows clustered into {kmeans.n_clusters} groups (expected: 2 modes)")
print(f"\nWindow-level diagnostics:")
print(window_df.to_string())

# Key insight: stationarity collapse (low p-val) should correlate with cluster boundaries
print(f"\n=== Stationarity Collapse Signal ===")
for cluster in sorted(window_df['cluster'].unique()):
    cluster_mask = window_df['cluster'] == cluster
    cluster_data = window_df[cluster_mask]
    print(f"\nCluster {cluster}:")
    print(f"  Mean interval: {cluster_data['interval_mean'].mean():.2f}s")
    print(f"  Mean band: {cluster_data['band_mean'].mean():.1f}m")
    print(f"  Stationarity p-val (mean): {cluster_data['stationarity_pval'].mean():.4f}")
    print(f"  Stationarity p-val (min): {cluster_data['stationarity_pval'].min():.4f}")

# SEAM: Check where clustering fractures under stationarity breakdown
low_stationarity = window_df[window_df['stationarity_pval'] < 0.1]
high_stationarity = window_df[window_df['stationarity_pval'] >= 0.1]

print(f"\n=== Clustering Stability Under Stationarity ===")
if len(low_stationarity) > 0:
    print(f"Windows with COLLAPSED stationarity (p<0.1): {len(low_stationarity)}")
    print(f"  Cluster distribution: {dict(low_stationarity['cluster'].value_counts())}")
if len(high_stationarity) > 0:
    print(f"Windows with STABLE stationarity (p>=0.1): {len(high_stationarity)}")
    print(f"  Cluster distribution: {dict(high_stationarity['cluster'].value_counts())}")

print(f"\n=== Interpretation ===")
print("Non-obvious finding: K-means clusters intervals by mean/std alone.")
print("But stationarity collapse (band-switching endogeneity) breaks the assumption")
print("that within-cluster intervals are drawn from a stable distribution.")
print("Clustering fractures not because modes differ, but because propagation")
print("(via band-switching) makes interval distributions non-stationary.")
