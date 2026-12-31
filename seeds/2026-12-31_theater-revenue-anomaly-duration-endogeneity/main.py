import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

np.random.seed(42)

# Generate synthetic community theater box office data
# Key endogeneity: revenue per seat depends on show duration (longer shows = fewer seats sold per slot)
num_shows = 150
show_durations = np.random.uniform(90, 180, num_shows)  # minutes
base_capacity = 100

# Endogenous relationship: longer shows have lower seat-occupancy rates
occupancy_rate = 0.8 - (show_durations - 90) / 90 * 0.3  # 80% → 50% as duration increases
occupancy_rate = np.clip(occupancy_rate + np.random.normal(0, 0.05, num_shows), 0.3, 0.95)

seats_sold = (base_capacity * occupancy_rate).astype(int)
ticket_price = 15  # fixed price
revenue = seats_sold * ticket_price

# Inject anomalies: 5 show cancellations (revenue ~0) and 3 technical crises (revenue collapse)
anomalies_cancel = np.random.choice(num_shows, 5, replace=False)
anomalies_crisis = np.random.choice([i for i in range(num_shows) if i not in anomalies_cancel], 3, replace=False)

revenue[anomalies_cancel] = np.random.uniform(50, 150, len(anomalies_cancel))
revenue[anomalies_crisis] = revenue[anomalies_crisis] * np.random.uniform(0.2, 0.4, len(anomalies_crisis))

df = pd.DataFrame({
    'show_id': range(num_shows),
    'duration_min': show_durations,
    'seats_sold': seats_sold,
    'revenue': revenue
})

print("=" * 60)
print("COMMUNITY THEATER BOX OFFICE ANOMALY DETECTION")
print("Testing: does stratification by show duration reveal hidden anomalies?")
print("=" * 60)

# Standard Isolation Forest (ignores duration endogeneity)
print("\n[BASELINE] Standard Isolation Forest on revenue only:")
if_baseline = IsolationForest(contamination=0.08, random_state=42)
df['anomaly_baseline'] = if_baseline.fit_predict(df[['revenue']].values)
baseline_detected = (df['anomaly_baseline'] == -1).sum()
print(f"Anomalies detected: {baseline_detected}")
print(f"True anomalies in signal: {len(anomalies_cancel) + len(anomalies_crisis)}")

# Duration-stratified approach: compute residuals after regressing out duration effect
print("\n[STRATIFIED] Regressing out duration effect, then anomaly detection on residuals:")
# Fit linear model: revenue ~ duration
from numpy.polynomial import Polynomial
p = Polynomial.fit(df['duration_min'], df['revenue'], 2)
revenue_expected = p(df['duration_min'])
residuals = df['revenue'] - revenue_expected

if_stratified = IsolationForest(contamination=0.08, random_state=42)
df['anomaly_stratified'] = if_stratified.fit_predict(residuals.values.reshape(-1, 1))
stratified_detected = (df['anomaly_stratified'] == -1).sum()
print(f"Anomalies detected (duration-stratified): {stratified_detected}")

# Compare detection sets
baseline_set = set(df[df['anomaly_baseline'] == -1].index)
stratified_set = set(df[df['anomaly_stratified'] == -1].index)
true_set = set(anomalies_cancel) | set(anomalies_crisis)

print(f"\nBaseline recall (% of true anomalies found): {len(baseline_set & true_set) / len(true_set) * 100:.1f}%")
print(f"Stratified recall (% of true anomalies found): {len(stratified_set & true_set) / len(true_set) * 100:.1f}%")
print(f"Baseline false positives: {len(baseline_set - true_set)}")
print(f"Stratified false positives: {len(stratified_set - true_set)}")

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].scatter(df['duration_min'], df['revenue'], alpha=0.6, label='Normal')
axes[0].scatter(df.loc[df['anomaly_baseline'] == -1, 'duration_min'],
                df.loc[df['anomaly_baseline'] == -1, 'revenue'],
                color='red', s=100, marker='x', linewidth=3, label='Detected (Baseline)')
axes[0].set_xlabel('Show Duration (min)')
axes[0].set_ylabel('Revenue ($)')
axes[0].set_title('Baseline: Anomaly Detection (Revenue Only)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].scatter(df['duration_min'], residuals, alpha=0.6, label='Normal')
axes[1].scatter(df.loc[df['anomaly_stratified'] == -1, 'duration_min'],
                residuals[df['anomaly_stratified'] == -1],
                color='red', s=100, marker='x', linewidth=3, label='Detected (Stratified)')
axes[1].axhline(0, color='gray', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Show Duration (min)')
axes[1].set_ylabel('Revenue Residual ($)')
axes[1].set_title('Stratified: Residual-Based Anomaly Detection')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(df['duration_min'], revenue_expected, 'b-', alpha=0.7, label='Expected Revenue')
axes[2].scatter(df['duration_min'], df['revenue'], alpha=0.5, s=30, label='Observed')
axes[2].scatter(df.loc[true_set, 'duration_min'],
                df.loc[true_set, 'revenue'],
                color='orange', s=100, marker='o', edgecolors='black', linewidth=2, label='True Anomalies')
axes[2].set_xlabel('Show Duration (min)')
axes[2].set_ylabel('Revenue ($)')
axes[2].set_title('Duration-Revenue Relationship (Synthetic Data)')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('anomaly_detection_comparison.png', dpi=100)
print("\nVisualization saved to anomaly_detection_comparison.png")
