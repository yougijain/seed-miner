import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

np.random.seed(42)

# Synthetic garden plot data: 60 plots with true soil-based clusters (3 groups)
n_plots = 60
soil_nitrogen = np.concatenate([
    np.random.normal(30, 3, 20),   # Cluster A: high nitrogen
    np.random.normal(18, 2, 20),   # Cluster B: medium nitrogen
    np.random.normal(10, 2, 20)    # Cluster C: low nitrogen
])

sun_hours = np.concatenate([
    np.random.normal(8, 0.8, 20),  # Cluster A: full sun
    np.random.normal(6, 0.7, 20),  # Cluster B: partial shade
    np.random.normal(4, 0.6, 20)   # Cluster C: mostly shade
])

water_access = np.concatenate([
    np.random.normal(0.9, 0.05, 20),   # Cluster A: easy water
    np.random.normal(0.6, 0.08, 20),   # Cluster B: medium water
    np.random.normal(0.3, 0.07, 20)    # Cluster C: hard water access
])

true_cluster = np.array([0]*20 + [1]*20 + [2]*20)
plot_id = np.arange(n_plots)

# Endogenous harvest-window constraint: gardeners plant within 2-week windows (spring, early-summer, mid-summer)
# This creates synchronized planting that distorts feature space
harvest_window = np.concatenate([
    np.random.randint(0, 2, 20),   # Cluster A mostly in window 0 (early), some window 1
    np.random.randint(1, 3, 20),   # Cluster B mostly in window 1-2
    np.random.randint(2, 4, 20)    # Cluster C mostly in window 2-3
])

# Actual planting date (days from May 1) driven by harvest window constraint
planting_date = harvest_window * 14 + np.random.normal(0, 2, n_plots)

# Feature distortion: gardeners in same harvest window shift planting timing together
# This creates artificial correlation in soil features
timing_effect = (harvest_window - 1.5) * 2  # Shared effect on nitrogen perception
effective_nitrogen = soil_nitrogen + timing_effect * 3

df = pd.DataFrame({
    'plot_id': plot_id,
    'soil_nitrogen': soil_nitrogen,
    'sun_hours': sun_hours,
    'water_access': water_access,
    'harvest_window': harvest_window,
    'planting_date': planting_date,
    'true_cluster': true_cluster
})

# **Naive clustering: use soil features directly (polluted by endogeneity)**
X_naive = StandardScaler().fit_transform(df[['soil_nitrogen', 'sun_hours', 'water_access']])
kmeans_naive = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster_naive'] = kmeans_naive.fit_predict(X_naive)

# **Corrected clustering: residualize by harvest_window first**
# Fit linear regression of features vs. harvest_window to extract endogenous component
from sklearn.linear_model import LinearRegression

features = ['soil_nitrogen', 'sun_hours', 'water_access']
residuals = pd.DataFrame()

for feat in features:
    lr = LinearRegression()
    lr.fit(df[['harvest_window']], df[feat])
    pred = lr.predict(df[['harvest_window']])
    residuals[feat] = df[feat] - pred

X_corrected = StandardScaler().fit_transform(residuals)
kmeans_corrected = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster_corrected'] = kmeans_corrected.fit_predict(X_corrected)

# **Evaluation**
from sklearn.metrics import adjusted_rand_score

ari_naive = adjusted_rand_score(df['true_cluster'], df['cluster_naive'])
ari_corrected = adjusted_rand_score(df['true_cluster'], df['cluster_corrected'])

print("=== Garden Plot Clustering Under Harvest-Window Endogeneity ===")
print(f"Adjusted Rand Index (Naive on raw features): {ari_naive:.3f}")
print(f"Adjusted Rand Index (Corrected via residuals): {ari_corrected:.3f}")
print(f"\nImprovement: {(ari_corrected - ari_naive):.3f}")
print(f"\nMisclassification (naive): {(df['cluster_naive'] != df['true_cluster']).sum()} / {len(df)}")
print(f"Misclassification (corrected): {(df['cluster_corrected'] != df['true_cluster']).sum()} / {len(df)}")

# **Visualization**
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

ax = axes[0]
for c in range(3):
    mask = df['true_cluster'] == c
    ax.scatter(df[mask]['soil_nitrogen'], df[mask]['sun_hours'], label=f'True {c}', alpha=0.6, s=50)
ax.set_xlabel('Soil Nitrogen')
ax.set_ylabel('Sun Hours')
ax.set_title('True Agronomic Clusters')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
for c in range(3):
    mask = df['cluster_naive'] == c
    ax.scatter(df[mask]['soil_nitrogen'], df[mask]['sun_hours'], label=f'Cluster {c}', alpha=0.6, s=50)
ax.set_xlabel('Soil Nitrogen')
ax.set_ylabel('Sun Hours')
ax.set_title(f'Naive K-means (ARI={ari_naive:.3f})')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[2]
for c in range(3):
    mask = df['cluster_corrected'] == c
    ax.scatter(residuals[mask]['soil_nitrogen'], residuals[mask]['sun_hours'], label=f'Cluster {c}', alpha=0.6, s=50)
ax.set_xlabel('Residual Soil Nitrogen')
ax.set_ylabel('Residual Sun Hours')
ax.set_title(f'Residualized K-means (ARI={ari_corrected:.3f})')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('garden_clustering.png', dpi=100)
print("\nPlot saved to garden_clustering.png")
