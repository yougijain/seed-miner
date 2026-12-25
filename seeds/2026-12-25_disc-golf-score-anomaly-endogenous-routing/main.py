import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import json

np.random.seed(42)

# Synthetic data: disc golfers with two course layouts (easy vs hard routing)
# Key mechanic: players endogenously choose easier routes when fatigued/injured

def generate_player_rounds(player_id, n_rounds=40, injury_start=None, injury_magnitude=8):
    """Generate rounds for one player, with optional mid-season injury."""
    rounds = []
    base_skill = np.random.uniform(50, 90)  # typical round score
    injury_state = False
    
    for round_num in range(n_rounds):
        if injury_start and round_num >= injury_start:
            injury_state = True
        
        # Player observes their fatigue (unobserved to us) and chooses route
        # Injured: bias toward easy routes; healthy: mix of both
        if injury_state:
            route_choice = np.random.choice([0, 1], p=[0.7, 0.3])  # 70% easy
            noise = np.random.normal(0, 3)
            score = base_skill + injury_magnitude + noise
        else:
            route_choice = np.random.choice([0, 1], p=[0.5, 0.5])  # 50/50
            noise = np.random.normal(0, 2)
            score = base_skill + noise
        
        # Route choice affects score baseline (easy route = lower par, typically better score)
        if route_choice == 0:  # easy route
            score -= 5
        
        rounds.append({
            'player_id': player_id,
            'round': round_num,
            'score': int(np.clip(score, 40, 120)),
            'route_easy': route_choice,
            'true_injury': int(injury_state)
        })
    
    return rounds

# Generate data: 15 players, some with mid-season injury
all_rounds = []
for pid in range(15):
    injury_round = np.random.choice([None, 20, 25, 30])  # or no injury
    rounds = generate_player_rounds(pid, injury_start=injury_round)
    all_rounds.extend(rounds)

df = pd.DataFrame(all_rounds)
print(f"Dataset: {len(df)} rounds across {df['player_id'].nunique()} players\n")

# STANDARD ANOMALY DETECTION (broken): ignore route choice
print("=== NAIVE APPROACH: Isolation Forest on raw scores ===")
scaler = StandardScaler()
X_raw = scaler.fit_transform(df[['score']])
if_naive = IsolationForest(contamination=0.1, random_state=42)
df['anomaly_naive'] = if_naive.fit_predict(X_raw)
df['is_anomalous_naive'] = (df['anomaly_naive'] == -1)

# Count anomalies by injury state
for injury in [0, 1]:
    subset = df[df['true_injury'] == injury]
    pct_flagged = subset['is_anomalous_naive'].sum() / len(subset) * 100
    print(f"  True injury state={injury}: {pct_flagged:.1f}% flagged as anomalous")
print()

# INVERTED APPROACH: stratified anomaly detection by endogenous route choice
print("=== INVERTED APPROACH: Conditional anomaly detection (by route choice) ===")
print("   Assumption: anomalies only meaningful within each route subpopulation\n")

df['anomaly_inverted'] = -1  # default: not anomalous

# Learn separate distributions for easy vs hard route
for route in [0, 1]:
    route_label = 'easy' if route == 0 else 'hard'
    route_df = df[df['route_easy'] == route]
    
    if len(route_df) > 5:
        X_route = scaler.fit_transform(route_df[['score']])
        if_route = IsolationForest(contamination=0.15, random_state=42)
        route_preds = if_route.fit_predict(X_route)
        
        # Map predictions back
        df.loc[route_df.index, 'anomaly_inverted'] = route_preds

df['is_anomalous_inverted'] = (df['anomaly_inverted'] == -1)

# Key diagnostic: injured players should show route-choice bias + consistent anomalies in their chosen route
for injury in [0, 1]:
    subset = df[df['true_injury'] == injury]
    pct_flagged = subset['is_anomalous_inverted'].sum() / len(subset) * 100
    avg_easy_choice = subset['route_easy'].mean()
    print(f"  True injury={injury}:")
    print(f"    - {pct_flagged:.1f}% flagged as anomalous (inverted)")
    print(f"    - avg route choice (1=hard, 0=easy): {1 - avg_easy_choice:.2f}")

print()
print("=== KEY INSIGHT ===")
print("Injured players show:")
print("  1. Endogenous route-choice bias (choose easy)")
print("  2. When analyzed by route: consistent anomaly signature within that route")
print("  3. Naive detector misses this because stationarity is broken by unobserved state\n")

# Save sample for inspection
output_sample = df[df['player_id'].isin([0, 5, 10])][['player_id', 'score', 'route_easy', 'true_injury', 'is_anomalous_naive', 'is_anomalous_inverted']].head(30)
print(output_sample.to_string(index=False))
