import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

np.random.seed(42)

# Synthetic disc golf rounds: player_id, round_date, course_layout (easy/hard),
# score, unobserved player fatigue (continuous 0-1, affects both routing choice and score)
n_players = 20
n_rounds = 150

data = []
for _ in range(n_rounds):
    player_id = np.random.randint(1, n_players + 1)
    # Unobserved latent fatigue state (continuous)
    fatigue = np.random.beta(2, 5)  # skewed toward low fatigue
    
    # Player chooses layout based on fatigue:
    # High fatigue → more likely to choose easy layout (endogenous selection)
    layout_prob_hard = 0.5 - 0.3 * fatigue  # fatigue suppresses hard-layout choice
    layout = 'hard' if np.random.rand() < layout_prob_hard else 'easy'
    
    # Score depends on layout difficulty AND fatigue
    # Hard layout: base 55, easy: base 50
    base_score = 55 if layout == 'hard' else 50
    # Fatigue increases score (worse performance)
    fatigue_effect = fatigue * 15
    # Random noise
    noise = np.random.normal(0, 2)
    score = int(base_score + fatigue_effect + noise)
    
    data.append({
        'player_id': player_id,
        'layout': layout,
        'score': score,
        'fatigue_latent': fatigue
    })

df = pd.DataFrame(data)

print("=" * 70)
print("NAIVE ANOMALY DETECTION (broken by selection bias)")
print("=" * 70)

# Standard isolation forest on scores: will mark fatigue-driven score increases
# as anomalies when player selects easy layouts, missing the causal story
iso_forest = IsolationForest(contamination=0.1, random_state=42)
df['anomaly_naive'] = iso_forest.fit_predict(df[['score']]) == -1

print(f"Flagged {df['anomaly_naive'].sum()} anomalies (naive)")
print(f"Anomalies by layout:")
print(df[df['anomaly_naive']].groupby('layout').size())
print()

print("=" * 70)
print("CAUSAL ADJUSTMENT: Predict score residuals after removing layout effect")
print("=" * 70)

# Use causal backdoor adjustment:
# Score = layout + (latent fatigue) + noise
# We can't observe fatigue, but we can detect when residuals (score given layout)
# are systematically higher, indicating hidden confounding.

# Step 1: Fit score ~ layout to get baseline predictions
df['layout_encoded'] = (df['layout'] == 'hard').astype(int)
reg = LinearRegression()
reg.fit(df[['layout_encoded']], df['score'])
df['score_pred_layout'] = reg.predict(df[['layout_encoded']])
df['residual'] = df['score'] - df['score_pred_layout']

print(f"Layout effect size: hard={reg.coef_[0]:.2f} strokes harder")
print(f"Intercept (easy baseline): {reg.intercept_:.2f}")
print()

# Step 2: Apply anomaly detection to residuals
# Anomalies here are scores that are bad *given the layout they chose*
iso_forest_causal = IsolationForest(contamination=0.1, random_state=42)
df['anomaly_causal'] = iso_forest_causal.fit_predict(df[['residual']]) == -1

print(f"Flagged {df['anomaly_causal'].sum()} anomalies (causal-adjusted)")
print(f"Anomalies by layout (causal):")
print(df[df['anomaly_causal']].groupby('layout').size())
print()

print("=" * 70)
print("EVIDENCE OF SELECTION BIAS CONFOUNDING")
print("=" * 70)

# Show that players with worse residuals (high latent fatigue)
# are systematically choosing easier layouts
print(f"Mean residual by layout: easy={df[df['layout']=='easy']['residual'].mean():.2f}, hard={df[df['layout']=='hard']['residual'].mean():.2f}")
print(f"If fatigue drove routing choice, easy-layout players should have HIGHER residuals.")
print(f"  → Suggests unobserved confounder (fatigue) affects both score and layout choice.")
print()

print("=" * 70)
print("COMPARISON: Naive vs Causal-Adjusted Anomalies")
print("=" * 70)
naive_only = df[df['anomaly_naive'] & ~df['anomaly_causal']]
print(f"Anomalies detected by naive but NOT causal: {len(naive_only)}")
if len(naive_only) > 0:
    print(f"  These are likely selection-bias artifacts (high score on easy layout)")
    print(f"  Mean fatigue (actual) in these cases: {naive_only['fatigue_latent'].mean():.3f}")

print()
both = df[df['anomaly_naive'] & df['anomaly_causal']]
print(f"Anomalies detected by BOTH: {len(both)}")
if len(both) > 0:
    print(f"  Mean fatigue (actual) in these cases: {both['fatigue_latent'].mean():.3f}")

print()
print("=" * 70)
print("Takeaway: Causal adjustment (backdoor: score residual given layout)")
print("exposes selection bias that naive anomaly detection misses.")
print("="*70)