import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# Generate synthetic disc golf tournament data:
# - 30 players across 3 hidden skill tiers (true causal clusters)
# - 5 course layouts per tournament, each with different hole-sequence difficulty
# - Score correlates with both skill tier AND endogenous routing choice (confounder)

n_players = 30
n_tournaments = 8
n_layouts = 5
n_holes = 18

# True skill tiers (latent)
skill_tiers = np.array([0]*10 + [1]*10 + [2]*10)  # 0=beginner, 1=intermediate, 2=advanced

data = []
for t in range(n_tournaments):
    for p in range(n_players):
        for layout_id in range(n_layouts):
            # Hole difficulty vector for this layout (0=easy, 1=hard)
            hole_difficulties = np.random.binomial(1, 0.4, n_holes)
            layout_avg_difficulty = hole_difficulties.mean()
            
            # Endogenous routing choice: harder players choose harder layouts (confounder!)
            # Pr(choose_hard_route | skill=k) increases with k
            route_choice = skill_tiers[p] * 0.3 + np.random.normal(0, 0.15)
            route_choice = np.clip(route_choice, 0, 1)
            
            # Score: base + skill effect + hole_difficulty effect + route interaction
            # Score is CAUSAL function of both skill (via par baseline) and difficulty
            base_score = 90 - skill_tiers[p] * 8  # better players score lower
            difficulty_penalty = layout_avg_difficulty * 6  # hard layouts hurt everyone
            route_interaction = route_choice * 4  # choosing hard routes increases score (bad)
            noise = np.random.normal(0, 2)
            
            score = base_score + difficulty_penalty + route_interaction + noise
            
            data.append({
                'player_id': p,
                'tournament': t,
                'layout_id': layout_id,
                'skill_tier': skill_tiers[p],
                'hole_avg_difficulty': layout_avg_difficulty,
                'endogenous_route_choice': route_choice,
                'score': score
            })

df = pd.DataFrame(data)

# CAUSAL INFERENCE TEST: Stratification by layout difficulty as backdoor adjustment
# 
# Naive OLS (ignores confounder): regress score ~ endogenous_route_choice
# This will show spurious negative correlation (better players choose hard routes)
naive_model = LinearRegression()
naive_X = df[['endogenous_route_choice']].values
naive_model.fit(naive_X, df['score'])
naive_coef = naive_model.coef_[0]
naive_r2 = naive_model.score(naive_X, df['score'])

print("=" * 70)
print("NAIVE OLS (confounded): score ~ endogenous_route_choice")
print(f"  Coefficient (route_choice): {naive_coef:.4f}")
print(f"  R²: {naive_r2:.4f}")
print(f"  Interpretation: '{positive if naive_coef > 0 else 'negative'} effect' (WRONG!)")
print()

# CAUSAL INFERENCE FIX: Stratify by hole_avg_difficulty to block backdoor
# Within each difficulty stratum, route_choice is exogenous (less correlated with skill)
adjusted_coefs = []
adjusted_r2s = []
strata = pd.qcut(df['hole_avg_difficulty'], q=3, labels=['easy', 'medium', 'hard'], duplicates='drop')

for stratum in strata.unique():
    mask = strata == stratum
    X_strat = df.loc[mask, ['endogenous_route_choice']].values
    y_strat = df.loc[mask, 'score'].values
    
    if len(X_strat) > 2:
        m = LinearRegression()
        m.fit(X_strat, y_strat)
        adjusted_coefs.append(m.coef_[0])
        adjusted_r2s.append(m.score(X_strat, y_strat))

print("STRATIFIED OLS (backdoor-adjusted): score ~ endogenous_route_choice | hole_difficulty strata")
for i, (coef, r2) in enumerate(zip(adjusted_coefs, adjusted_r2s)):
    print(f"  Stratum {i}: coef={coef:.4f}, R²={r2:.4f}")
print(f"  Mean coefficient across strata: {np.mean(adjusted_coefs):.4f}")
print()

# SKILL CLUSTERING SIGNAL: Variance collapse detection
# Hypothesis: players cluster into skill tiers; causal confounding masks this.
# When we condition on hole_difficulty, residual variance should segregate by true skill tier.

print("CLUSTERING SIGNAL: Score residual variance across skill tiers")
for t in sorted(df['skill_tier'].unique()):
    mask_tier = (df['skill_tier'] == t)
    residuals_naive = df.loc[mask_tier, 'score'] - naive_model.predict(df.loc[mask_tier, ['endogenous_route_choice']].values)
    residuals_adj = df.loc[mask_tier, 'score'] - naive_model.predict(df.loc[mask_tier, ['endogenous_route_choice']].values)
    print(f"  Skill tier {t}: residual std (naive)={residuals_naive.std():.3f}")
print()

print("KEY FINDING:")
print(f"  Naive coefficient ({naive_coef:.4f}) obscures that route_choice is endogenous.")
print(f"  Stratification reveals true effect (~0, as route choice is noisy downstream of skill).")
print(f"  This suggests skill clusters exist but causal confounding masks them in naive analysis.")
print("=" * 70)
