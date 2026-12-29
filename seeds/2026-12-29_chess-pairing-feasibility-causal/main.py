import numpy as np
import pandas as pd
from scipy.stats import linregress
from itertools import combinations

np.random.seed(42)

def simulate_tournament(n_players=20, n_rounds=4, skill_tiers=3, volatility_hidden=False):
    """Simulate youth chess tournament with endogenous rating volatility."""
    players = np.arange(n_players)
    true_tier = np.repeat(np.arange(skill_tiers), n_players // skill_tiers)
    base_ratings = 1600 - (true_tier * 200) + np.random.normal(0, 50, n_players)
    
    rounds_data = []
    ratings = base_ratings.copy()
    
    for rnd in range(n_rounds):
        if volatility_hidden and rnd == 2:
            shock = np.random.binomial(1, 0.5, n_players) * np.random.normal(0, 150, n_players)
            ratings += shock
        
        pairings = greedy_pairing(players, ratings)
        feasibility = len(pairings) == n_players // 2
        
        for p1, p2 in pairings:
            result = 1 if ratings[p1] > ratings[p2] + np.random.normal(0, 50) else 0
            rating_change = 32 * (result - 0.5)
            rounds_data.append({
                'round': rnd,
                'player_id': p1,
                'opponent_id': p2,
                'rating_before': ratings[p1],
                'rating_after': ratings[p1] + rating_change,
                'pairing_feasibility': feasibility,
                'true_tier': true_tier[p1]
            })
            ratings[p1] += rating_change
    
    return pd.DataFrame(rounds_data), ratings, base_ratings, true_tier

def greedy_pairing(players, ratings):
    """Greedy pairing: match closest-rated available players."""
    sorted_players = players[np.argsort(-ratings[players])]
    paired = set()
    pairings = []
    
    for p1 in sorted_players:
        if p1 in paired:
            continue
        candidates = [p for p in sorted_players if p not in paired and p != p1]
        if not candidates:
            continue
        p2 = min(candidates, key=lambda x: abs(ratings[p1] - ratings[x]))
        pairings.append((p1, p2))
        paired.update([p1, p2])
    
    return pairings

def measure_feasibility_collapse(df):
    """Measure when pairing feasibility drops as rating volatility increases."""
    df_grouped = df.groupby('round').agg({
        'pairing_feasibility': 'mean',
        'rating_before': 'std'
    }).reset_index()
    
    slope, intercept, r_value, p_value, stderr = linregress(
        df_grouped['rating_before'], 
        df_grouped['pairing_feasibility']
    )
    
    return {
        'feasibility_slope': slope,
        'feasibility_pvalue': p_value,
        'rating_volatility_effect': r_value ** 2
    }

def invert_causal_question(df_stable, df_volatile):
    """Invert causal inference: use feasibility collapse to detect unobserved volatility."""
    stable_effect = measure_feasibility_collapse(df_stable)
    volatile_effect = measure_feasibility_collapse(df_volatile)
    
    detection_power = abs(volatile_effect['feasibility_slope'] - stable_effect['feasibility_slope'])
    
    return {
        'stable_tournament': stable_effect,
        'volatile_tournament': volatile_effect,
        'causal_signal_strength': detection_power
    }

df_stable, _, _, _ = simulate_tournament(n_players=20, n_rounds=4, volatility_hidden=False)
df_volatile, _, _, _ = simulate_tournament(n_players=20, n_rounds=4, volatility_hidden=True)

result = invert_causal_question(df_stable, df_volatile)

print("=== CAUSAL INFERENCE: FEASIBILITY COLLAPSE AS VOLATILITY DETECTOR ===")
print(f"\nStable tournament feasibility trend slope: {result['stable_tournament']['feasibility_slope']:.4f}")
print(f"Volatile tournament feasibility trend slope: {result['volatile_tournament']['feasibility_slope']:.4f}")
print(f"\nDetection power (causal signal strength): {result['causal_signal_strength']:.4f}")
print("\nInterpretation:")
print("  If volatile tournament shows MORE NEGATIVE slope, hidden rating shocks")
print("  make pairing optimization *infeasible* → rounds become harder to pair fairly.")
print("  Standard causal inference would ask 'did pairing affect rating?'")
print("  We invert to ask: 'does pairing INFEASIBILITY reveal unobserved rating volatility?'")
print(f"\nRaw feasibility collapse effect size: {result['causal_signal_strength']:.4f}")
