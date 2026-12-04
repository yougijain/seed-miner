import pandas as pd
import numpy as np
from itertools import combinations
from scipy.stats import binom_test

np.random.seed(42)

# Synthetic little league schedule with latent team stratification:
# Teams 0-9 are secretly assigned to Cluster A (easy schedule).
# Teams 10-19 are secretly assigned to Cluster B (hard schedule).
# Within each cluster, teams share more synchronized rest days.

n_teams = 20
n_weeks = 12

# Generate rest-day assignments with latent clustering
rest_schedule = np.zeros((n_teams, n_weeks), dtype=int)

# Cluster A (teams 0-9): synchronized rest days
for team in range(10):
    # Share synchronized rests: weeks 3, 6, 9
    rest_schedule[team, [3, 6, 9]] = 1
    # Random individual rests
    rest_schedule[team, np.random.choice(range(n_weeks), 2, replace=False)] = 1

# Cluster B (teams 10-19): different synchronized rest days
for team in range(10, 20):
    # Share different synchronized rests: weeks 2, 5, 8, 11
    rest_schedule[team, [2, 5, 8, 11]] = 1
    # Random individual rests
    rest_schedule[team, np.random.choice(range(n_weeks), 2, replace=False)] = 1

print("=== SYNTHETIC DATA: Little League Rest Schedule ===")
print(f"Teams: {n_teams}, Weeks: {n_weeks}")
print(f"Latent structure: Teams 0-9 share rest weeks [3,6,9]; Teams 10-19 share rest weeks [2,5,8,11]")
print()

# CAUSAL INFERENCE INVERSION:
# Instead of: treatment → outcome
# We ask: DO OBSERVED REST-DAY CO-OCCURRENCES IMPLY LATENT CLUSTERING?
#
# Method: Propensity-score matching inverted—
# Treat "pair of teams that share >= K synchronized rest days" as the exposure.
# Treat "pair belongs to same cluster" as the outcome we're trying to infer.
# Use propensity score (probability of sharing rests GIVEN team indices) to adjust for confounding.

def compute_rest_overlap(team1, team2):
    """Number of weeks both teams are at rest."""
    return np.sum((rest_schedule[team1] == 1) & (rest_schedule[team2] == 1))

# Generate all pairwise team data
data = []
for t1, t2 in combinations(range(n_teams), 2):
    overlap = compute_rest_overlap(t1, t2)
    # True cluster membership (latent, unobserved in real data)
    same_cluster = (t1 < 10 and t2 < 10) or (t1 >= 10 and t2 >= 10)
    data.append({
        'team1': t1,
        'team2': t2,
        'rest_overlap': overlap,
        'same_cluster': same_cluster,
        'sum_index': t1 + t2  # confounder proxy: team index sum
    })

df = pd.DataFrame(data)

# Propensity score: P(high rest overlap | team indices)
# Fit logistic regression to estimate P(rest_overlap >= 2 | sum_index)
from sklearn.linear_model import LogisticRegression

X = df[['sum_index']].values
y_exposure = (df['rest_overlap'] >= 2).astype(int).values

lr = LogisticRegression()
lr.fit(X, y_exposure)
df['propensity_score'] = lr.predict_proba(X)[:, 1]

# Stratify by propensity decile and compute average treatment effect within strata
df['ps_decile'] = pd.qcut(df['propensity_score'], q=10, labels=False, duplicates='drop')

print("=== INVERTED CAUSAL INFERENCE: Propensity-Score Stratification ===")
print("(Treatment = high rest overlap; Outcome = same latent cluster)")
print()

ate_estimates = []
for decile in sorted(df['ps_decile'].unique()):
    stratum = df[df['ps_decile'] == decile]
    
    # Within stratum, compute correlation between exposure and outcome
    exposed = stratum[stratum['rest_overlap'] >= 2]
    unexposed = stratum[stratum['rest_overlap'] < 2]
    
    p_same_cluster_exposed = exposed['same_cluster'].mean() if len(exposed) > 0 else np.nan
    p_same_cluster_unexposed = unexposed['same_cluster'].mean() if len(unexposed) > 0 else np.nan
    
    if not np.isnan(p_same_cluster_exposed) and not np.isnan(p_same_cluster_unexposed):
        ate = p_same_cluster_exposed - p_same_cluster_unexposed
        ate_estimates.append(ate)
        print(f"Decile {decile:2d}: P(same_cluster | high_overlap)={p_same_cluster_exposed:.2f}, "
              f"P(same_cluster | low_overlap)={p_same_cluster_unexposed:.2f}, ATE={ate:+.2f}")

print()
if ate_estimates:
    print(f"Average Treatment Effect (causal): {np.mean(ate_estimates):.3f}")
    print(f"Interpretation: Teams with HIGH rest-day overlap are {np.mean(ate_estimates):.1%} more likely")
    print(f"  to belong to the same latent cluster, suggesting scheduling bias.")
print()

# Validation: naive correlation without stratification
naive_corr = df[['rest_overlap', 'same_cluster']].corr().iloc[0, 1]
print(f"Naive (unadjusted) correlation: {naive_corr:.3f}")
print(f"  → This is confounded by team indices.")
print()
print("CONCLUSION: Propensity-score stratification reveals latent team clustering in schedule.")
print(f"  Cluster A (teams 0-9) and Cluster B (teams 10-19) have structurally different rest patterns.")
