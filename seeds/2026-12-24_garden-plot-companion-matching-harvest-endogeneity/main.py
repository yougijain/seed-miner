import pandas as pd
import numpy as np
from itertools import combinations
import json

np.random.seed(42)

# Generate synthetic gardener dataset with harvest-timing endogeneity
num_gardeners = 20
gardens = []

for i in range(num_gardeners):
    soil_pref = np.random.choice(['acidic', 'neutral', 'alkaline'])
    sun_hours = np.random.randint(2, 8)
    water_access = np.random.choice(['low', 'medium', 'high'])
    
    # Endogenous harvest-window constraint: grouped into 3 planting cohorts
    # Gardeners in same cohort MUST start planting within 2 weeks of each other
    planting_cohort = np.random.randint(0, 3)
    planting_week = planting_cohort * 4 + np.random.randint(0, 2)
    
    # Harvest window is 12 weeks after planting (sequential constraint)
    harvest_start = planting_week
    harvest_end = planting_week + 12
    
    gardens.append({
        'gardener_id': f'G{i}',
        'soil_pref': soil_pref,
        'sun_hours': sun_hours,
        'water_access': water_access,
        'planting_cohort': planting_cohort,
        'harvest_start': harvest_start,
        'harvest_end': harvest_end
    })

df = pd.DataFrame(gardens)

# Compute basic compatibility (ignoring harvest windows)
def basic_compatibility(r1, r2):
    """Score gardener pair compatibility on soil/sun/water (0-3)"""
    score = 0
    if r1['soil_pref'] == r2['soil_pref']:
        score += 1
    if abs(r1['sun_hours'] - r2['sun_hours']) <= 1:
        score += 1
    if r1['water_access'] == r2['water_access']:
        score += 1
    return score

# Compute harvest-window feasibility
def harvest_overlap(r1, r2):
    """Check if two gardeners have overlapping harvest windows (feasible for companion planting)"""
    overlap_start = max(r1['harvest_start'], r2['harvest_start'])
    overlap_end = min(r1['harvest_end'], r2['harvest_end'])
    return overlap_start < overlap_end

# Build compatibility matrix
compat_matrix = {}
feasible_matrix = {}

for i, j in combinations(range(len(df)), 2):
    r1 = df.iloc[i]
    r2 = df.iloc[j]
    pair_key = (r1['gardener_id'], r2['gardener_id'])
    
    compat_matrix[pair_key] = basic_compatibility(r1, r2)
    feasible_matrix[pair_key] = harvest_overlap(r1, r2)

# Greedy bipartite matching: maximize basic compatibility WITHOUT considering harvest windows
def greedy_matching_no_constraints(compat_matrix, n_gardeners):
    """Greedy matching on compatibility only"""
    matched = set()
    matches = []
    sorted_pairs = sorted(compat_matrix.items(), key=lambda x: x[1], reverse=True)
    
    for (g1, g2), score in sorted_pairs:
        if g1 not in matched and g2 not in matched:
            matches.append((g1, g2, score))
            matched.add(g1)
            matched.add(g2)
    return matches, matched

# Greedy matching WITH harvest-window feasibility constraint
def greedy_matching_with_constraints(compat_matrix, feasible_matrix, n_gardeners):
    """Greedy matching that respects harvest-window feasibility"""
    matched = set()
    matches = []
    # Sort by compatibility, but filter only feasible pairs
    sorted_pairs = [
        (k, v) for k, v in sorted(compat_matrix.items(), key=lambda x: x[1], reverse=True)
        if feasible_matrix.get(k, False)
    ]
    
    for (g1, g2), score in sorted_pairs:
        if g1 not in matched and g2 not in matched:
            matches.append((g1, g2, score))
            matched.add(g1)
            matched.add(g2)
    return matches, matched

matches_unconstrained, matched_unconstrained = greedy_matching_no_constraints(compat_matrix, len(df))
matches_constrained, matched_constrained = greedy_matching_with_constraints(compat_matrix, feasible_matrix, len(df))

# Diagnostic: how many high-compatibility pairs become infeasible?
high_compat_pairs = [(k, v) for k, v in compat_matrix.items() if v >= 2]
infeasible_high_compat = [
    (k, compat_matrix[k]) for k in [p[0] for p in high_compat_pairs]
    if not feasible_matrix.get(k, False)
]

results = {
    'num_gardeners': len(df),
    'matches_ignoring_harvest': len(matches_unconstrained),
    'matches_respecting_harvest': len(matches_constrained),
    'matches_lost': len(matches_unconstrained) - len(matches_constrained),
    'high_compat_pairs_total': len(high_compat_pairs),
    'high_compat_pairs_infeasible': len(infeasible_high_compat),
    'inference': 'Harvest-window endogeneity fragments the matchable set by '
                 f'{len(matches_unconstrained) - len(matches_constrained)} pairs. '
                 f'Of {len(high_compat_pairs)} highly-compatible pairs, '
                 f'{len(infeasible_high_compat)} are unmatchable due to non-overlapping harvest windows.'
}

print(json.dumps(results, indent=2))
print('\n--- Unconstrained Matches (top 5) ---')
for g1, g2, score in sorted(matches_unconstrained, key=lambda x: x[2], reverse=True)[:5]:
    feas = feasible_matrix.get((g1, g2), False)
    print(f'{g1} <-> {g2} | compat={score} | harvest_feasible={feas}')

print('\n--- Constrained Matches (top 5) ---')
for g1, g2, score in sorted(matches_constrained, key=lambda x: x[2], reverse=True)[:5]:
    print(f'{g1} <-> {g2} | compat={score}')
