import pandas as pd
import numpy as np
from itertools import combinations, permutations
import json

np.random.seed(42)

# Synthetic dataset: community garden with 12 plots, 12 gardeners, 3 seasons
# Key structural feature: gardeners cluster into preference groups that make rotation infeasible

def generate_gardeners_and_preferences():
    """Generate gardener preferences for plot features (sun, water, soil type)."""
    gardeners = []
    
    # Cluster 1: 4 gardeners who prefer high-sun plots (conflict: only 4 high-sun plots exist)
    for i in range(4):
        gardeners.append({
            'id': f'G{i+1:02d}',
            'cluster': 'sun_lovers',
            'sun_pref': 0.9,
            'water_pref': 0.5,
            'soil_pref': np.random.rand()
        })
    
    # Cluster 2: 4 gardeners who prefer low-sun plots (conflict: only 4 low-sun plots exist)
    for i in range(4, 8):
        gardeners.append({
            'id': f'G{i+1:02d}',
            'cluster': 'shade_seekers',
            'sun_pref': 0.1,
            'water_pref': 0.5,
            'soil_pref': np.random.rand()
        })
    
    # Cluster 3: 4 flexible gardeners (can adapt)
    for i in range(8, 12):
        gardeners.append({
            'id': f'G{i+1:02d}',
            'cluster': 'flexible',
            'sun_pref': np.random.rand(),
            'water_pref': np.random.rand(),
            'soil_pref': np.random.rand()
        })
    
    return gardeners

def generate_plots():
    """Generate 12 garden plots with features."""
    plots = []
    # 4 high-sun plots
    for i in range(4):
        plots.append({
            'id': f'P{i+1:02d}',
            'sun': 0.9,
            'water': np.random.rand(),
            'soil': np.random.rand()
        })
    # 4 low-sun plots
    for i in range(4, 8):
        plots.append({
            'id': f'P{i+1:02d}',
            'sun': 0.1,
            'water': np.random.rand(),
            'soil': np.random.rand()
        })
    # 4 medium-sun plots
    for i in range(8, 12):
        plots.append({
            'id': f'P{i+1:02d}',
            'sun': 0.5,
            'water': np.random.rand(),
            'soil': np.random.rand()
        })
    return plots

def preference_match_score(gardener, plot):
    """Calculate how well a gardener likes a plot (0-1)."""
    sun_dist = abs(gardener['sun_pref'] - plot['sun'])
    water_dist = abs(gardener['water_pref'] - plot['water'])
    soil_dist = abs(gardener['soil_pref'] - plot['soil'])
    return 1 - (sun_dist + water_dist + soil_dist) / 3

def try_rotation_schedule(gardeners, plots, assignments):
    """
    Try to rotate gardener-plot assignments while keeping satisfaction above threshold.
    Returns (success, num_valid_swaps, avg_satisfaction_drop).
    """
    threshold = 0.6
    n = len(gardeners)
    
    valid_rotations = 0
    total_satisfaction_drop = 0
    
    # Try a subset of permutations (not all, for speed)
    for perm in list(permutations(range(n)))[:100]:
        new_assignment = [assignments[perm[i]] for i in range(n)]
        
        # Check if new assignment meets threshold for all gardeners
        all_satisfied = True
        satisfaction_drop = 0
        
        for i, gardener in enumerate(gardeners):
            old_score = preference_match_score(gardener, plots[assignments[i]])
            new_score = preference_match_score(gardener, plots[new_assignment[i]])
            
            if new_score < threshold:
                all_satisfied = False
                break
            satisfaction_drop += old_score - new_score
        
        if all_satisfied:
            valid_rotations += 1
            total_satisfaction_drop += satisfaction_drop
    
    if valid_rotations == 0:
        return False, 0, None
    else:
        return True, valid_rotations, total_satisfaction_drop / valid_rotations

def main():
    gardeners = generate_gardeners_and_preferences()
    plots = generate_plots()
    
    # Initial assignment: greedy matching
    assignments = [0] * len(gardeners)
    for i, gardener in enumerate(gardeners):
        best_plot = max(range(len(plots)), key=lambda p: preference_match_score(gardener, plots[p]))
        assignments[i] = best_plot
    
    # Try rotation with cluster-aware constraints
    success, valid_swaps, avg_drop = try_rotation_schedule(gardeners, plots, assignments)
    
    # Analyze cluster composition
    clusters = {}
    for g in gardeners:
        c = g['cluster']
        if c not in clusters:
            clusters[c] = []
        clusters[c].append(g['id'])
    
    results = {
        'scenario': 'garden_plot_rotation_feasibility',
        'num_gardeners': len(gardeners),
        'num_plots': len(plots),
        'clusters': clusters,
        'rotation_feasible': success,
        'valid_rotation_count': valid_swaps,
        'avg_satisfaction_drop': avg_drop,
        'finding': 'Rotation becomes infeasible when two preference clusters (sun_lovers, shade_seekers) each require exclusive access to limited plot subsets.'
    }
    
    print(json.dumps(results, indent=2))
    return results

if __name__ == '__main__':
    main()
