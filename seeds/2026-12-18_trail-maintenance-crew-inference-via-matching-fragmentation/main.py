import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import linear_sum_assignment
import json

np.random.seed(42)

# Generate synthetic trail condition data with hidden crew assignments
def generate_trail_data(n_trails=12, n_weeks=20, n_crews=3):
    """
    Generate trail condition time series with hidden crew maintenance patterns.
    Each crew maintains a fixed set of trails on rotating schedules.
    When a crew services their assigned trails, conditions improve sharply.
    Without crew knowledge, condition trajectories appear unmatchable.
    """
    crew_assignments = {}
    for crew_id in range(n_crews):
        crew_assignments[crew_id] = list(range(crew_id * 4, (crew_id + 1) * 4))
    
    data = []
    for week in range(n_weeks):
        for trail_id in range(n_trails):
            # Base degradation: conditions worsen each week without maintenance
            base_condition = 50 - (week * 1.5)
            
            # Find if this trail is serviced this week
            serviced = False
            for crew_id, trails in crew_assignments.items():
                if trail_id in trails:
                    # Crew services this trail every 3 weeks on rotating schedule
                    if week % 3 == crew_id % 3:
                        serviced = True
                        break
            
            # Condition jumps up after service, decays otherwise
            if serviced:
                condition = 85 + np.random.normal(0, 3)
            else:
                condition = max(10, base_condition + np.random.normal(0, 2))
            
            data.append({
                'week': week,
                'trail_id': trail_id,
                'condition': np.clip(condition, 0, 100),
                'true_crew': [c for c, t in crew_assignments.items() if trail_id in t][0]
            })
    
    return pd.DataFrame(data), crew_assignments

def condition_distance(ts1, ts2):
    """Euclidean distance between two condition time series."""
    return np.linalg.norm(ts1 - ts2)

def bipartite_match_trails(condition_matrix, week_start, week_end):
    """
    Attempt to match trails in [week_start, week_end) based on condition similarity.
    Returns (match_cost, n_matched_pairs, structural_coherence_score).
    If trails within a logical crew don't match well, cost is high.
    """
    subset = condition_matrix[(condition_matrix['week'] >= week_start) & 
                              (condition_matrix['week'] < week_end)]
    trails = sorted(subset['trail_id'].unique())
    n_trails = len(trails)
    
    if n_trails < 2:
        return 0, 0, 1.0
    
    # Build condition vectors for each trail
    trail_vectors = {}
    for trail in trails:
        trail_data = subset[subset['trail_id'] == trail].sort_values('week')
        trail_vectors[trail] = trail_data['condition'].values
    
    # Pad vectors to same length
    max_len = max(len(v) for v in trail_vectors.values())
    for trail in trail_vectors:
        v = trail_vectors[trail]
        if len(v) < max_len:
            trail_vectors[trail] = np.pad(v, (0, max_len - len(v)), mode='edge')
    
    # Build distance matrix
    vectors = [trail_vectors[t] for t in trails]
    dist_matrix = squareform(pdist(vectors, metric='euclidean'))
    
    # Bipartite matching: assign each trail to its most similar partner
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    match_cost = dist_matrix[row_ind, col_ind].sum()
    
    # Structural coherence: how many matched pairs are from same true crew?
    # (In reality, we wouldn't know true_crew, but we measure it here for validation)
    true_crews = subset.groupby('trail_id')['true_crew'].first()
    coherent_pairs = 0
    for i, j in zip(row_ind, col_ind):
        if i < j and true_crews[trails[i]] == true_crews[trails[j]]:
            coherent_pairs += 1
    
    n_matched = len(row_ind)
    coherence = coherent_pairs / max(1, n_matched // 2)
    
    return match_cost, n_matched, coherence

def detect_crew_fragmentation(df):
    """
    Roll a window across time and measure when matching breaks down.
    High fragmentation = unobserved crew scheduling is breaking trail similarity.
    """
    results = []
    week_window = 4
    
    for week_start in range(0, df['week'].max() - week_window, 2):
        week_end = week_start + week_window
        cost, n_matched, coherence = bipartite_match_trails(df, week_start, week_end)
        
        results.append({
            'window_start': week_start,
            'window_end': week_end,
            'match_cost': cost,
            'n_matched': n_matched,
            'coherence_score': coherence,
            'fragmentation': 1 - coherence  # High = poor crew structure captured
        })
    
    return pd.DataFrame(results)

if __name__ == '__main__':
    df, crews = generate_trail_data(n_trails=12, n_weeks=20, n_crews=3)
    
    print("=== Trail Maintenance Crew Inference via Matching Fragmentation ===")
    print(f"Generated {len(df)} condition records for {df['trail_id'].nunique()} trails over {df['week'].max()+1} weeks")
    print(f"Hidden crew assignments: {crews}\n")
    
    fragmentation_results = detect_crew_fragmentation(df)
    
    print("Fragmentation Analysis (rolling 4-week windows):")
    print(fragmentation_results.to_string(index=False))
    print()
    
    print("Interpretation:")
    print(f"  Mean fragmentation: {fragmentation_results['fragmentation'].mean():.3f}")
    print(f"  High fragmentation indicates bipartite matching is breaking down.")
    print(f"  This suggests unobserved crew routing is forcing condition trajectories")
    print(f"  to diverge from their natural similarity structure.\n")
    
    # Save for validation
    df.to_csv('trail_conditions.csv', index=False)
    fragmentation_results.to_csv('fragmentation_analysis.csv', index=False)
    with open('crews.json', 'w') as f:
        json.dump({str(k): v for k, v in crews.items()}, f)
    
    print("✓ Data and results saved.")
