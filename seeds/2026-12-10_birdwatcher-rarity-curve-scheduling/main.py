import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_watcher_history(num_watchers=20, num_trips=12):
    """
    Generate synthetic birdwatcher cumulative species discovery data.
    - Novice watchers: linear discovery (uniform effort → linear gain)
    - Expert watchers: power-law discovery (diminishing returns, hit rarity ceiling)
    """
    data = []
    for w_id in range(num_watchers):
        # Assign skill tier: novice (0-6), intermediate (7-13), expert (14-19)
        if w_id < 7:
            skill_tier = "novice"
            alpha = 0.95  # linear-ish exponent
        elif w_id < 14:
            skill_tier = "intermediate"
            alpha = 0.65  # moderate curve
        else:
            skill_tier = "expert"
            alpha = 0.40  # steep power-law curve
        
        cumul_species = []
        cumul_rarity_score = []
        base_discovery = 5 if skill_tier == "novice" else (8 if skill_tier == "intermediate" else 12)
        
        for trip in range(1, num_trips + 1):
            # Power-law: discovered_new = base * trip^(-alpha) + noise
            new_species = max(1, int(base_discovery * (trip ** (-alpha)) + np.random.normal(0, 0.5)))
            cumul_species.append(sum([max(1, int(base_discovery * (t ** (-alpha)) + np.random.normal(0, 0.5))) for t in range(1, trip + 1)]))
            
            # Rarity score: older discoveries are more common, newer are rarer
            # Simulate: rarity ∝ 1/frequency
            avg_rarity = 100 / (trip + 2)  # diminishing rarity as species accumulate
            cumul_rarity_score.append(cumul_species[-1] * avg_rarity / 100)
        
        data.append({
            "watcher_id": w_id,
            "skill_tier": skill_tier,
            "trip_count": num_trips,
            "final_species_count": cumul_species[-1],
            "discovery_curve_slope": (cumul_species[-1] - cumul_species[0]) / num_trips,
            "discovery_saturation": cumul_species[-1] / (cumul_species[5] + 1) if len(cumul_species) > 5 else 1.0,
            "cumul_species": cumul_species,
            "cumul_rarity": cumul_rarity_score,
            "curve_alpha": alpha
        })
    
    return pd.DataFrame(data)

def extract_curve_features(row):
    """
    Extract features capturing the shape of discovery curve.
    - Early-game speed: rate in trips 1-3
    - Late-game rate: rate in trips 9-12
    - Concavity proxy: (late_rate - early_rate) / early_rate (negative = power-law)
    """
    cumul = row["cumul_species"]
    early_rate = (cumul[2] - cumul[0]) / 3 if len(cumul) > 2 else 1
    late_rate = (cumul[-1] - cumul[-4]) / 4 if len(cumul) > 4 else 1
    concavity = (late_rate - early_rate) / (early_rate + 0.1)
    return early_rate, late_rate, concavity

def check_scheduling_feasibility(watcher_df, available_trip_slots=8):
    """
    Bin-packing constraint: assign watchers to available trip slots (time windows).
    Each trip slot has capacity & rarity-discovery cost.
    - Novices: linear cost (uniform per slot)
    - Experts: power-law cost (high upfront, then crashes)
    
    Returns: feasibility score and which watchers cause constraint violations.
    """
    # Trip slots have fixed durations and rarity-discovery budgets
    # Experts need specific slot *shapes* to match their discovery curve
    # Mismatch = infeasible assignment
    
    num_watchers = len(watcher_df)
    # Simplified: cost[w][s] = expected rarity discovery if watcher w uses slot s
    # Slots have different time windows (early season, mid, late)
    slot_types = ["early", "mid", "late"]  # represent temporal structure
    cost_matrix = []
    
    for _, row in watcher_df.iterrows():
        early_rate, late_rate, concavity = extract_curve_features(row)
        # Experts (negative concavity) need early slots; novices uniform
        if concavity < -0.3:  # Expert
            costs = [1.5, 1.0, 0.3]  # decay for expert (need early season)
        elif concavity < 0:  # Intermediate
            costs = [1.0, 1.0, 0.8]
        else:  # Novice
            costs = [1.0, 1.0, 1.0]
        cost_matrix.append(costs)
    
    cost_matrix = np.array(cost_matrix)
    
    # Bin-packing: minimize assignment cost such that each watcher → exactly one slot
    # and each slot ≤ capacity
    capacity_per_slot = int(np.ceil(num_watchers / len(slot_types))) + 1
    
    # Linear program: x[w,s] = 1 if watcher w assigned to slot s
    # min sum(cost[w,s] * x[w,s])
    # s.t. sum_s x[w,s] = 1 for all w
    #      sum_w x[w,s] <= capacity for all s
    
    c = cost_matrix.flatten()
    A_eq = []
    b_eq = []
    
    # Each watcher exactly one slot
    for w in range(num_watchers):
        row = [0] * (num_watchers * len(slot_types))
        for s in range(len(slot_types)):
            row[w * len(slot_types) + s] = 1
        A_eq.append(row)
        b_eq.append(1)
    
    A_ub = []
    b_ub = []
    # Capacity per slot
    for s in range(len(slot_types)):
        row = [0] * (num_watchers * len(slot_types))
        for w in range(num_watchers):
            row[w * len(slot_types) + s] = 1
        A_ub.append(row)
        b_ub.append(capacity_per_slot)
    
    bounds = [(0, 1)] * len(c)
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    
    if result.success:
        x_opt = result.x.reshape(num_watchers, len(slot_types))
        # Measure how "forced" assignments are: high cost = poor curve-slot match
        total_cost = result.fun
        infeasibility_score = max(0, total_cost - num_watchers)  # above baseline = stress
        return infeasibility_score, x_opt
    else:
        return np.inf, None

def diagnose_skill_from_feasibility(watcher_df):
    """
    Reverse direction: use scheduling feasibility as skill proxy.
    Cluster watchers by curve shape, then rank by how well their curves
    fit standard scheduling slots.
    """
    features = []
    for _, row in watcher_df.iterrows():
        early_rate, late_rate, concavity = extract_curve_features(row)
        features.append([early_rate, late_rate, concavity])
    
    features = np.array(features)
    # Cluster into skill groups
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(features)
    watcher_df["inferred_cluster"] = clusters
    
    # Rank clusters by average concavity (more negative = more expert)
    cluster_concavity = {}
    for c in range(3):
        mask = clusters == c
        avg_concavity = features[mask, 2].mean()
        cluster_concavity[c] = avg_concavity
    
    # Sort: most negative = highest skill
    skill_ranking = sorted(cluster_concavity.items(), key=lambda x: x[1])
    cluster_to_skill = {c: ["novice", "intermediate", "expert"][i] for i, (c, _) in enumerate(skill_ranking)}
    watcher_df["inferred_skill"] = watcher_df["inferred_cluster"].map(cluster_to_skill)
    
    return watcher_df, cluster_to_skill

def main():
    print("=== Birdwatcher Skill Inference via Scheduling Feasibility ===")
    print()
    
    # Generate synthetic data
    watcher_df = generate_watcher_history(num_watchers=20, num_trips=12)
    print(f"Generated {len(watcher_df)} watchers with 12 trips each.")
    print(f"True skill distribution: {watcher_df['skill_tier'].value_counts().to_dict()}")
    print()
    
    # Infer skill from curve shape using clustering + feasibility
    watcher_df, cluster_map = diagnose_skill_from_feasibility(watcher_df)
    
    # Check scheduling feasibility
    infeasibility_score, assignment = check_scheduling_feasibility(watcher_df, available_trip_slots=8)
    print(f"Trip scheduling infeasibility score: {infeasibility_score:.3f}")
    print(f"(Higher = more constraint stress from incompatible discovery curves)")
    print()
    
    # Accuracy
    accuracy = (watcher_df["skill_tier"] == watcher_df["inferred_skill"]).mean()
    print(f"Skill inference accuracy: {accuracy:.2%}")
    print()
    print("Sample predictions:")
    print(watcher_df[["watcher_id", "skill_tier", "inferred_skill", "final_species_count", "discovery_saturation"]].head(10))

if __name__ == "__main__":
    main()
