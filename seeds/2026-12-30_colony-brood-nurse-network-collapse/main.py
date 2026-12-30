import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict

np.random.seed(42)

# Synthetic dataset: 20 colonies over 12 weeks
# Each colony has metadata: brood strength, disease pressure (unobserved), isolation score
colonies = {}
for i in range(20):
    colonies[i] = {
        'brood_strength': np.random.randint(5, 15),
        'hidden_disease': np.random.choice([0, 1], p=[0.7, 0.3]),  # 1 = infected
        'week_isolation': {}  # will fill week by week
    }

# Simulate 12 weeks of data
weekly_edges = {}
weekly_density = {}
weekly_local_clustering = defaultdict(list)

for week in range(12):
    G = nx.Graph()
    G.add_nodes_from(range(20))
    
    edges = []
    # Healthy colonies share brood/nurse with neighbors (baseline)
    for i in range(20):
        # Disease pressure increases isolation endogenously
        disease_factor = colonies[i]['hidden_disease'] * 0.6
        
        # Brood strength drives sharing behavior
        brood_factor = colonies[i]['brood_strength'] / 15.0
        
        # Sharing probability = high baseline minus disease pressure
        share_prob = 0.6 * brood_factor - disease_factor
        
        # Add edges to 2-4 random other colonies if above threshold
        if share_prob > 0.1:
            n_partners = np.random.randint(2, 5)
            partners = np.random.choice([j for j in range(20) if j != i], 
                                       size=min(n_partners, 15), replace=False)
            for j in partners:
                if np.random.rand() < share_prob:
                    edges.append((i, j))
                    colonies[i]['week_isolation'][week] = False
        else:
            colonies[i]['week_isolation'][week] = True
    
    G.add_edges_from(edges)
    weekly_edges[week] = edges
    weekly_density[week] = nx.density(G)
    
    # Measure local clustering (sensitivity to isolated pockets)
    for node in G.nodes():
        if G.degree(node) > 0:
            weekly_local_clustering[week].append(nx.clustering(G, node))

# Detect collapse: compare first half vs second half
early_density = np.mean([weekly_density[w] for w in range(6)])
late_density = np.mean([weekly_density[w] for w in range(6, 12)])
density_drop = early_density - late_density

# Measure neighborhood fragmentation: std of local clustering coefficients
early_clustering_std = np.std([c for w in range(6) for c in weekly_local_clustering[w]])
late_clustering_std = np.std([c for w in range(6, 12) for c in weekly_local_clustering[w]])

print("=== COLONY BROOD-NURSE NETWORK COLLAPSE ANALYSIS ===")
print(f"\nGlobal Density Drop (early→late): {early_density:.3f} → {late_density:.3f} (Δ={density_drop:.3f})")
print(f"Local Clustering Variance (early→late): σ={early_clustering_std:.3f} → σ={late_clustering_std:.3f}")
print(f"\nInterpretation: Density drop + clustering variance ↑ suggests endogenous fragmentation.")

# Hypothesis: compare isolated colonies to disease status
isolated_weeks = {i: sum(1 for w in range(12) if colonies[i]['week_isolation'].get(w, False)) 
                  for i in range(20)}

print(f"\n=== DISEASE-ISOLATION CORRELATION ===")
diseased = [i for i in range(20) if colonies[i]['hidden_disease'] == 1]
healthy = [i for i in range(20) if colonies[i]['hidden_disease'] == 0]

mean_isolation_diseased = np.mean([isolated_weeks[i] for i in diseased])
mean_isolation_healthy = np.mean([isolated_weeks[i] for i in healthy])

print(f"Avg isolation weeks (diseased colonies): {mean_isolation_diseased:.1f}/12")
print(f"Avg isolation weeks (healthy colonies): {mean_isolation_healthy:.1f}/12")
print(f"\nEffect size: {mean_isolation_diseased - mean_isolation_healthy:.2f} weeks difference")

# Visualize global trajectory
import json
output = {
    'weekly_density': {str(w): weekly_density[w] for w in range(12)},
    'density_drop': float(density_drop),
    'isolated_colony_count': sum(1 for i in isolated_weeks if isolated_weeks[i] > 6),
    'disease_isolation_effect': float(mean_isolation_diseased - mean_isolation_healthy)
}
print(f"\n=== SUMMARY ===")
print(json.dumps(output, indent=2))
