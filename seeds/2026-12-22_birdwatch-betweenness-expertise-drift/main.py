import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict

np.random.seed(42)

# Synthetic dataset: 30 watchers, each with sightings from a pool of species
# Key structure: novice/intermediate watchers see common species (highly overlapping)
# Expert watchers see rare species (sparse overlap), creating a bimodal network

watchers = [f"W{i}" for i in range(30)]
species_pool = [f"S{i}" for i in range(50)]  # 50 possible species

# Skill assignment (unobserved ground truth)
skill = {}
for i in range(30):
    if i < 10:
        skill[f"W{i}"] = "novice"
    elif i < 20:
        skill[f"W{i}"] = "intermediate"
    else:
        skill[f"W{i}"] = "expert"

# Generate sightings
sightings = defaultdict(set)  # watcher -> set of species IDs

for watcher in watchers:
    tier = skill[watcher]
    if tier == "novice":
        # See common species (0-20), high overlap
        num_species = np.random.randint(8, 15)
        sightings[watcher] = set(np.random.choice(range(0, 20), num_species, replace=False))
    elif tier == "intermediate":
        # See mix of common and uncommon
        num_species = np.random.randint(12, 20)
        common = set(np.random.choice(range(0, 15), np.random.randint(5, 10), replace=False))
        uncommon = set(np.random.choice(range(15, 35), np.random.randint(5, 12), replace=False))
        sightings[watcher] = common | uncommon
    else:  # expert
        # See rare species (mostly 30-49), low overlap with others
        num_species = np.random.randint(15, 25)
        rare = set(np.random.choice(range(30, 50), num_species, replace=False))
        sightings[watcher] = rare

# Build co-sighting graph: edge between watchers if they share >= 2 species
G = nx.Graph()
G.add_nodes_from(watchers)

for i, w1 in enumerate(watchers):
    for w2 in watchers[i+1:]:
        overlap = len(sightings[w1] & sightings[w2])
        if overlap >= 2:
            G.add_edge(w1, w2, weight=overlap)

# Compute betweenness centrality
betweenness = nx.betweenness_centrality(G, weight="weight")

# Key insight: novice/intermediate watchers should have HIGH betweenness
# (they bridge rare-bird networks via common species). 
# Experts should have LOW betweenness (isolated in rare-species clusters).
# As expertise clustering strengthens, betweenness of bridge nodes collapses.

df_results = pd.DataFrame([
    {
        "watcher": w,
        "skill": skill[w],
        "betweenness": betweenness[w],
        "num_species": len(sightings[w]),
        "degree": G.degree(w)
    }
    for w in watchers
])

df_results = df_results.sort_values("betweenness", ascending=False)

print("\n=== Betweenness Centrality by Skill Tier ===")
for tier in ["novice", "intermediate", "expert"]:
    subset = df_results[df_results["skill"] == tier]
    print(f"\n{tier.upper()}:")
    print(f"  Mean betweenness: {subset['betweenness'].mean():.4f}")
    print(f"  Median degree: {subset['degree'].median():.0f}")
    print(f"  Top by betweenness:")
    print(subset.head(3)[["watcher", "betweenness", "num_species"]].to_string(index=False))

print("\n=== Structural Hypothesis ===")
print("SIGNAL: Novice/intermediate watchers have HIGH betweenness (bridge rare-bird clusters).")
print("        Experts have LOW betweenness (isolated in rare-species clusters).")
print("\nThis inversion of 'find connectors' suggests experts are SEGREGATED by rarity focus.")
print("\nIf betweenness collapse is sharp, graph suggests hidden skill stratification.")

print("\n=== Network Stats ===")
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
print(f"Density: {nx.density(G):.3f}")
print(f"Connected components: {nx.number_connected_components(G)}")
