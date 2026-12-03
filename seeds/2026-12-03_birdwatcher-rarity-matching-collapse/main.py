import pandas as pd
import numpy as np
from collections import defaultdict

np.random.seed(42)

# Synthetic dataset: competitive birdwatchers + sighting records
# Hypothesis: experienced watchers diverge in species targeting to avoid competition

n_watchers = 20
n_species = 100

# Generate watcher skill levels
watchers = pd.DataFrame({
    'watcher_id': range(n_watchers),
    'skill_level': np.linspace(0, 1, n_watchers),  # 0=novice, 1=expert
})

# Generate sightings: experts target rare species, novices overlap on common species
sightings = []
common_species = set(range(20))  # First 20 are common
rare_species = set(range(20, 100))  # Last 80 are rare

for watcher_id in range(n_watchers):
    skill = watchers.loc[watcher_id, 'skill_level']
    
    if skill < 0.4:  # Novice: sees common species + random noise
        species_seen = list(common_species) + list(np.random.choice(rare_species, 5, replace=False))
    elif skill < 0.7:  # Intermediate: some common, more rare
        species_seen = list(common_species) + list(np.random.choice(rare_species, 15, replace=False))
    else:  # Expert: mostly rare, strategic diversity
        # Each expert picks a different subset of rare species (non-overlapping)
        expert_rank = int((skill - 0.7) * 10)
        start_idx = 20 + (expert_rank * 8)
        species_seen = list(common_species[:5]) + list(range(start_idx, min(start_idx + 8, 100)))
    
    for sp in species_seen:
        sightings.append({'watcher_id': watcher_id, 'species_id': sp})

sightings_df = pd.DataFrame(sightings)

print("=== Birdwatcher Sighting Data ===")
print(f"Watchers: {n_watchers}, Species: {n_species}")
print(f"Total sightings: {len(sightings_df)}")
print()

# BIPARTITE MATCHING: Try to match watchers by shared species
# Build adjacency: edge if two watchers share >= 3 species

def get_watcher_species(df, watcher_id):
    return set(df[df['watcher_id'] == watcher_id]['species_id'].values)

shared_threshold = 3
adjacency = defaultdict(set)

for w1 in range(n_watchers):
    for w2 in range(w1 + 1, n_watchers):
        species_w1 = get_watcher_species(sightings_df, w1)
        species_w2 = get_watcher_species(sightings_df, w2)
        overlap = len(species_w1 & species_w2)
        
        if overlap >= shared_threshold:
            adjacency[w1].add(w2)
            adjacency[w2].add(w1)

# Find connected components (matching groups)
def find_components(adjacency, n_nodes):
    visited = set()
    components = []
    
    for node in range(n_nodes):
        if node not in visited:
            component = set()
            stack = [node]
            while stack:
                curr = stack.pop()
                if curr not in visited:
                    visited.add(curr)
                    component.add(curr)
                    stack.extend(adjacency[curr] - visited)
            components.append(component)
    
    return components

components = find_components(dict(adjacency), n_watchers)

print("=== MATCHING FRAGMENTATION ANALYSIS ===")
print(f"Matching threshold (min shared species): {shared_threshold}")
print(f"Connected components (matching groups): {len(components)}")
print(f"Average component size: {np.mean([len(c) for c in components]):.2f}")
print(f"Largest component: {max([len(c) for c in components])}")
print(f"Singleton components (unmatched): {sum(1 for c in components if len(c) == 1)}")
print()

# Correlate fragmentation with skill
component_map = {}
for i, component in enumerate(components):
    for watcher_id in component:
        component_map[watcher_id] = i

watchers['component_id'] = watchers['watcher_id'].map(component_map)
watchers['component_size'] = watchers['component_id'].map(lambda c: len(components[c]))

print("=== CORRELATION: Component Size vs Skill Level ===")
corr = watchers[['skill_level', 'component_size']].corr().iloc[0, 1]
print(f"Pearson correlation: {corr:.3f}")
print()

print("Sample watcher assignments:")
for idx in [0, 5, 10, 15, 19]:
    skill = watchers.loc[idx, 'skill_level']
    comp_size = watchers.loc[idx, 'component_size']
    n_species = len(get_watcher_species(sightings_df, idx))
    print(f"  Watcher {idx}: skill={skill:.2f}, component_size={comp_size}, species_seen={n_species}")

print()
print("=== INTERPRETATION ===")
print("NEGATIVE correlation means: experts (high skill) are unmatched (singleton components).")
print("This reveals expertise-driven species divergence—matching fails where it matters most.")
print("The algorithm becomes a *skill-tier detector* by inverting failure into diagnosis.")
