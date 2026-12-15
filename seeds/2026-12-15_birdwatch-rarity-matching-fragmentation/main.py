import numpy as np
import pandas as pd
from collections import defaultdict
from itertools import combinations

np.random.seed(42)

# Synthetic dataset: competitive birdwatchers' observed rare-bird species (last season)
# Hypothesis: novice watchers overlap heavily in species pursuit (all go for same flashy rarities)
#             expert watchers diverge sharply (each pursues orthogonal rare-bird niches)

def generate_watcher_data(n_watchers=30, expertise_threshold=50):
    """Generate species lists for watchers split into novice/expert cohorts."""
    all_rare_birds = set(range(100))  # 100 possible rare species
    watchers = {}
    
    for i in range(n_watchers):
        is_expert = i >= expertise_threshold
        if is_expert:
            # Experts: each claims ~15 rare birds, strategically non-overlapping
            # (simulates ecological specialization or niche pursuit)
            start = 10 + (i - expertise_threshold) * 5
            species = set(range(start, min(start + 15, 100)))
        else:
            # Novices: all cluster around same 20 "famous" rare birds
            core_species = set(range(20))
            # + some random noise
            noise = np.random.choice(range(20, 100), size=5, replace=False)
            species = core_species | set(noise)
        
        watchers[f"watcher_{i}"] = species
    
    return watchers

def jaccard_overlap(species_a, species_b):
    """Compute Jaccard similarity between two species sets."""
    if len(species_a | species_b) == 0:
        return 0
    return len(species_a & species_b) / len(species_a | species_b)

def bipartite_greedy_matching(watchers, similarity_threshold=0.3):
    """
    Greedy bipartite matching: pair watchers with high species overlap.
    Return: (matched_pairs, unmatched_watchers, avg_overlap_in_matches)
    
    Non-obvious angle: when experts pursue orthogonal rarities,
    the matching *fails* (high unmatched count), and the failure
    is diagnostic of expertise-driven fragmentation.
    """
    names = list(watchers.keys())
    matched = set()
    pairs = []
    
    for w1_name in names:
        if w1_name in matched:
            continue
        best_match = None
        best_overlap = -1
        
        for w2_name in names:
            if w2_name <= w1_name or w2_name in matched:  # avoid duplicates
                continue
            overlap = jaccard_overlap(watchers[w1_name], watchers[w2_name])
            if overlap >= similarity_threshold and overlap > best_overlap:
                best_overlap = overlap
                best_match = w2_name
        
        if best_match is not None:
            pairs.append((w1_name, best_match, best_overlap))
            matched.add(w1_name)
            matched.add(best_match)
    
    unmatched = [w for w in names if w not in matched]
    avg_overlap = np.mean([p[2] for p in pairs]) if pairs else 0
    
    return pairs, unmatched, avg_overlap

def run_analysis():
    watchers = generate_watcher_data()
    
    # Segment by inferred expertise (number of species observed)
    expertise_df = pd.DataFrame([
        {"watcher": w, "species_count": len(s), "species_list": s}
        for w, s in watchers.items()
    ]).sort_values("species_count")
    
    # Try matching at different expertise levels
    results = []
    for cutoff in [5, 15, 25]:
        cohort = expertise_df[expertise_df["species_count"] <= cutoff]["watcher"].tolist()
        cohort_dict = {w: watchers[w] for w in cohort}
        
        pairs, unmatched, avg_overlap = bipartite_greedy_matching(
            cohort_dict, similarity_threshold=0.2
        )
        
        results.append({
            "cohort_expertise_level": f"species_count <= {cutoff}",
            "cohort_size": len(cohort),
            "matched_pairs": len(pairs),
            "unmatched_watchers": len(unmatched),
            "unmatchability_ratio": len(unmatched) / len(cohort) if cohort else 0,
            "avg_overlap_in_matches": avg_overlap
        })
    
    results_df = pd.DataFrame(results)
    print("\n=== Bipartite Matching Fragmentation Analysis ===")
    print(results_df.to_string(index=False))
    print("\n=== Key Diagnostic Signal ===")
    print(
        "If unmatchability_ratio increases with expertise (higher species_count cutoff),"
        "\nthe matching algorithm is detecting expertise-driven rarity-pursuit divergence.\n"
    )
    
    # Show example: compare low-expertise vs high-expertise cohort
    low_exp = expertise_df[expertise_df["species_count"] <= 10]
    high_exp = expertise_df[expertise_df["species_count"] >= 25]
    
    if len(low_exp) > 1:
        low_overlaps = [
            jaccard_overlap(low_exp.iloc[i]["species_list"],
                           low_exp.iloc[j]["species_list"])
            for i in range(len(low_exp))
            for j in range(i+1, min(i+3, len(low_exp)))
        ]
        print(f"Low-expertise cohort sample pairwise overlaps: {np.mean(low_overlaps):.3f}")
    
    if len(high_exp) > 1:
        high_overlaps = [
            jaccard_overlap(high_exp.iloc[i]["species_list"],
                           high_exp.iloc[j]["species_list"])
            for i in range(len(high_exp))
            for j in range(i+1, min(i+3, len(high_exp)))
        ]
        print(f"High-expertise cohort sample pairwise overlaps: {np.mean(high_overlaps):.3f}")
    print()

if __name__ == "__main__":
    run_analysis()
