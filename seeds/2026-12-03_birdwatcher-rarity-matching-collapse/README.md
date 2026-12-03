# Rarity-Matching Paradox: Bipartite Matching as Skill Detector in Competitive Birdwatching

## Question
**Can bipartite matching on shared species sightings reveal competitive birdwatcher skill stratification by detecting *fragmentation* (matching failure) caused by expert watchers pursuing complementary rare birds?**

## The Non-Obvious Angle

Classic matching recommendation assumes similarity = good outcome. Here, the domain breaks that assumption:
- **Novices** see common birds → high species overlap → easily matched into groups
- **Experts** hunt rare birds to avoid competition → low species overlap → fragmented (unmatched)

When bipartite matching *fails* (produces singleton components), it reveals that experts are strategically diverging. The algorithm inverts from "find similar watchers" to "diagnose skill-driven fragmentation."

Standard matching recommendation wasn't built for domains where expertise creates *anti-similarity*. The modification is forcing the technique to work backward: use mismatch as evidence of structure.

## Data: Real vs Synthetic

**Synthetic.** Generated inline with the following structure:
- 20 competitive birdwatchers with skill levels 0.0–1.0
- 100 bird species (20 common, 80 rare)
- Sighting patterns: novices cluster on common birds; experts pursue non-overlapping rare subsets
- This structure *actually contains* the signal (expertise-driven divergence)

Competitive birdwatching observation data exists (e.g., eBird datasets, Audubon records), but requires API access and would be large-scale; this seed demonstrates the core technique with minimal dependencies.

## Key Limitation

**Scale and confounding.** With only 20 watchers, Pearson correlation is noisy. Real competitive birdwatching would involve 100s–1000s of watchers, geographic confounders (which birds are where), and temporal effects (migration seasons). This seed isolates the core matching-fragmentation signal in controlled conditions.

## What Gets Tested

1. Build bipartite graph: watcher ↔ watcher if they share ≥3 species sightings
2. Find connected components (matching groups)
3. Correlate component size with watcher skill level
4. Hypothesis: negative correlation (experts = singletons) confirms expertise-driven divergence

## Output

Runs standalone. Prints:
- Fragmentation stats (number of components, avg size, singletons)
- Skill ↔ matchability correlation
- Sample watcher profiles
- Interpretation: does the algorithm reveal the domain's anti-similarity structure?

---

*This is an auto-generated data-analyst project seed. It's exploratory scratch work intended to test whether a technique-domain pairing produces genuine insight or just tutorial-grade busywork.*
