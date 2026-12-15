# Rarity-Matching Fragmentation: Detecting Expertise-Driven Divergence in Competitive Birdwatching

## Question
Can bipartite matching reveal that experienced competitive birdwatchers become *unmatchable* by species overlap because they pursue orthogonal rare-bird ecological niches, forcing the matching algorithm to invert from 'find similar watchers' to 'diagnose fragmentation caused by expertise-driven divergence'?

## The Non-Obvious Angle
Traditional matching recommendation assumes similarity is good and uniformly distributed. Here, **matching failure itself is the diagnostic signal**: experienced birdwatchers pursuing different rare-bird niches will have low overlap with each other (orthogonal strategies), making them unmatchable by species. The algorithm reveals expertise-driven fragmentation by measuring *increased unmatchability* as a function of observed expertise.

## Data
**Synthetic.** Generates two cohorts:
- **Novice watchers** (species_count ≤ 10): all pursue the same ~20 "famous" rare species → high mutual overlap → easily matched.
- **Expert watchers** (species_count ≥ 25): each pursues a disjoint rare-bird niche → low mutual overlap → unmatchable.

This structure directly embodies the hypothesis: expertise correlates with rarity-pursuit divergence, which breaks matchability.

## What It Does
1. Generates synthetic birdwatcher species lists stratified by expertise level.
2. Runs greedy bipartite matching within expertise cohorts at different thresholds.
3. Measures unmatchability ratio (% of watchers with no high-overlap partner).
4. Plots overlap distributions to show fragmentation.

## Expected Result
Unmatchability ratio should *increase* as we move from low-expertise to high-expertise cohorts, because matching requires species overlap and experts avoid it by design.

## Limitations
- **Synthetic data**: real competitive birdwatching data would require eBird/occurrence records linked to individual watchers (not publicly available in matched form).
- **Greedy matching**: actual recommendation would use max-weight bipartite matching (Hungarian algorithm), which wouldn't change the core insight but would be more principled.
- **Single feature**: only uses species overlap; real recommendations would layer in location, season, trip availability, etc.

## Why This Matters
This reverses the usual matching goal: instead of "help similar people find each other," it asks "what does matching *failure* tell us about hidden expert structure?" The seam is that matching recommendation assumes experts should be matchable—but in competitive birdwatching, expertise *enables* divergence, making the algorithm's output (high unmatchability) diagnostic of success, not failure.

---
*Auto-generated seed from data-analyst project seed farm. For exploration only.*
