# Garden Plot Rotation Feasibility Collapse

## Question
Can a bin-packing scheduler for seasonal garden plot reassignment detect hidden gardener-preference clusters by measuring when rotation feasibility *collapses* under clustering constraints—i.e., when some gardeners form incompatible preference groups that make rotational swaps mathematically infeasible, even though each gardener individually is flexible?

## Non-Obvious Angle
This is **not** a standard crop-rotation or calendar optimization problem. Instead, the optimization algorithm inverts from "find efficient swaps" to "diagnose when preference alignment makes rotation impossible." The technique works backward: when feasible rotations vanish, the structure reveals that gardeners cluster into mutually exclusive preference groups (e.g., 4 want high-sun, 4 want low-sun, but only 4 high-sun plots exist). The optimizer discovers hidden preference clustering *through feasibility collapse*, not through direct clustering.

## Data
**Synthetic**, generated inline. Structure reflects real community garden constraint structure:
- 12 gardeners with preferences over 3 plot features (sun, water, soil)
- 12 plots with varying feature profiles
- 3 preference clusters: sun_lovers (4), shade_seekers (4), flexible (4)
- Incompatible clusters: sun_lovers and shade_seekers have exclusive demands that exceed plot supply

## Limitation
This is a proof-of-concept on small, structured synthetic data. Real gardens have:
- Harder-to-quantify preferences (aesthetics, social proximity, legacy attachments)
- Multi-season memory effects and switching costs
- Seasonal feature drift (shade changes with sun angle)
- Gardener lifecycle (entry/exit, skill changes)

The synthetic data is **designed to have the signal** (preference clustering causing rotation infeasibility), so we can verify the technique works. Real data would require surveys and multi-season tracking.

## What the Code Does
1. Generates 12 gardeners in 3 preference clusters
2. Generates 12 plots with 3 features each
3. Builds an initial greedy assignment
4. Runs 100 random permutation trials to test rotation feasibility under a satisfaction threshold
5. Reports whether rotation is feasible and cluster composition

## Key Insight
When rotation feasibility *collapses* (valid rotations → 0), the optimizer has diagnosed a hidden structural incompatibility—not individual preferences, but *cluster-level preference saturation*. This is the seam where optimization scheduling reveals clustering without calling a clustering algorithm.

---
*This is an auto-generated seed project. It's exploratory scratch work.*
