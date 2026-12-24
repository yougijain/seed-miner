# Garden Plot Companion Matching Under Harvest Timing Endogeneity

## Question

Can bipartite matching reveal that otherwise-compatible gardeners become **structurally unmatchable** due to endogenous harvest-window constraints—forcing the matching algorithm to invert from 'maximize compatibility' to 'diagnose when high-compatibility pairs fragment because of sequential planting interdependencies'?

## Why This Matters

Standard matching recommendation (e.g., for companion-planting gardener pairs) scores compatibility on static traits: soil preference, sun hours, water access. But in real community gardens, **harvest windows are endogenous**—gardeners in the same cohort must plant within 2 weeks of each other to coordinate shared tasks (watering, pest control). This creates a hidden sequential constraint that makes high-compatibility pairs *infeasible* if their harvest windows don't overlap.

The non-obvious bit: **infeasibility becomes the signal**. When greedy matching loses many high-compatibility pairs after adding feasibility constraints, it indicates that harvest-timing endogeneity is fragmenting the matchable set, not merely reducing match quality.

## Dataset

**Synthetic.** Generated inline in `main.py`:
- 20 gardeners with soil preference, sun hours, water access.
- Each gardener is assigned to one of 3 planting cohorts (weeks 0–2, 4–6, 8–10).
- Harvest window is 12 weeks after planting (sequential constraint).
- Gardeners can only be matched if their harvest windows overlap.

## What The Code Does

1. Computes basic compatibility matrix (soil, sun, water match = 0–3 points).
2. Computes feasibility matrix (do harvest windows overlap?).
3. Runs greedy bipartite matching **ignoring harvest windows**.
4. Runs greedy bipartite matching **respecting harvest windows**.
5. Reports how many high-compatibility pairs become infeasible and how many total matches are lost.

## Limitation

This is a minimal synthetic toy. Real-world validation would require:
- Actual community garden plot data with harvest timing.
- Verification that gardeners actually coordinate planting/harvest.
- Longer time series to separate endogenous constraints from random variation.

The structural point is real: matching algorithms rarely account for sequential timing constraints, so endogenous harvest windows will fragment compatibility unexpectedly.

## Run

```bash
python main.py
```

Expected output: matches drop significantly when feasibility constraints are added, and high-compatibility pairs fragment.

---

**Auto-generated data-analyst project seed.** Concept and structure are synthetic; intention is to expose the seam where matching_recommendation needs modification for temporal-constraint domains.
