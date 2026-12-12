# Garden Plot Yield Timing Clustering Under Harvest-Window Endogeneity

## Question

Can K-means clustering segment community garden plots into true agronomic groups (by soil nitrogen, sun exposure, water access) when gardeners' behavior—specifically their coordinated planting within harvest-time windows—endogenously distorts feature correlations and obscures natural soil-based clusters?

## The Non-Obvious Angle

Standard clustering assumes features are *static*. But in community gardens, gardener behavior creates endogeneity:

- **True structure**: Plots naturally cluster by soil quality, sun exposure, water access.
- **Endogenous distortion**: Gardeners plant when their neighbors plant (social coordination, shared harvest timing), not when soil chemistry suggests optimal timing.
- **Result**: The same plot's "effective" soil features become correlated with harvest-window timing, fragmenting what should be soil-stable clusters.

**The clustering modification**: Instead of clustering raw features, we residualize features by the harvest-window timing variable first, removing the endogenous confound. Only then do we cluster.

## Data

**Synthetic.** 

60 garden plots with:
- Soil nitrogen (true clusters: high/medium/low)
- Sun hours (true clusters: full/partial/shade)
- Water access (true clusters: easy/medium/hard)
- Harvest-window assignment (0–3, shared by gardeners with similar social/temporal constraints)
- Planting date (driven by harvest window, not soil)

The true 3-cluster structure is obscured by endogenous harvest-window correlations.

## Results

- **Naive K-means** (raw features): Low ARI, high misclassification (clusters scatter across true groups)
- **Corrected K-means** (residualized features): High ARI, recovers true structure by removing timing endogeneity

## Limitations

1. **Synthetic structure**: Real garden data would require plot-level soil testing and harvest-timing surveys.
2. **Single confound**: Model assumes harvest-window is the only endogenous variable; real data might have multiple hidden timing pressures.
3. **Linear residualization**: Assumes linear relationship between harvest-window and features; nonlinear relationships might require more complex deconfounding.
4. **No validation on new plots**: Cannot test whether corrected clusters predict yield or disease on held-out plots.

## How to Run

```bash
python main.py
```

Outputs:
- ARI scores for naive vs. corrected clustering
- Misclassification counts
- `garden_clustering.png`: 3-panel comparison (true clusters, naive, corrected)

---

*Auto-generated seed from community_garden_plots + clustering_segmentation.*
