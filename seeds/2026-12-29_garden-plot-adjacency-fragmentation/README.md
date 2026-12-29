# Garden Plot Adjacency Fragmentation under Temporal Scheduling

## Question

**When spatially adjacent garden plots can no longer be used for companion planting because their growing seasons don't overlap, can graph-network analysis detect this fragmentation?**

Specifically: standard graph connectivity assumes *permanent* adjacency. But in community gardens, adjacency only matters if plots are *active at the same time*. We build a time-windowed adjacency graph and measure structural collapse—the same spatial neighborhood becomes disconnected once you condition on temporal overlap.

## Why This Matters

Graph network analysis (connected components, clustering, centrality) was built for static graphs. Here, we force it to handle *temporal conditioning*: edges that exist spatially may vanish temporally. The technique must adapt—you can't just analyze the static neighbor list; you must track which edges become infeasible under scheduling constraints.

## Data

**Synthetic.** Generated inline (`main.py`) with 25 plots in a 5×5 grid. Each plot has:
- Spatial location (row, col)
- Crop type (tomato, lettuce, squash, carrot)
- Planting week (1–9) and harvest week (plant_week + 8–20 weeks)

Structure is realistic: staggered planting windows are common in real gardens (spring vs. summer crops, succession planting, etc.).

## Limitation

This is **exploratory**. We show fragmentation exists; a full analysis would need:
- Real gardener planting data (survey-based or garden-management app)
- Validation that temporal incompatibility actually prevents companion planting success
- Comparison to gardeners' actual pairing choices

## Angle (Why Non-Obvious)

Standard graph analysis on gardens asks: "Who gardens next to whom?"

This inversion asks: "Who *can* garden next to whom *at the same time*?"

The technique breaks in a productive way: you can't answer this with a static adjacency matrix. You must build a temporal-windowed connectivity model and watch components fragment. This forces network analysis to become time-aware.

---

*Auto-generated data-analyst project seed. Synthetic data with realistic structure.*
