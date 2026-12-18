# Trail Maintenance Crew Inference via Matching Fragmentation

## Question

Can we infer hidden ranger crew assignments and their maintenance schedules by measuring when **bipartite matching on trail condition state-change patterns becomes structurally incoherent**?

## The Non-Obvious Angle

Traditional bipartite matching finds the best pairing between two sets—here, trails across different time windows. We expect trails with *similar condition trajectories* to match well. But **if unobserved crew maintenance schedules cause condition trajectories to diverge unpredictably**, matching should fail in a detectable, patterned way.

Instead of asking "which trails are most similar?" (normal matching), we ask: **"when does matching collapse?"** The collapse pattern reveals crew routing because:

- Trails maintained by the same crew show sudden coordinated condition improvements → they *should* match well
- But trails split across crews show no synchronization → they *won't* match well
- Rolling windows catch the boundary where unobserved crew schedules make condition trajectories structurally incompatible

## Data

**Synthetic.** Generated inline in `main.py`.

- 12 trails, 20 weeks, 3 hidden maintenance crews
- Each crew is assigned a fixed set of 4 trails
- Each crew services their trails on a rotating 3-week schedule (offset by crew ID)
- When serviced, trail condition jumps to ~85; without service, it decays by ~1.5 points/week
- Without knowing crew identity, condition time series appear noisy and unmatchable

## Limitation

This is **proof-of-concept on synthetic data**. Real trail data would need:

1. Actual ranger logs (service timestamps, crew IDs) to validate inferred crew structure
2. High-frequency condition measurements (weekly or better) to detect service-driven jumps
3. Enough trails per crew (ideally 4–8) to make matching feasible
4. Control for external factors (weather, usage, erosion) that also affect condition

The technique doesn't estimate crew IDs directly—it only detects *when* matching breaks down, which suggests unobserved structure. Inferring actual crew assignments requires additional clustering on the detected fragmentation boundaries.

## How to Run

```bash
python main.py
```

Outputs:
- Console table: fragmentation scores by rolling window
- `trail_conditions.csv`: full synthetic dataset with true crew assignments (for validation)
- `fragmentation_analysis.csv`: rolling-window matching coherence scores
- `crews.json`: ground truth crew assignments

## Key Insight

Bipartite matching is **designed for stable, well-structured problems**. By applying it to a domain where unobserved scheduling introduces endogenous state changes, the technique *fails in an informative way*. High fragmentation = high confidence that hidden structure exists. Low fragmentation = condition trajectories are independent (no crew organization detected).

---

*This is an auto-generated data-analyst project seed.*
