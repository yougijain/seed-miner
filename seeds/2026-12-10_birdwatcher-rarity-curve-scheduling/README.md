# Birdwatcher Skill Inference from Rarity-Discovery Curve Shape Under Scheduling Constraints

## Question

Can bin-packing schedule optimization detect hidden birdwatcher skill tiers by measuring when trip-slot time constraints force experienced watchers' power-law discovery curves into infeasible assignments, inverting the direction of the technique from "pack trips efficiently" to "diagnose when cumulative learning curves become incompatible with available scheduling slots"?

## Core Insight

Competitive birdwatchers follow predictable discovery patterns:
- **Novices**: linear discovery (uniform species gain per trip)
- **Experts**: power-law discovery (high early-trip yield, then steep diminishing returns)

Scheduling trips into fixed time-windows creates a hidden constraint: **expert discovery curves require specific temporal slot shapes** (heavy frontloading), while novice curves are uniform-compatible.

This project reverses bin-packing's usual direction: instead of asking "can we pack X items into slots?", we ask "*does* packing create excessive cost/conflict?" If yes, the watchers' curves are mismatched to available slots—a signal that the group contains highly-skilled power-law learners whose rarity pursuits don't align with uniform scheduling.

## Data & Method

**Synthetic dataset** (generated inline in `main.py`):
- 20 watchers (7 novice, 7 intermediate, 6 expert)
- Each watcher: 12 simulated trips with cumulative species discovery
- Novices: linear; experts: power-law decay (α=0.40)

**Technique**:
1. Extract curve-shape features: early-game rate, late-game rate, concavity (negative = power-law)
2. Cluster watchers by curve shape (K-means, k=3)
3. Run linear-programming bin-packing to assign watchers to 3 trip-slot types (early/mid/late season)
4. Measure infeasibility: total assignment cost above baseline indicates curve-slot mismatch
5. Compare inferred skill (from cluster + feasibility) to ground truth

## Limitations

- **Synthetic data**: real birdwatcher trip data with labeled expertise is not publicly available; this simulation has the right statistical structure (power-law decay) but not real confounders
- **Simplified scheduling**: real trip constraints involve location, species mix, group size, and weather—only temporal slot types are modeled
- **Small scale**: 20 watchers, 3 slot types; scaling to real birdwatching clubs (50+ watchers, 20+ trips) would require more sophisticated constraint handling
- **Assumed ground truth**: the "true" skill tiers are baked into the data-generation process; real validation would require expert annotation

## What's Real vs. What's Synthetic

- **Real**: The core observation that expert learners follow power-law discovery curves (Zipfian rarity distribution in species records is well-documented in ecology)
- **Synthetic**: The trip data, slot assignments, and scheduling constraints are generated
- **Real tension**: The insight that scheduling *feasibility* can be repurposed as a skill diagnostic is novel but untested on real competitive birdwatching data

## Running It

```bash
python main.py
```

Expects: `numpy`, `pandas`, `scipy.optimize`, `scikit-learn`

---

*This is an auto-generated exploratory seed from a data-analyst project farm. Most seeds are discarded.*
