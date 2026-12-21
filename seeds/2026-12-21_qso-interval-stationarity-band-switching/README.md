# QSO Interval Stationarity Collapse Under Band-Switching

## Question

Can bin-packing schedule optimization detect when amateur radio operators switch hidden operational modes (contest-sprint vs. ragchew) by measuring when the feasibility of packing QSO inter-arrival intervals into contiguous "activity blocks" structurally collapses under band-switching constraints?

## Angle: Optimization as Diagnosis

Traditional optimization_scheduling optimizes *resource allocation*. Here it's inverted: we use **packing infeasibility as a signal** of unobserved operator state.

- **Ragchew mode**: long inter-QSO intervals (~40s mean), same band (low fragmentation) → packs efficiently
- **Contest mode**: short intervals (~8s mean), frequent band switches → packing becomes infeasible because band-switching constraints force fragmentation
- **The seam**: Band-switching endogenously breaks the stationarity assumption that makes bin-packing tractable. Detecting the packing collapse reveals the mode switch.

## Data

**Synthetic.** Generated inline with realistic structure:
- 400 QSOs across 4 mode segments (ragchew → contest → ragchew → contest)
- Mode switches at time indices 300, 700, 1200
- Ragchew: exponential intervals (mean 40s), 80% same band
- Contest: exponential intervals (mean 8s), uniform across 3 bands (40% each for 20m/40m, 20% for 80m)

**Why synthetic**: Public QSO logs (e.g., CQ WW archives) exist but require parsing; synthetic data captures the structural signature: mode-driven interval distribution + band-switching correlation.

## Limitation

This is a **proof-of-concept** on synthetic data. In real logs:
- Propagation, QRM, and CQ density confound interval length
- Operator fatigue, skill, and equipment interact with mode choice
- Multi-operator stations and rover activity complicate band-switching interpretation
- Validation requires ground truth (operator self-report or contest rules)

## Method

1. Split QSO log into rolling windows (50 QSOs, 50% overlap)
2. Within each window:
   - Attempt first-fit bin packing of intervals (max bin time 120s)
   - Respect band-switching constraint: can't cross band boundaries
   - Measure feasibility (fraction of intervals packed) and fragmentation (single-interval bins)
   - Run KS stationarity test on intervals vs. exponential fit
3. Identify collapse points: feasibility < 0.65 AND stationarity p < 0.01
4. Compare detected collapses to true mode labels

## Run

```bash
python main.py
```

Outputs detection results and prints interpretation.

---

*This is an auto-generated seed from a data-analyst project farm. The limitation above is intentional.*
