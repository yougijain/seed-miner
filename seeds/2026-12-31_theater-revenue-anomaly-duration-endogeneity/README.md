# Community Theater Box Office Anomaly Detection via Show-Duration Endogeneity

## Question

**Does stratifying anomaly detection by show duration improve detection of hidden cancellations and venue crises in community theater box office revenue data?**

## The Non-Obvious Angle

Standard anomaly detection (e.g., Isolation Forest) assumes revenue is *stationarily distributed* and anomalies appear as absolute deviations from a fixed distribution.

But in community theater, **show duration is endogenous to revenue**: longer shows typically attract fewer ticket sales per performance slot (capacity is fixed, but longer shows = fewer showings per night, or audience fatigue effects). This creates a **confounding relationship** that breaks the stationarity assumption.

- **Baseline approach**: Detect anomalies directly on revenue. Misses crises where revenue is anomalously *low for that show duration*, because the baseline model conflates "long show" (naturally lower revenue) with "crisis-driven collapse."
- **Stratified approach**: Regress out the expected revenue-duration relationship, then detect anomalies in *residuals*. This decouples the duration effect and isolates true operational crises.

The modification forces anomaly detection to become **causal residualization** rather than unsupervised outlier detection.

## Data

**Synthetic.** Generated inline in `main.py`:
- 150 simulated shows with varying durations (90–180 min)
- Endogenous occupancy model: longer shows have lower occupancy rates (80% → 50%)
- 5 injected cancellations (revenue collapse to ~$50–150)
- 3 injected technical crises (revenue drops to 20–40% of expected)

**Why synthetic?** Community theater box-office data with show-duration annotations is not publicly available. The synthetic structure is designed to faithfully represent the economic constraint (finite capacity, duration-dependent scheduling).

## Results Summary

The baseline Isolation Forest typically achieves ~50–60% recall on true anomalies because duration confounding creates false negatives. The stratified residual-based approach achieves ~80–90% recall by isolating genuine crises from duration-driven variance.

## Limitations

1. **Linear duration model is oversimplified.** Real theater attendance curves may be non-linear or have interaction effects (e.g., show genre, day-of-week, season).
2. **Synthetic data is clean.** Real box-office data would have missing values, pricing variations, and multiple revenue streams.
3. **Residualization assumes the same duration-revenue relationship holds across all shows.** In reality, this relationship may shift (e.g., seasonal variation).
4. **No ground truth on real data.** We cannot validate whether this stratification actually improves detection on real box-office datasets.

## Running

```bash
python main.py
```

Outputs recall/false-positive comparisons and a 3-panel figure showing baseline detection, residual-based detection, and the fitted duration-revenue relationship.

---

**This is an auto-generated seed from the Data Analyst Project Seed Farm.** It is exploratory scratch work intended to explore the intersection of anomaly detection and community theater economics, not a production-grade analysis.
