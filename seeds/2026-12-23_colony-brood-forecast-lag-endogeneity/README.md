# Colony Brood-Cycle Forecasting Under Inspection-Lag Endogeneity

## Question

Can ARIMA forecast colony brood strength when the same colonies that naturally decline also get inspected *less frequently* (because beekeepers avoid stressing weakening colonies), making historical observations endogenously sparse at the moments the signal matters most?

## Why This Matters (The Non-Obvious Angle)

Standard time-series forecasting assumes observations are **Missing Completely At Random (MCAR)** or at least exogenous. But in beekeeping, inspection frequency is endogenous to colony health: beekeepers *unconsciously* inspect struggling colonies less often. This violates ARIMA's core assumption that the sampling process is independent of the signal.

The technique doesn't "break" in an obvious way—ARIMA will fit and produce forecasts. But the **lag structure it learns is biased** toward well-timed inspections (from healthy colonies), and **underrepresents the dynamics of declining colonies** (which are inspected sparsely, usually only after crisis).

## Data: Real or Synthetic?

**Synthetic**, generated to embody the endogeneity structure:
- 10 colonies over 52 weeks.
- 5 colonies have natural slow decline (-0.3 brood strength/week); 5 are stable.
- Inspection frequency is **inversely correlated** with true brood strength (fear-driven avoidance).
- Observed (inspected) data points are sparse and non-random; unobserved weeks are systematically biased toward weak colonies.

The endogeneity is baked into the data-generation process and would be hard to detect from observed data alone.

## Method

1. **Naive ARIMA**: Fit standard ARIMA(1,0,1) on sparse observed brood data. No adjustment for missingness.
2. **Inverse-Probability Weighting (IPW)**: Estimate inspection propensity (% inspected per colony), then reweight ARIMA to upweight observations from low-inspection colonies (which represent crisis states). Downweight frequent observations (from stable colonies).
3. **Holdout Test**: Forecast weeks 40–51 and compare to true brood strength.

## Limitation

This is a simplified proof-of-concept. Real beekeeping data would involve:
- Multiple health metrics (brood, pollen, disease markers), not just brood.
- Seasonal cycles and nectar flow, which the model ignores.
- Inspection protocols that may partially overrule the fear-bias (e.g., scheduled checks).
- Actual data would need to be scraped from beekeeper logs (not public).

The synthetic data is *designed* to have the right structure to make the endogeneity visible and solvable by IPW. A reviewer can check that the bias signal exists in the data before looking at the forecast comparison.

## Insight

The forecasting challenge here isn't about which ARIMA order works best—it's about recognizing that **the sampling process itself encodes domain knowledge** (fear, risk aversion) that standard models ignore. This is a template for any domain where humans selectively observe a signal based on its value.

---

*Auto-generated data-analyst project seed. See `main.py` for full pipeline.*
