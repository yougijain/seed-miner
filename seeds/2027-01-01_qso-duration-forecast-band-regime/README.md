# QSO Duration Volatility Forecasting Under Band-Switching Regime Shifts

## Question

Can time-series forecasting (ARIMA, ETS) reliably predict amateur radio QSO duration when operators endogenously switch bands and operating modes—causing unobserved regime shifts that violate the stationarity assumption that standard forecasting requires?

## Non-Obvious Angle

This is **not** "apply ARIMA to QSO durations." The interesting tension is:

- Forecasting requires stationarity (constant mean, variance, autocorrelation).
- Amateur radio operators switch between modes (ragchew ~15 min vs. contest sprint ~4 min vs. DX hunt ~8 min) based on propagation and personal preference—**unobservable from duration logs alone**.
- When operators switch modes (regime shifts), the duration sequence *fractures* into separate stationary sub-processes.
- **Standard forecasting can't detect these regime boundaries** and instead inflates forecast intervals to account for "noise" that is actually structural mode switching.

The project asks: **Can we detect unobserved band/mode regime shifts by measuring *where and how* ARIMA's stationarity assumptions break?**

## Data

**Synthetic.** Generated inline in `main.py`.

Why synthetic?
- Real amateur radio contest logs (e.g., ARRL, CQ WW) are sparse in timing detail within contests (they log QSO start/end, not duration variability).
- Synthetic data lets us embed the true regime structure so we can measure forecasting diagnostics against ground truth.

Structure:
- 300 QSOs across 3 unobserved regimes (A, B, C).
- Regime A: ragchew (mean ~15 min, low variance).
- Regime B: contest sprint (mean ~4 min, medium variance).
- Regime C: DX hunt (mean ~8 min, high variance).

## Methodology

1. **Pooled ADF test**: Run Augmented Dickey-Fuller on full duration sequence. Expect non-stationary p-value due to regime mixing.
2. **Within-regime ADF test**: Run ADF on duration subsequences within single regime. Expect stationary p-value within homogeneous regime.
3. **Rolling window stationarity**: Compute ADF p-value on sliding windows. Expect correlation between window regime entropy and ADF p-value—high entropy (mixed regimes) → non-stationary.
4. **Residual heteroscedasticity**: Fit linear trend, check if residual variance changes across time halves (sign of regime shifts).
5. **Anomaly concentration**: Count duration outliers (>2σ from rolling mean). Expect high anomaly concentration in high-variance regimes, suggesting forecasting will struggle.

## Key Findings

- Full sequence: **non-stationary** (p-value >> 0.05) because regimes mixed.
- Within-regime: **stationary** (p-value << 0.05) because homogeneous.
- Rolling window p-value **correlates with regime entropy**: mixed regimes fail stationarity tests.
- **Residual heteroscedasticity** indicates forecasting model underspecifies regime structure.

## Limitation

This is a **diagnostic proof-of-concept**, not a forecasting improvement. The project shows *where* forecasting breaks under regime shifts, but does not build a regime-aware forecaster (e.g., Hidden Markov Model, change-point detection + conditional ARIMA). That would be the next step.

## How to Run

```bash
python main.py
```

No dependencies beyond numpy, pandas, scikit-learn, statsmodels (standard data-science stack).

---

*Auto-generated seed. Real-world application would require actual contest logs with timing detail and external propagation/mode labels.*
