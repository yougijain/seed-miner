# Disc Golf Score Anomaly Detection via Routing Endogeneity

## Question
**Can causal inference detect hidden player fatigue/injury by accounting for endogenous course routing choices that are themselves driven by the unobserved fatigue state?**

## The Non-Obvious Angle

Standard anomaly detection (isolation forest, IQR) assumes that anomalies are independent of observed covariates. In disc golf, this breaks when:

1. Players have an unobserved latent state (fatigue, minor injury, low confidence).
2. This latent state *causes* them to choose easier course layouts.
3. The same latent state also causes worse scores.
4. Naive anomaly detection conflates "weird score" with "weird choice of easy layout," missing the causal story: **latent fatigue → route selection AND score outcome**.

This is a **selection bias** problem: the set of scores you observe on each layout type is itself contaminated by the unobserved confounder (fatigue) that drove the routing choice.

## The Fix: Causal Backdoor Adjustment

Instead of detecting anomalies in raw scores, we:
1. Fit `score ~ layout` to remove the layout effect.
2. Apply anomaly detection to the **residuals**.
3. Anomalies in residuals are scores that are bad *given the layout the player chose*—a signal of hidden player state changes.

## Data

**Synthetic.** Generated with:
- 20 players, 150 rounds.
- Unobserved player fatigue (beta-distributed), affects both:
  - Course layout choice (fatigue → prefer easy layouts).
  - Score (fatigue → worse performance).
- Two layouts: easy (base 50), hard (base 55).
- Known ground truth: latent fatigue state.

## Limitation

This proof-of-concept assumes:
- Only one unobserved confounder (fatigue).
- Layout is the only observed covariate affecting score.
- No unmeasured confounders of the layout–score relationship beyond fatigue.

In real disc golf data, you'd need:
- Many more observed covariates (weather, time of day, opponent caliber).
- Sensitivity analysis for unobserved confounders.
- Instrumental variables or time-series breaks if backdoor adjustment isn't sufficient.

## Run
```bash
python main.py
```

Compares naive anomaly detection (which flags selection-bias artifacts) vs. causal-adjusted detection (which isolates true player state changes).

---

*Auto-generated seed. This is exploratory work.*
