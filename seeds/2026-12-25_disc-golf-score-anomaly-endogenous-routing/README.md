# Disc Golf Score Anomaly Detection via Endogenous Routing Choice

## Research Question

Can we detect hidden player injury/fatigue by inverting standard anomaly detection to account for endogenous route choice? That is: **does a player's anomaly signature change *conditionally* based on which course routing they chose, revealing unobserved state (injury, fatigue) that broke stationarity?**

## The Non-Obvious Angle

Standard anomaly detection (e.g., Isolation Forest) assumes the input features are *exogenously* generated. But disc golfers **choose their routing** based on unobserved state:
- Healthy player: plays hard routes ~50% of time
- Injured player: plays easy routes ~70% of time, scores worse even on easy routes

This violates the stationarity assumption. A naive detector that ignores route choice sees mixed signals and poor separation. **The inversion:** stratify anomaly detection by the *endogenously chosen* route, then look for players whose scores are anomalous *within* their preferred route—a signal that unobserved state (injury) changed their behavior.

## Data

**Synthetic.** Generated 15 fictional players, 40 rounds each (~600 total). Key features:
- Base skill: uniform 50–90 strokes per round
- Injury event: some players "injured" at round 20–30 (endogenous route bias + score penalty)
- Route choice: 0 = easy (5-stroke par advantage), 1 = hard (baseline)
- Injury players bias toward easy routes (70%) but still score worse than baseline

**Real data would require:** Recorded disc golf rounds with (1) final score, (2) which course layout/routing played, (3) ideally longitudinal data for same players across seasons. Many clubs don't publish this granularly; would need direct log access.

## Limitation

This is a **proof-of-concept inversion**, not a deployed system. Real injury detection would need:
- Longitudinal validation (does flagged player report injury later?)
- Confounds: weather, equipment, opponent skill, travel distance
- Larger sample per player (40 rounds is small)
- Known injury ground truth (not available in public data)

The technique **does** show: stratified anomaly detection can outperform naive detection when endogenous choice confounds the signal. Whether it *actually works* on real disc golf data remains empirical.

## Running

```bash
python main.py
```

Outputs:
- Naive detector accuracy by injury state
- Inverted detector accuracy by injury state
- Sample of flagged anomalies
- Route-choice bias for injured vs healthy players

---

*This is an auto-generated seed from a data-analyst project farm. Concept and structure only; not production code.*
