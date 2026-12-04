# Little League Schedule Fairness: Detecting Latent Team Clustering via Rest-Day Desynchronization

## Question
Can causal inference, inverted on its head, detect whether a little league scheduling algorithm has inadvertently stratified teams into structurally different groups (easy vs. hard sub-schedules) by analyzing patterns in which teams' rest days are synchronized?

## The Non-Obvious Angle
Standard causal inference asks: "Does treatment X cause outcome Y?" This project reverses it:
- **Observed pattern**: Some pairs of teams share synchronized rest days; others don't.
- **Latent structure** (unobserved): Teams might be clustered into structurally easier vs. harder sub-schedules.
- **Inversion**: Use propensity-score stratification to ask whether **rest-day co-occurrence is evidence of latent unfair clustering**, rather than a causal treatment effect in the traditional sense.

The technique modification is forced: propensity scores normally condition on observed confounders to estimate causal effects. Here we use them to *discover* whether the confounding structure itself (team indices clustering with rest synchronization) reveals a hidden scheduling bias.

## Data
**Synthetic.** 20 teams, 12 weeks. Two latent clusters:
- **Cluster A** (teams 0–9): Share synchronized rests at weeks 3, 6, 9.
- **Cluster B** (teams 10–19): Share synchronized rests at weeks 2, 5, 8, 11.

The true "treatment" (high rest-day overlap) is strongly associated with same-cluster membership, but only *after* stratifying by propensity score. Naive correlation is confounded.

## Limitation
This is a proof-of-concept with synthetic data designed to have the latent structure. In real little league data, true unfair scheduling is rare and would require:
1. Many seasons of real schedules.
2. Validation that detected clusters map to known team tiers (age, skill, district).
3. Domain expertise to rule out innocent explanations (e.g., geographic clusters naturally share weather-driven rest days).

## How to Run
```bash
python main.py
```

Expect output showing:
- Stratified propensity-score analysis within deciles.
- Average Treatment Effect (ATE) showing that high rest-day overlap is associated with same-cluster membership after adjustment.
- Naive vs. adjusted correlation comparison.

## Repo Note
This is an auto-generated seed from a data-analyst project seed farm. Most seeds are exploratory and will be discarded; this one is provided as-is for experimentation.
