# Youth Chess Pairing Feasibility Collapse: Causal Inference Under Rating-Volatility Endogeneity

## Question

Can causal inference on **pairing optimization infeasibility** detect hidden rating volatility in youth chess tournaments—by inverting the normal causal direction to treat round-by-round feasibility collapse as evidence of unobserved confounding?

## Why This Matters (Non-Obvious Angle)

Standard causal inference measures *treatment effects*: does the pairing algorithm affect player ratings? But in chess tournaments, **rating volatility is endogenous**—the same hidden shocks (sudden skill drops, psychological collapse, gaming errors) that cause rating swings also make fair pairing *infeasible*.

The seam: when unobserved volatility is high, the greedy fairness-pairing algorithm cannot find balanced pairings in later rounds (players are too spread out, tier-wise). Instead of measuring effect sizes, we **invert the question**: does **infeasibility itself** signal unobserved confounding?

## Data

**Synthetic**, generated in `main.py`. Mimics:
- 20 youth players across 3 skill tiers (ratings 1200–1800 ELO)
- 4 tournament rounds
- Greedy pairing algorithm: match closest-rated available opponents each round
- **Control**: stable tournament (no hidden shocks)
- **Treatment**: hidden rating shock in round 2 (50% of players get ±150 rating jitter)

## Limitation

Synthetic data with known structure. Real tournaments have many confounders (withdrawals, time-pressure, board assignments) not captured here. The core insight—that optimization *infeasibility* is a causal signal—holds, but detection requires careful instrumentation of what "feasibility" means in a real tournament context (e.g., how many rounds fail fairness thresholds?).

## Results

The script computes:
1. Feasibility slope (change in successful pairing rate vs. rating volatility) for stable vs. volatile tournaments
2. R² of the feasibility–volatility relationship
3. Detection power: absolute difference in slopes

Expected: volatile tournament shows steeper *negative* feasibility slope, signaling that hidden rating swings broke the fairness pairing model.

## How Causal Inference Is Inverted

- **Normal CI**: "Did tournament pairings cause rating changes?" → measure Δ rating ~ treatment assignment
- **This project**: "Did rating changes make pairing *impossible*?" → measure pairing feasibility as a noisy signal of unobserved confounding
- Technique: linear regression on feasibility trend, treating slope collapse as evidence of endogeneity

## Seed Status

Auto-generated seed. See `seed_farm` repository.
