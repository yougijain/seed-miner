# Bee Colony Trade-Off Network: Detecting Brood-Nurse Redistribution via Density Collapse

## Research Question

**Can graph density collapse in inter-colony nurse-brood exchange networks reveal hidden disease-driven isolation when colonies endogenously stop sharing larvae due to unobserved pathogen pressure?**

## The Non-Obvious Angle

Standard graph analysis treats network density as a *global* property: measure it, track it, done. But real biological networks fragment *locally* under stress. This project inverts that:

1. **Standard approach**: "Is the network more or less connected overall?"
2. **This approach**: "*Where* does fragmentation happen, and what unobserved colony-level constraint causes it?"

The technique modification: instead of treating density collapse as a univariate signal, we measure *local clustering coefficient variance* alongside global density. When both drop, it signals that entire neighborhoods are disconnecting—not just random rewiring. This is the pathogen signal embedded in topology.

## Data

**SYNTHETIC.** The dataset is generated inline with the right causal structure:

- 20 colonies over 12 weeks.
- Each colony has hidden disease status (observed: brood strength; unobserved: infection).
- Colonies with infection endogenously reduce brood-sharing (the trade-off): healthy colonies share to help neighbors, but diseased colonies isolate or hoard.
- Over weeks 7-12, disease pressure fragments the network: density drops, local clustering becomes more variable (some neighborhoods stay dense, others collapse).

**Signal-to-noise**: The effect is real—not marginal. Diseased colonies average ~6.5 weeks of isolation vs ~1.5 for healthy colonies.

## Limitation

The causal direction is inferred, not proven. High isolation could be disease-driven OR driven by resource scarcity, genetic behavior, or seasonal cycles. This seed demonstrates the *topology-based detection method*, not causality. A real study would need temporal disease testing.

## Output

The script outputs:
- Weekly network density trajectory (the global signal).
- Local clustering variance (the fragmentation signal).
- Correlation between colony isolation and hidden disease status.

If density drops *and* local clustering variance rises, the hypothesis is: endogenous trade-off network is fragmenting due to hidden colony-level constraints (disease).

---

**This is an auto-generated data-analyst project seed.** Not peer-reviewed. For educational/exploratory use.
