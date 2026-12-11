# Disc Golf Score Stratification via Hole-Sequence Routing Endogeneity

## Question
Can causal inference on score variance across repeated course layouts detect whether disc golfers cluster into true skill tiers, by identifying when endogenous routing choice (which hole sequences to play) breaks linear regression assumptions and requires backdoor adjustment?

## Why This Matters
Disc golf courses often allow multiple playing orders (groups choose which holes to tackle when). Better players tend to choose harder routes; worse players choose easier ones. This makes "route choice" a **confounder** in any analysis of score~skill: the same player's score signature changes based on the route they endogenously selected, not just their true skill.

Standard causal inference (OLS, correlation) fails here because:
- Naive correlation between skill and routing choice is spurious.
- The same player's score variance looks different under different route difficulties.
- True skill clustering is *masked* by confounding.

This seed forces the analyst to:
1. Recognize that route choice is **endogenous** (a downstream consequence of unobserved skill).
2. Apply **backdoor adjustment** (stratification by hole difficulty) to isolate the causal signal.
3. Use residual variance collapse across strata to infer latent skill tiers.

## Data
**Synthetic.** 30 players across 3 true skill tiers, 8 tournaments, 5 layouts per tournament. Each layout has random hole-difficulty sequence. Players endogenously choose harder routes based on skill (confounder). Scores are causal functions of:
- Base skill (direct effect on score).
- Hole difficulty (difficulty effect).
- Endogenous route choice (player decision based on fatigue/skill).

The data structure is designed so that **confounding is real and breaks standard OLS**, requiring stratification to recover the causal structure.

## Limitation
This is a proof-of-concept. Real disc golf data would require:
- Actual tournament records with per-round routing metadata (rarely logged).
- Explicit hole-difficulty ratings (not always standardized).
- Clear identification of which player chose which route (often implicit).

The seed assumes routing choice is *observable*, which is often not true in real datasets.

## Technique
**Causal Inference via Backdoor Adjustment.** The technique is modified for disc golf because:
- Standard causal inference assumes treatment is *binary* or *continuous* but *exogenous*.
- Here, the "confounder" (route choice) is *endogenous* to latent skill, not random.
- Stratification (conditioning on hole difficulty) is used to block the backdoor path: skill → route choice → score.
- The *signal* of true skill clustering is detected via variance collapse in residuals, not direct coefficient estimation.

This inverts the normal causal inference question from "estimate the ATE" to "detect when confounding breaks the linear model, then use that breakage to infer latent clusters."

---

*Auto-generated seed. For exploratory purposes.*
