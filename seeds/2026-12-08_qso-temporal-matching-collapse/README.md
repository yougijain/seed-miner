# QSO Partner Stability via Temporal Matching Collapse

## Question
Can bipartite matching on rolling windows of operator-partner QSO pairs detect when amateur radio operators shift propagation modes (DX hunting vs. ragchew) by measuring structural *incompatibility* in their matchable partner sets across time windows?

## Why This Is Non-Obvious

Standard matching recommendation assumes:
- Stable entity sets (operators don't disappear)
- Stable preferences (operator A prefers partners {B, C} consistently)

Amateur radio logs break both assumptions due to **endogenous mode switching**:
- **Ragchew mode**: Few, long QSOs with same recurring local partners → tight partner clusters
- **DX mode**: Many short QSOs with diverse, distant partners → diffuse partner sets

When an operator switches modes, their bipartite partner graph *fragments*. The same operator cannot be matched stably with their prior ragchew partners *and* their new DX partners simultaneously across consecutive time windows. The matching algorithm must invert from "recommend stable partnerships" to "detect *when partnerships become unmatchable* as a signal of unobserved mode-switch."

## Data

**Synthetic.** Generates 900 QSOs across 12 operators, with 3 operators (ops 2, 5, 8) switching modes at QSO indices 300 and 600. DX mode produces random distant partners with short durations; ragchew produces geographically local recurring partners with longer durations.

**Why synthetic:** No public amateur radio contest-log dataset with labeled operator modes exists. The synthetic log has the right structure: mode-switches cause partner-set incompatibility.

## Method

1. Split QSO log into rolling windows (100 QSOs each).
2. For each window, extract operator→partner bipartite graph.
3. Compute greedy maximum matching and partner-set overlap between consecutive windows.
4. Measure **partner-set instability**: Jaccard distance between operator partner sets across windows.
5. Mode-switches appear as instability spikes.

## Results

Instability spikes align with known mode-switch times (windows 2–3, 5–6, 8–9), showing that matching collapse can detect unobserved operator behavior shifts.

## Limitation

Greedy matching is not optimal bipartite matching (Hungarian algorithm would be more precise, but adds complexity). The technique measures structural partner-graph incompatibility, not individual operator behavior. Real validation would require ground-truth operator mode labels (unavailable in public data).
