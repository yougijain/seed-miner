# QSO Partner Matching Stability Under Band-Switching: Detecting Hidden Operator Mode Transitions

## Question

Can bipartite matching on rolling windows of QSO (radio contact) partner pairs detect when amateur radio operators switch hidden operational modes (ragchew/long-form vs. contest-sprint/short-burst) by measuring when their matchable partner sets become **structurally incompatible** across consecutive time windows?

## Why This Matters (The Seam)

Standard bipartite matching assumes relationships are stable. But amateur radio logs have an invisible confounder: **operator intent**. When an operator shifts from ragchew (long QSOs with a stable cohort of friends) to sprint mode (rapid-fire short contacts with many people), their partner graph *endogenously reshapes*. The matching algorithm didn't break—the operator did.

This forces matching to work **backward**:
- Not: "find me operators with similar partner sets"
- But: "why did this operator's partner set suddenly become unmatchable to their own prior windows? They probably switched modes."

## Data

**Synthetic**, generated inline. Structure:
- 6 operators, 60 days of simulated QSO logs
- 4 operators have hidden mode switches (days 15–40)
- 2 operators stay in ragchew mode throughout
- Ragchew partners: 2–3 stable partners per operator, long duration (~10–25 min)
- Sprint partners: 4+ diverse partners, short duration (~1–5 min)

## Limitation

This is a **proof-of-concept on synthetic data**. Real amateur radio contest logs (from [CQ WW](http://www.cqww.com/) or [ARRL](http://www.arrl.org/)) would validate whether the partner-set fragmentation signal is real and distinguishable from operator fatigue, equipment failure, or propagation changes. The seam is real; the data is not.

## Run

```bash
python main.py
```

## Output

For each operator:
- Actual mode-switch day (ground truth)
- Detected inflection day (when partner_set_size jumped sharply)
- Partner set sizes across rolling windows
- Max increase between consecutive windows

Operators with actual mode switches show inflections; those without show stable small sets.

---

*Auto-generated data-analyst project seed. See top-level repo docs for context.*
