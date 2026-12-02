# QSO Interval Clustering Stationarity Collapse Under Band-Switching Endogeneity

## Question

Can we detect hidden operator behavior mode-switches (contest-sprint vs. ragchew) in amateur radio contest logs by clustering inter-QSO intervals, and what happens to that clustering when band-switching endogenously breaks stationarity assumptions?

## The Non-Obvious Angle

Standard clustering (K-means, hierarchical) on inter-QSO intervals assumes that interval distributions within a cluster are stationary (i.e., drawn from the same underlying distribution). But amateur radio operators endogenously switch bands in response to propagation conditions, and **different bands have different propagation variability**. This means:

1. **The clustering algorithm assumes stationarity that doesn't exist.** A "ragchew" cluster should have consistently long intervals, but band-switching inflates variance mid-segment.
2. **The technique fractures at the seam.** Clustering breaks down not because operator mode truly changes, but because the stationarity assumption is violated by band-induced variance collapse.
3. **We must infer hidden operator state from non-stationary distributions.** To use clustering correctly, we'd need to either (a) condition on band, or (b) detect stationarity collapse first to identify band-switch boundaries.

## Data Structure

**Synthetic QSO log** (auto-generated, realistic structure):
- 300+ radio contacts with inter-contact intervals (seconds)
- Mode ground truth: operator alternates between "ragchew" (long intervals ~65s) and "sprint" (short intervals ~10s)
- Endogenous confound: operator switches bands (20m, 40m, 80m) mid-segment; each band has different propagation variance
- Result: interval distributions become non-stationary within mode-consistent segments

## Real vs. Synthetic

- **Synthetic data:** Yes, but the structure is faithful to actual amateur radio propagation behavior and operator tactics
- **Why synthetic:** Public contest logs typically don't publish inter-QSO intervals or band switches in machine-readable form; propagation variance is real physics
- **Limitation:** Cannot validate against real contest logs; this is a proof-of-concept that stationarity collapse is a real confound in this domain

## What It Finds

The script:
1. Generates a synthetic contest log with mode-switches and band-switching endogeneity
2. Clusters sliding windows of intervals using K-means on mean and std
3. Tests stationarity within each window (KS-test against normal)
4. **Reports:** Where clustering fractures vs. where stationarity collapses

**Expected result:** Windows with low stationarity p-values (collapsed distributions) will appear in multiple clusters, showing that the clustering algorithm is confused by band-switching variance, not true mode differences.

## Repo Note

This is an auto-generated seed from a data-analyst project farm. It's exploratory scratch work, designed to surface the non-obvious angle where a standard technique (clustering) doesn't fit the domain (amateur radio contest logs with endogenous band-switching) without modification.
