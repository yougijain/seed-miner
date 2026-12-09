# Theater Audience Clustering Under Seat-Occupancy Endogeneity

## Question
Can graph community detection on seat-occupancy networks reveal hidden show failures by detecting when audience self-organization into spatial clusters violates the random-seating null model?

## Angle: The Non-Obvious Part

Graph community detection (modularity, clustering coefficient) is designed to find *stable structural patterns*. In theater seating, we reverse the inference:

- **Normal shows**: audience occupancy is random → low clustering in the occupancy graph
- **Failed shows** (cast illness, tech collapse, word-of-mouth damage): audiences cluster in compact regions (front rows, center section, away from bad sightlines) → high clustering in the occupancy graph

The **endogeneity** is hidden show quality driving observed seating patterns. The technique must invert: instead of "clusters reveal community structure", it becomes "clusters reveal exogenous show failure."

## Data

**Synthetic.** Generates 20 simulated performances with 180 seats (12 rows × 15 seats). Two performances (show_ids 5, 12) have "failures" where audiences cluster in a compact spatial region. All other shows have random occupancy.

Structure is real: occupancy graph, adjacency edges, greedy modularity community detection—this would work on real ticket data if you had (show_id, seat_row, seat_col) records.

## Limitation

Synthetic data makes the signal obvious. Real application requires:
1. Actual seat-level occupancy data (row, col per ticket sold)
2. Control for shows that *should* have non-random occupancy (highly discouted seats, restricted view, etc.)
3. Temporal signal: does clustering persist across the run, or is it a one-off?

The technique doesn't tell you *why* clustering happened—only that it did. You'd still need qualitative data (reviews, social media, cast call-outs) to validate the failure hypothesis.

---

*This is an auto-generated seed from a data-analyst project farm.*
