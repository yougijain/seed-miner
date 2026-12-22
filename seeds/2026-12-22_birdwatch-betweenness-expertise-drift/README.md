# Rarity-Obsession Degree Drift: Expertise Segregation via Betweenness Collapse

## Question

Can **graph betweenness centrality** detect hidden expertise-driven segregation in competitive birdwatching by measuring when "bridge watchers" (those who spot common species and connect disparate rarity clusters) become topologically invisible as experienced watchers cluster obsessively around rare-bird networks?

## Non-Obvious Angle

Standard graph analysis asks: *"Who are the connectors?"* (high betweenness = hub nodes).

This project **inverts** that question: *"When do connector hubs vanish?"* The signal is not the presence of connectors but the **collapse of betweenness** among intermediate-skill watchers, which reveals that the network has fractured into rare-bird clusters *because experts no longer need to route through common-species networks*.

## Data

**Synthetic.** Generated inline in `main.py`.

- 30 watchers with assigned skill tiers (10 novice, 10 intermediate, 10 expert).
- Novice/intermediate watchers see common species (high overlap, well-connected).
- Expert watchers see rare species (sparse overlap, isolated clusters).
- Co-sighting network: edge between two watchers if they share ≥2 species.

**Why synthetic?** Public competitive birdwatching datasets (eBird, Avibase) don't expose individual skill tier labels or obsessive rarity-hunting behavior as structured metadata. Synthetic data ensures the signal (expertise-driven segregation) is present and measurable.

## Limitation

Betweenness collapse is a symptom, not diagnosis. High fragmentation could also result from:
- Geographic separation of watchers (not skill).
- Genuinely disjoint habitat preferences (not expertise tier).
- Seasonal or temporal segregation (not obsession).

This seed assumes the domain expert will validate that the network fragmentation correlates with known skill tiers before interpreting it as expertise-driven behavior.

## How to Run

```bash
python main.py
```

Expected output: mean betweenness by skill tier, showing novice/intermediate >> expert, plus network statistics.

---

*Auto-generated data-analyst project seed. This is exploratory scratch work; most seeds are discarded.*
