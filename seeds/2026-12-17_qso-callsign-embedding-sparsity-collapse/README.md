# QSO Call-Sign Linguistic Clustering: When Word Embedding NLP Breaks on Radio Call Tokens

## Question

Can word-embedding NLP detect operator personality archetypes from QSO callsign-mention patterns when traditional embedding models fail on domain-specific ultra-sparse tokens, forcing the technique to invert from "semantic similarity" to "co-mention graph topology"?

## The Non-Obvious Angle

Word-embedding NLP (word2vec, GloVe) assumes:
- Large corpora with dense, repeated tokens
- Semantic relationships between words
- 5–10+ occurrences per token for stable embeddings

Amateur radio contest logs violate all three:
- **Sparse tokens**: Each callsign (W5XYZ, K0ABC, etc.) is a unique operator identifier, appearing ~5–7 times in a typical 800-QSO contest log.
- **No semantics**: Callsigns have no linguistic meaning; they are IDs.
- **Domain structure**: Operators cluster socially (rag-chew buddies, club members, regional networks) *only through co-mention patterns in QSO chains*, not word similarity.

**The seam**: Standard NLP embedding breaks catastrophically on this data. The fix is to **invert the technique**: instead of embedding callsigns into semantic space, cluster operators using **graph co-mention topology** (which callsigns appear together in contacts).

## Data

**Synthetic dataset** (ARRL contest-log structure):
- 800 QSOs
- 120 amateur radio callsigns (US format: W/K/N + letter + suffix)
- Power-law operator activity distribution (realistic: a few very active contesters, many casual ones)
- Each QSO links 1–3 contacted callsigns in a session

**Why synthetic?**: Realistic ARRL public logs exist but require manual scraping + deidentification. Synthetic structure preserves the actual problem: extreme sparsity and unique-identifier tokens.

## Limitation

This proof-of-concept uses **greedy modularity clustering** on a simple adjacency matrix. A production system would need:
- Louvain or Leiden community detection (networkx)
- Temporal edge weighting (recent contacts weighted more)
- Multi-layer graphs (separate frequency bands, time windows)
- Validation against known club memberships or geographic regions

The synthetic data intentionally does *not* embed ground-truth clusters, so detected clusters are plausible but unvalidated.

## Running

```bash
python main.py
```

Outputs:
- Total QSOs and unique callsigns
- Top co-mention pairs (which operators contact each other most)
- Detected operator social clusters (based on co-mention topology)
- Explanation of why standard NLP embedding fails

## Real Data Availability

ARRL publishes contest log excerpts publicly; full logs are available to contest participants. This seed uses synthetic data to avoid copyright/privacy issues and to ensure the signal (power-law activity, sparse callsigns, co-mention structure) is present.

---

**Auto-generated data-analyst project seed.**
