import re
import json
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np

def generate_synthetic_qso_log(n_qsos=800, n_operators=120, power_law_alpha=1.5):
    """Generate synthetic contest log with realistic callsign distribution."""
    # Realistic amateur radio callsigns (US format)
    prefixes = ['W', 'K', 'N']
    bases = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
    suffixes = ['AA', 'AB', 'AC', 'BA', 'BB', 'BC', 'CA', 'CB', 'CC', 'DA', 'DB', 'EA']
    
    callsigns = [f"{p}{b}{s}" for p in prefixes for b in bases for s in suffixes[:6]]
    callsigns = callsigns[:n_operators]
    
    # Power-law: some operators are very active, most are rare
    freqs = np.random.zipf(power_law_alpha, n_operators)
    freqs = (freqs / freqs.sum() * n_qsos).astype(int)
    
    log = []
    qso_id = 0
    for call, freq in zip(callsigns, freqs):
        for _ in range(freq):
            # Each QSO: operator + 1-3 contacts in same session
            contacted = np.random.choice(callsigns, size=np.random.randint(1, 4), replace=False)
            log.append({
                'qso_id': qso_id,
                'operator': call,
                'contacted_calls': list(contacted),
                'freq_mhz': np.random.choice([3.5, 7, 14, 21, 28]),
                'timestamp': qso_id * 60  # seconds
            })
            qso_id += 1
    return log

def extract_callsign_coments(log):
    """Build co-mention graph: callsigns that appear together in contact chains."""
    coment_edges = defaultdict(int)
    for qso in log:
        all_calls = [qso['operator']] + qso['contacted_calls']
        for c1, c2 in combinations(sorted(set(all_calls)), 2):
            coment_edges[(c1, c2)] += 1
    return coment_edges

def build_adjacency_matrix(callsigns, edges):
    """Sparse adjacency matrix for co-mention graph."""
    call_to_idx = {c: i for i, c in enumerate(sorted(callsigns))}
    n = len(callsigns)
    adj = np.zeros((n, n))
    for (c1, c2), weight in edges.items():
        if c1 in call_to_idx and c2 in call_to_idx:
            i, j = call_to_idx[c1], call_to_idx[c2]
            adj[i, j] = adj[j, i] = weight
    return adj, call_to_idx

def greedy_graph_clustering(adj, call_to_idx, threshold=0.5):
    """Greedy modularity clustering on co-mention graph (inversion of embedding)."""
    n = len(call_to_idx)
    idx_to_call = {v: k for k, v in call_to_idx.items()}
    
    # Degree-normalized similarity: weight edges by connectivity strength
    degree = adj.sum(axis=1) + 1e-8
    sim = adj / np.outer(degree, degree)
    
    # Build clusters greedily by high-weight edges
    clusters = []
    assigned = set()
    
    for i in range(n):
        if i in assigned:
            continue
        cluster = {i}
        queue = [i]
        while queue:
            node = queue.pop(0)
            for j in np.where(adj[node] > 0)[0]:
                if j not in assigned and j not in cluster:
                    if sim[node, j] > threshold:
                        cluster.add(j)
                        queue.append(j)
        for c in cluster:
            assigned.add(c)
        clusters.append({idx_to_call[c] for c in cluster})
    
    return [c for c in clusters if len(c) > 1]

if __name__ == "__main__":
    # Generate synthetic log
    log = generate_synthetic_qso_log(n_qsos=800, n_operators=120)
    
    # Extract all callsigns
    all_calls = set()
    for qso in log:
        all_calls.add(qso['operator'])
        all_calls.update(qso['contacted_calls'])
    
    # Build co-mention edges (NLP graph technique, not embedding)
    edges = extract_callsign_coments(log)
    
    print(f"Total QSOs: {len(log)}")
    print(f"Unique callsigns: {len(all_calls)}")
    print(f"Co-mention edges: {len(edges)}")
    print(f"\nTop co-mention pairs:")
    for (c1, c2), cnt in sorted(edges.items(), key=lambda x: -x[1])[:10]:
        print(f"  {c1} <-> {c2}: {cnt} QSOs")
    
    # Cluster using graph method (inverse of word embedding NLP)
    adj, call_to_idx = build_adjacency_matrix(all_calls, edges)
    clusters = greedy_graph_clustering(adj, call_to_idx, threshold=0.3)
    
    print(f"\nDetected operator clusters (co-mention topology):")
    for i, cluster in enumerate(sorted(clusters, key=len, reverse=True)[:5]):
        print(f"  Cluster {i}: {cluster}")
    
    # Why this matters: standard word2vec would fail
    print(f"\n--- Why embedding NLP fails here ---")
    print(f"Each callsign appears ~{len(log) / len(all_calls):.1f}x in {len(log)} QSOs")
    print(f"Word2vec needs 5-10+ occurrences per token for stable embeddings.")
    print(f"Callsigns are unique identifiers, not semantic tokens.")
    print(f"Solution: invert to graph co-mention clustering instead.")
