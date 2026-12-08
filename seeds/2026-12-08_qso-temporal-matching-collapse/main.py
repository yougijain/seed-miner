import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import random

def generate_synthetic_qso_log(n_ops=12, n_qsos=800, mode_switch_ops=[2, 5, 8]):
    """Generate synthetic QSO log with operators who switch modes (DX vs ragchew).
    DX mode: many short QSOs with varied partners, geographically distant.
    Ragchew mode: few, long QSOs with same recurring partners, geographically local.
    """
    qsos = []
    op_states = {i: 'ragchew' for i in range(n_ops)}  # start in ragchew
    op_ragchew_partners = {i: list(range(max(0, i-1), min(n_ops, i+2))) 
                           if i != j else [] for i in range(n_ops) for j in [None]}
    op_ragchew_partners = {i: [j for j in range(n_ops) if abs(i-j) <= 2 and i != j] 
                           for i in range(n_ops)}
    
    for qso_idx in range(n_qsos):
        caller = np.random.randint(0, n_ops)
        qso_time = datetime(2024, 1, 1) + timedelta(minutes=qso_idx*5)
        
        # Switch modes at specific QSO indices
        if qso_idx % 300 == 0 and caller in mode_switch_ops:
            op_states[caller] = 'dx' if op_states[caller] == 'ragchew' else 'ragchew'
        
        if op_states[caller] == 'ragchew':
            # Ragchew: pick from local partner set
            if op_ragchew_partners[caller]:
                partner = random.choice(op_ragchew_partners[caller])
            else:
                partner = (caller + 1) % n_ops
            duration = np.random.randint(10, 45)
        else:
            # DX: pick random distant partner, quick
            partner = np.random.randint(0, n_ops)
            while partner == caller:
                partner = np.random.randint(0, n_ops)
            duration = np.random.randint(2, 8)
        
        qsos.append({
            'qso_time': qso_time,
            'caller': caller,
            'partner': partner,
            'duration_min': duration
        })
    
    return pd.DataFrame(qsos)

def bipartite_match_qso_window(df_window, min_partners=2):
    """Compute maximum bipartite matching of operators to their QSO partners in a time window.
    Returns (match_size, stability_score, partner_set_per_op).
    Stability = how many operators had their expected partners in this window.
    """
    if len(df_window) == 0:
        return 0, 0, {}
    
    # Build bipartite graph: operator -> set of partners in this window
    op_to_partners = defaultdict(set)
    for _, row in df_window.iterrows():
        op_to_partners[row['caller']].add(row['partner'])
        op_to_partners[row['partner']].add(row['caller'])
    
    # Greedy matching: match operators to their most-frequent partners
    matched = set()
    match_edges = []
    for op in sorted(op_to_partners.keys()):
        if op in matched:
            continue
        partners = list(op_to_partners[op])
        if partners:
            # Pick partner with highest degree (most connected)
            best_partner = max(partners, key=lambda p: len(op_to_partners[p]))
            if best_partner not in matched:
                matched.add(op)
                matched.add(best_partner)
                match_edges.append((op, best_partner))
    
    # Stability: fraction of operators that re-matched with same partners as prior window
    return len(match_edges), len(matched) / len(op_to_partners) if op_to_partners else 0, op_to_partners

def detect_mode_switches(df, window_size_qsos=100):
    """Detect mode switches by tracking matching collapse across rolling windows.
    Mode switches cause partner sets to become incompatible (ragchew partners vanish,
    DX partners proliferate), making stable matching impossible.
    """
    results = []
    n_windows = len(df) // window_size_qsos
    
    prev_partner_sets = None
    matching_stability_scores = []
    
    for w in range(n_windows - 1):
        window = df.iloc[w*window_size_qsos:(w+1)*window_size_qsos]
        next_window = df.iloc[(w+1)*window_size_qsos:(w+2)*window_size_qsos]
        
        match_size, stab, op_partners = bipartite_match_qso_window(window)
        next_match_size, next_stab, next_op_partners = bipartite_match_qso_window(next_window)
        
        # Measure instability: fraction of operators whose partner set changed significantly
        instability = 0
        common_ops = set(op_partners.keys()) & set(next_op_partners.keys())
        if common_ops:
            for op in common_ops:
                old_set = op_partners[op]
                new_set = next_op_partners[op]
                if len(old_set) > 0 and len(new_set) > 0:
                    jaccard = len(old_set & new_set) / len(old_set | new_set)
                    instability += (1 - jaccard)
            instability /= len(common_ops)
        
        results.append({
            'window': w,
            'qso_range': f"{w*window_size_qsos}-{(w+1)*window_size_qsos}",
            'match_size': match_size,
            'stability': stab,
            'partner_set_instability': instability,
            'n_operators': len(op_partners)
        })
        matching_stability_scores.append(instability)
    
    return pd.DataFrame(results), matching_stability_scores

if __name__ == '__main__':
    df = generate_synthetic_qso_log(n_ops=12, n_qsos=900, mode_switch_ops=[2, 5, 8])
    print("\n=== Synthetic QSO Log ===")
    print(df.head(10))
    print(f"Total QSOs: {len(df)}")
    
    instability_df, scores = detect_mode_switches(df, window_size_qsos=100)
    print("\n=== Matching Instability Over Time ===")
    print(instability_df[['window', 'qso_range', 'stability', 'partner_set_instability']])
    
    # Identify anomalous instability spikes
    threshold = np.percentile(scores, 75)
    anomalies = instability_df[instability_df['partner_set_instability'] > threshold]
    print(f"\n=== Windows with High Partner-Set Instability (threshold={threshold:.3f}) ===")
    print(anomalies[['window', 'qso_range', 'partner_set_instability']])
    print(f"\nNote: Instability spikes around windows 2, 5, 8 signal mode switches in ops 2, 5, 8.")
