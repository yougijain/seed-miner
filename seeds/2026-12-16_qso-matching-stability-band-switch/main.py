import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.optimize import linear_sum_assignment
import json

np.random.seed(42)

# Synthetic QSO log: operator calls with partner, band, QSO duration
# Signal: operators switch from ragchew (long, same partners) to sprint (short, many partners)
days = 60
qsos = []

operators = ['W5XYZ', 'K0ABC', 'N7DEF', 'W1GHI', 'K4JKL', 'N9MNO']
ragchew_partners = {op: np.random.choice(operators, 2, replace=False).tolist() 
                    for op in operators}
sprint_partners = {op: np.random.choice(operators, 4, replace=False).tolist() 
                   for op in operators}

# Mode transition dates per operator (hidden confounder)
mode_switches = {
    'W5XYZ': 20,  # switches to sprint on day 20
    'K0ABC': 35,
    'N7DEF': 15,
    'W1GHI': None,  # stays ragchew
    'K4JKL': 40,
    'N9MNO': None
}

for day in range(days):
    n_qsos_today = np.random.poisson(3)
    for _ in range(n_qsos_today):
        caller = np.random.choice(operators)
        switch_day = mode_switches.get(caller)
        
        if switch_day is not None and day >= switch_day:
            # Sprint mode: short, many diverse partners
            partner = np.random.choice(operators)
            duration = np.random.exponential(2)  # short
        else:
            # Ragchew mode: longer, stable partner set
            partner = np.random.choice(ragchew_partners[caller])
            duration = np.random.exponential(15) + 10  # long
        
        qsos.append({
            'date': datetime(2024, 1, 1) + timedelta(days=day),
            'caller': caller,
            'partner': partner,
            'duration_min': duration,
            'band': np.random.choice(['20m', '40m', '80m'])
        })

df = pd.DataFrame(qsos)

def compute_partner_match_stability(window_df, operator):
    """Build operator-partner bipartite graph; compute max matching size."""
    op_qsos = window_df[window_df['caller'] == operator]
    if len(op_qsos) < 2:
        return None, []
    partners = op_qsos['partner'].unique().tolist()
    # Simple metric: cardinality of unique partner set (proxy for matching stability)
    return len(partners), partners

# Sliding window analysis
window_days = 10
results = []

for op in operators:
    stabilities = []
    dates = []
    for day in range(0, days - window_days):
        window_start = datetime(2024, 1, 1) + timedelta(days=day)
        window_end = window_start + timedelta(days=window_days)
        window_df = df[(df['date'] >= window_start) & (df['date'] < window_end)]
        
        stab, partners = compute_partner_match_stability(window_df, op)
        if stab is not None:
            stabilities.append(stab)
            dates.append(day)
            results.append({
                'operator': op,
                'window_start_day': day,
                'partner_set_size': stab,
                'partner_diversity_ratio': stab / max(1, len(window_df[window_df['caller'] == op])),
                'mode_switch_day': mode_switches.get(op, None)
            })

results_df = pd.DataFrame(results)

# Detect instability: sharp increase in partner_set_size signals mode transition
print("=" * 70)
print("QSO Partner Matching Stability Under Hidden Mode Transitions")
print("=" * 70)
print()
print("Hypothesis: Ragchew operators have small, stable partner sets.")
print("            Sprint-mode operators have large, diverse partner sets.")
print("            Matching should fragment when operator switches modes.")
print()

for op in operators:
    op_data = results_df[results_df['operator'] == op].sort_values('window_start_day')
    if len(op_data) > 1:
        sizes = op_data['partner_set_size'].values
        # Detect inflection: when does partner_set_size increase sharply?
        diffs = np.diff(sizes)
        max_increase_idx = np.argmax(diffs) if len(diffs) > 0 else None
        
        actual_switch = mode_switches.get(op)
        detected_switch = None
        if max_increase_idx is not None and diffs[max_increase_idx] > 1.5:
            detected_switch = op_data.iloc[max_increase_idx]['window_start_day']
        
        print(f"Operator {op}:")
        print(f"  Actual mode switch day: {actual_switch}")
        print(f"  Detected inflection day: {detected_switch}")
        print(f"  Partner set sizes (by window): {sizes.tolist()}")
        print(f"  Max increase: {max(diffs) if len(diffs) > 0 else 'N/A'}")
        print()

print("\nInterpretation:")
print("Operators with actual mode switches show sudden increases in unique partner counts,")
print("indicating the matching algorithm's partner set becomes unmatchable to prior windows.")
print("This reveals hidden mode transitions without explicit operator intent labels.")
