import numpy as np
import pandas as pd
from scipy.stats import kstest
import json

np.random.seed(42)

def generate_synthetic_qso_log():
    """Generate synthetic QSO log with mode switches causing interval fragmentation."""
    qsos = []
    time = 0
    operator_state = 'ragchew'  # start in ragchew mode
    state_switch_times = [300, 700, 1200]  # time indices where mode changes
    state_sequence = ['ragchew', 'contest', 'ragchew', 'contest']
    state_idx = 0
    
    for i in range(400):
        if time in state_switch_times:
            operator_state = state_sequence[state_idx]
            state_idx += 1
        
        # Ragchew: long intervals (exponential mean ~40s), same band
        # Contest: short intervals (exponential mean ~8s), frequent band switches
        if operator_state == 'ragchew':
            interval = np.random.exponential(40)
            band = np.random.choice(['20m', '40m'], p=[0.8, 0.2])
        else:
            interval = np.random.exponential(8)
            band = np.random.choice(['20m', '40m', '80m'], p=[0.4, 0.4, 0.2])
        
        time += interval
        qsos.append({
            'qso_id': i,
            'time': time,
            'interval': interval,
            'band': band,
            'true_mode': operator_state
        })
    
    return pd.DataFrame(qsos)

def bin_pack_intervals(intervals, max_bin_time=120, band_constraint=True, bands=None):
    """Attempt to pack intervals into contiguous activity blocks.
    Returns: (num_bins, feasibility_score, fragmentation_ratio)
    feasibility_score: fraction of intervals successfully packed into bins of max_bin_time.
    fragmentation_ratio: how many single-interval bins were created (high = fragmented).
    """
    if band_constraint and bands is not None:
        # With band switching constraint: can't cross band boundaries
        bins_by_band = {}
        for b in set(bands):
            mask = bands == b
            band_intervals = intervals[mask]
            bins_by_band[b] = bin_pack_simple(band_intervals, max_bin_time)
        total_bins = sum(len(b) for b in bins_by_band.values())
    else:
        total_bins = len(bin_pack_simple(intervals, max_bin_time))
    
    # Calculate fragmentation: single-interval bins / total bins
    if total_bins == 0:
        fragmentation = 0
    else:
        single_bins = sum(1 for b in bin_pack_simple(intervals, max_bin_time) if len(b) == 1)
        fragmentation = single_bins / total_bins
    
    feasibility = 1.0 - (fragmentation / 2)  # normalize
    return total_bins, feasibility, fragmentation

def bin_pack_simple(intervals, max_bin_time):
    """Greedy first-fit bin packing."""
    bins = []
    for interval in sorted(intervals):
        placed = False
        for bin_list in bins:
            if sum(bin_list) + interval <= max_bin_time:
                bin_list.append(interval)
                placed = True
                break
        if not placed:
            bins.append([interval])
    return bins

def detect_mode_switches_via_packing(df, window_size=50, band_constraint=True):
    """Detect mode switches by measuring packing feasibility collapse."""
    results = []
    
    for start_idx in range(0, len(df) - window_size, window_size // 2):
        window = df.iloc[start_idx:start_idx + window_size]
        intervals = window['interval'].values
        bands = window['band'].values if band_constraint else None
        
        _, feasibility, fragmentation = bin_pack_intervals(
            intervals, max_bin_time=120, band_constraint=band_constraint, bands=bands
        )
        
        # Stationarity test: intervals should come from single distribution if mode is stable
        d_stat, p_value = kstest(intervals, 'expon', args=(0, intervals.mean()))
        
        results.append({
            'window_start': start_idx,
            'mean_interval': intervals.mean(),
            'feasibility': feasibility,
            'fragmentation': fragmentation,
            'stationarity_p': p_value,
            'ks_stat': d_stat,
            'true_mode_majority': window['true_mode'].mode()[0]
        })
    
    return pd.DataFrame(results)

def main():
    df = generate_synthetic_qso_log()
    
    print("=== QSO Interval Stationarity Collapse Under Band-Switching ===")
    print(f"Generated {len(df)} QSOs with hidden mode switches.")
    print(f"\nMode distribution: {df['true_mode'].value_counts().to_dict()}")
    print(f"\nSample QSO intervals (first 10):")
    print(df[['qso_id', 'interval', 'band', 'true_mode']].head(10))
    
    detection_results = detect_mode_switches_via_packing(
        df, window_size=50, band_constraint=True
    )
    
    print("\n=== Packing Feasibility Trajectory ===")
    print(detection_results[['window_start', 'mean_interval', 'feasibility', 'fragmentation', 'stationarity_p']].to_string())
    
    # Identify collapse points (feasibility drop + high fragmentation + low stationarity p)
    collapse_threshold_feasibility = 0.65
    collapse_threshold_p = 0.01
    detection_results['is_collapse'] = (
        (detection_results['feasibility'] < collapse_threshold_feasibility) &
        (detection_results['stationarity_p'] < collapse_threshold_p)
    )
    
    collapses = detection_results[detection_results['is_collapse']]
    print(f"\n=== Detected {len(collapses)} Mode Switch Events ===")
    print(collapses[['window_start', 'feasibility', 'stationarity_p', 'true_mode_majority']])
    
    print("\n=== Interpretation ===")
    print("High fragmentation + low packing feasibility + low stationarity p-value")
    print("=> intervals are non-stationary (likely mode switch)")
    print("Band-switching constraint forces fragmentation; relaxing it shows the structural break.")
    
    with open('detection_results.json', 'w') as f:
        json.dump(detection_results.to_dict(orient='records'), f, indent=2)
    print("\nResults saved to detection_results.json")

if __name__ == '__main__':
    main()
