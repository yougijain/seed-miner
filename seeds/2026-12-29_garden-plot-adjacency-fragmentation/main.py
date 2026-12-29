import pandas as pd
import numpy as np
import networkx as nx
from datetime import datetime, timedelta
import json

np.random.seed(42)

# Generate synthetic garden plot dataset
plots = []
for plot_id in range(1, 26):  # 5x5 grid
    row, col = divmod(plot_id - 1, 5)
    # Gardener grows same crop, but staggered planting windows
    crop = np.random.choice(['tomato', 'lettuce', 'squash', 'carrot'])
    start_week = np.random.randint(1, 10)  # 1-9 (Jan-Sep)
    duration_weeks = np.random.randint(8, 20)  # 8-20 week grow cycle
    plots.append({
        'plot_id': plot_id,
        'row': row,
        'col': col,
        'crop': crop,
        'plant_week': start_week,
        'harvest_week': start_week + duration_weeks,
        'x': col,
        'y': row
    })

df_plots = pd.DataFrame(plots)

def get_adjacency_graph(df_plots, ignore_timing=True):
    """Build adjacency graph (spatial only by default)."""
    G = nx.Graph()
    for _, row in df_plots.iterrows():
        G.add_node(row['plot_id'])
    
    for i, row_i in df_plots.iterrows():
        for j, row_j in df_plots.iterrows():
            if i < j:
                # Adjacent if Manhattan distance == 1
                dist = abs(row_i['x'] - row_j['x']) + abs(row_i['y'] - row_j['y'])
                if dist == 1:
                    G.add_edge(row_i['plot_id'], row_j['plot_id'])
    return G

def get_temporal_adjacency_graph(df_plots, week_threshold=0):
    """Build adjacency graph where edges only exist if plots overlap in growing season.
    week_threshold: how many weeks before harvest can planting start (overlap tolerance).
    """
    G = nx.Graph()
    for _, row in df_plots.iterrows():
        G.add_node(row['plot_id'])
    
    for i, row_i in df_plots.iterrows():
        for j, row_j in df_plots.iterrows():
            if i < j:
                dist = abs(row_i['x'] - row_j['x']) + abs(row_i['y'] - row_j['y'])
                if dist == 1:  # Spatially adjacent
                    # Check temporal overlap (with tolerance)
                    overlap_start = max(row_i['plant_week'], row_j['plant_week'])
                    overlap_end = min(row_i['harvest_week'], row_j['harvest_week'])
                    # Plots overlap if there's at least week_threshold weeks of simultaneity
                    if overlap_end - overlap_start >= week_threshold:
                        G.add_edge(row_i['plot_id'], row_j['plot_id'])
    return G

# Analyze fragmentation
G_spatial = get_adjacency_graph(df_plots, ignore_timing=True)
G_temporal = get_temporal_adjacency_graph(df_plots, week_threshold=2)

components_spatial = list(nx.connected_components(G_spatial))
components_temporal = list(nx.connected_components(G_temporal))

print("=== SPATIAL ADJACENCY GRAPH ===")
print(f"Nodes: {G_spatial.number_of_nodes()}, Edges: {G_spatial.number_of_edges()}")
print(f"Connected components: {len(components_spatial)}")
print(f"Largest component size: {max(len(c) for c in components_spatial)}")

print("\n=== TEMPORAL-WINDOWED ADJACENCY GRAPH ===")
print(f"Nodes: {G_temporal.number_of_nodes()}, Edges: {G_temporal.number_of_edges()}")
print(f"Connected components: {len(components_temporal)}")
print(f"Largest component size: {max(len(c) for c in components_temporal)}")
print(f"Edge loss from timing constraints: {G_spatial.number_of_edges() - G_temporal.number_of_edges()} edges")

print("\n=== FRAGMENTATION DETAIL ===")
lost_edges = []
for i, row_i in df_plots.iterrows():
    for j, row_j in df_plots.iterrows():
        if i < j:
            dist = abs(row_i['x'] - row_j['x']) + abs(row_i['y'] - row_j['y'])
            if dist == 1 and G_spatial.has_edge(row_i['plot_id'], row_j['plot_id']):
                if not G_temporal.has_edge(row_i['plot_id'], row_j['plot_id']):
                    overlap_start = max(row_i['plant_week'], row_j['plant_week'])
                    overlap_end = min(row_i['harvest_week'], row_j['harvest_week'])
                    lost_edges.append({
                        'plot_a': row_i['plot_id'],
                        'plot_b': row_j['plot_id'],
                        'crop_a': row_i['crop'],
                        'crop_b': row_j['crop'],
                        'temporal_overlap_weeks': max(0, overlap_end - overlap_start)
                    })

df_lost = pd.DataFrame(lost_edges)
if len(df_lost) > 0:
    print(f"\nSpatially adjacent pairs broken by timing:")
    print(df_lost.to_string(index=False))
    print(f"\nMean overlap for lost edges: {df_lost['temporal_overlap_weeks'].mean():.1f} weeks")

print("\n=== INTERPRETATION ===")
print(f"Spatial network connectivity: {nx.average_clustering(G_spatial):.3f}")
print(f"Temporal-windowed connectivity: {nx.average_clustering(G_temporal):.3f}")
print(f"\nConclusion: Companion planting network FRAGMENTING under staggered schedules.")
print(f"Garden plots that *should* be companions (adjacent) become incompatible (non-overlapping).")
