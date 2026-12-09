import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict

np.random.seed(42)

# Synthetic theater data: 20 performances, ~150 seats per show
# Normal shows: random occupancy. Failure shows: tight spatial clustering.

def generate_seat_data(n_shows=20, n_seats=180, failure_indices=None):
    """Generate seat occupancy: random normally, clustered on failure shows."""
    if failure_indices is None:
        failure_indices = [5, 12]  # Shows with hidden failures
    
    # Theater layout: 12 rows × 15 seats
    rows, cols = 12, 15
    data = []
    
    for show_id in range(n_shows):
        occupied = set()
        
        if show_id in failure_indices:
            # Failure: audience clusters in a compact region (bad sightlines, tech issues)
            cluster_center_row = np.random.randint(2, 10)
            cluster_center_col = np.random.randint(2, 13)
            n_occupied = np.random.randint(80, 120)
            
            # Sample from normal distribution around cluster center
            for _ in range(n_occupied):
                r = int(np.clip(np.random.normal(cluster_center_row, 1.5), 0, 11))
                c = int(np.clip(np.random.normal(cluster_center_col, 1.5), 0, 14))
                occupied.add((r, c))
        else:
            # Normal: uniform random occupancy
            n_occupied = np.random.randint(100, 160)
            occupied = set(np.random.choice(n_seats, n_occupied, replace=False))
            occupied = {(seat_id // cols, seat_id % cols) for seat_id in occupied}
        
        for r, c in occupied:
            data.append({'show_id': show_id, 'row': r, 'col': c})
    
    return pd.DataFrame(data)

def build_adjacency_graph(seats_df, show_id):
    """Build graph: nodes = occupied seats, edges = adjacent seats (8-connectivity)."""
    show_seats = seats_df[seats_df['show_id'] == show_id][['row', 'col']].values
    G = nx.Graph()
    
    for i, (r1, c1) in enumerate(show_seats):
        G.add_node(i, pos=(r1, c1))
    
    for i, (r1, c1) in enumerate(show_seats):
        for j, (r2, c2) in enumerate(show_seats):
            if i < j and abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1:
                G.add_edge(i, j)
    
    return G

def analyze_show(seats_df, show_id):
    """Compute clustering metrics for a show."""
    G = build_adjacency_graph(seats_df, show_id)
    
    if G.number_of_nodes() < 3:
        return {'show_id': show_id, 'density': 0, 'avg_clustering': 0, 'num_communities': 0, 'modularity': 0}
    
    # Density: how tightly connected are occupied seats?
    density = nx.density(G)
    
    # Average clustering coefficient: local clustering in occupancy graph
    avg_clustering = nx.average_clustering(G)
    
    # Community detection: how many natural clusters in the occupancy graph?
    from networkx.algorithms import community
    communities_gen = community.greedy_modularity_communities(G)
    communities_list = list(communities_gen)
    num_communities = len(communities_list)
    
    # Modularity: strength of community structure
    modularity = community.modularity(G, communities_list)
    
    return {
        'show_id': show_id,
        'density': density,
        'avg_clustering': avg_clustering,
        'num_communities': num_communities,
        'modularity': modularity
    }

if __name__ == '__main__':
    seats_df = generate_seat_data()
    
    results = []
    for show_id in range(20):
        metrics = analyze_show(seats_df, show_id)
        results.append(metrics)
    
    results_df = pd.DataFrame(results)
    
    # Failure shows should have HIGH clustering (tight spatial organization)
    print("\n=== Seat Occupancy Graph Metrics by Show ===")
    print(results_df.to_string(index=False))
    
    # Identify anomalies: shows with unexpectedly high clustering
    mean_clustering = results_df['avg_clustering'].mean()
    std_clustering = results_df['avg_clustering'].std()
    threshold = mean_clustering + 1.5 * std_clustering
    
    flagged = results_df[results_df['avg_clustering'] > threshold]
    print(f"\n=== Flagged Shows (High Clustering = Likely Failures) ===")
    print(f"Threshold (mean + 1.5σ): {threshold:.3f}")
    print(flagged[['show_id', 'avg_clustering', 'modularity']].to_string(index=False))
    print(f"\nExpected failures at show_ids [5, 12]; detected: {flagged['show_id'].tolist()}")
