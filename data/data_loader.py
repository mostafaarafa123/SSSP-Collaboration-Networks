"""
Data Loader for SSSP Collaboration Networks using NetworkX
"""

import os
import networkx as nx

def load_mtx_dataset(filepath):
    """
    Reads an MTX file and extracts edges to build an undirected graph.

    Time Complexity:
        O(E) where E is the number of edges parsed from the file.

    Space Complexity:
        O(V + E) to build and store the NetworkX graph in memory.

    Input:
        filepath: string path to the .mtx dataset file.

    Output:
        G: NetworkX Graph object containing the parsed nodes and weighted edges.
    """
    G = nx.Graph()
    
    # Return empty graph if file doesn't exist
    if not os.path.exists(filepath):
        return G
        
    # Read the .mtx file and extract edges
    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f if not line.startswith('%') and line.strip()]
        
    if not lines:
        return G
        
    # The first line contains the number of nodes and edges, we can ignore it for now
    valid_edges = lines[1:]
    
    # Process each edge line and add it to the graph
    for line in valid_edges:
        parts = line.split()
        if len(parts) < 2: 
            continue
        u = int(parts[0])
        v = int(parts[1])
        
        weight = float(parts[2]) if len(parts) >= 3 else 1.0 # Default weight is 1.0 if not provided
        
        G.add_edge(u, v, weight=weight)
        
    return G

# Hardcoded paths as requested
netscience_path = r'algo_dataset\ca-netscience\ca-netscience.mtx'
hepth_path = r'algo_dataset\ca-HepTh\ca-HepTh.mtx'
GrQc_path = r'algo_dataset\ca-GrQc\ca-GrQc.mtx'
dblp_path = r'algo_dataset\ca-dblp-2012\ca-dblp-2012.mtx'
CSphd_path = r'algo_dataset\ca-CSphd\ca-CSphd.mtx'

# Keep COLLAB_DATASETS for compatibility with the rest of the project (benchmark.py, main.py)
COLLAB_DATASETS = {
    'netscience': {'name': 'ca-netscience', 'file': netscience_path},
    'hepth': {'name': 'ca-HepTh', 'file': hepth_path},
    'GrQc': {'name': 'ca-GrQc', 'file': GrQc_path},
    'dblp': {'name': 'ca-dblp-2012', 'file': dblp_path},
    'CSphd': {'name': 'ca-CSphd', 'file': CSphd_path}
}

def print_dataset_info():
    """
    Loads all core datasets and prints their summary statistics as a clean dashboard.

    Time Complexity:
        O(E_total) across all loaded datasets.

    Space Complexity:
        O(V_total + E_total) to hold all graphs in memory during analysis.

    Input:
        None (uses global COLLAB_DATASETS paths).

    Output:
        Prints a dashboard table to the standard output.
    """
    print("Loading datasets... (this may take a moment for larger ones like dblp)")
    netscience_G = load_mtx_dataset(netscience_path)
    hepth_G = load_mtx_dataset(hepth_path)
    GrQc_G = load_mtx_dataset(GrQc_path)
    dblp_G = load_mtx_dataset(dblp_path)
    CSphd_G = load_mtx_dataset(CSphd_path)

    datasets = {
        'netscience': netscience_G,
        'hepth': hepth_G,
        'GrQc': GrQc_G,
        'dblp': dblp_G,
        'CSphd': CSphd_G
    }
    
    dataset_info = {name: (G.number_of_nodes(), G.number_of_edges()) for name, G in datasets.items()}

    print("\n" + "="*55)
    print(f" {'DATASET NAME':<20} | {'NODES (V)':<12} | {'EDGES (E)':<12}")
    print("="*55)
    
    for dataset, (num_nodes, num_edges) in dataset_info.items():
        if num_nodes > 0:
            print(f" {dataset:<20} | {num_nodes:<12,} | {num_edges:<12,}")
        else:
            print(f" {dataset:<20} | {'NOT FOUND':<12} | {'-':<12}")
            
    print("="*55 + "\n")

def get_graph_stats(G: nx.Graph) -> dict:
    """
    Extracts topological and weight-based statistics from a NetworkX Graph.

    Time Complexity:
        O(V + E) because it iterates over nodes for degrees and edges for weights.

    Space Complexity:
        O(V + E) to materialize degree and weight lists.

    Input:
        G: NetworkX Graph object.

    Output:
        dict: A dictionary containing nodes, edges, avg_degree, max_degree, and weight stats.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    if n_nodes == 0:
        return {
            "nodes": 0, "edges": 0, "avg_degree": 0.0, "max_degree": 0,
            "avg_weight": 0.0, "min_weight": 0.0, "max_weight": 0.0
        }
    
    degrees = [d for n, d in G.degree()]
    avg_degree = sum(degrees) / n_nodes
    max_degree = max(degrees) if degrees else 0
    
    weights = [data.get('weight', 1.0) for u, v, data in G.edges(data=True)]
    avg_weight = sum(weights) / len(weights) if weights else 1.0
    min_weight = min(weights) if weights else 1.0
    max_weight = max(weights) if weights else 1.0
    
    return {
        "nodes": n_nodes,
        "edges": n_edges,
        "avg_degree": round(avg_degree, 2),
        "max_degree": max_degree,
        "avg_weight": round(avg_weight, 2),
        "min_weight": round(min_weight, 2),
        "max_weight": round(max_weight, 2),
    }
