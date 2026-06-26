"""
Benchmarking Module for SSSP Algorithms
Measures and compares execution time of SSSP algorithms across NetworkX datasets.
"""

import os
import time
import math
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any

from algorithms.sssp_algorithms import (
    dijkstra_binary_heap,
    dijkstra_dary_heap,
    dijkstra_radix_heap,
    dial_algorithm,
    astar,
    preprocess_alt,
    bidirectional_dijkstra,
    preprocess_ch,
    contraction_hierarchies_simplified,
    DistanceOracle,
    distance_oracle
)

ALGORITHMS = [
    "Dijkstra (Binary Heap)",
    "Dijkstra (D-ary Heap)",
    "Dijkstra (Radix Heap)",
    "Dial's Algorithm",
    "A* Search",
    "Bidirectional Dijkstra",
    "Contraction Hierarchies",
    "Distance Oracle",
]


def run_algorithm(algo_name: str, G: nx.Graph, source: Any, target: Any = None, cached_precomputations: Optional[dict] = None) -> Tuple[float, Dict[Any, float], Dict[Any, Optional[Any]], List[Any]]:
    """
    Executes a specific SSSP algorithm utilizing cached precomputations for an accurate query-only benchmark.

    Time Complexity:
        O(QueryTime(algo_name)) depending on the algorithm dispatched.

    Space Complexity:
        O(Space(algo_name)) depending on the algorithm dispatched.

    Input:
        algo_name: string identifier for the algorithm to run.
        G: NetworkX Graph object.
        source: starting node.
        target: (Optional) destination node for target-specific algorithms.
        cached_precomputations: (Optional) dictionary containing preprocessed data (CH, Oracle, ALT).

    Output:
        Tuple containing:
        - elapsed (float): execution time in seconds.
        - dist (dict): shortest distance mappings.
        - prev (dict): predecessor pointers.
        - visited (list): order of visited nodes.
    """
    if target is None:
        nodes = list(G.nodes())
        target = nodes[len(nodes) // 2] if nodes else source

    if cached_precomputations is None:
        cached_precomputations = {}

    start = time.perf_counter()

    if algo_name == "Dijkstra (Binary Heap)":
        dist, prev, visited = dijkstra_binary_heap(G, source)

    elif algo_name == "Dijkstra (D-ary Heap)":
        dist, prev, visited = dijkstra_dary_heap(G, source, cost=4)

    elif algo_name == "Dijkstra (Radix Heap)":
        dist, prev, visited = dijkstra_radix_heap(G, source)

    elif algo_name == "Dial's Algorithm":
        dist, prev, visited = dial_algorithm(G, source)

    elif algo_name == "A* Search":
        # Use precomputed ALT heuristic
        h = cached_precomputations.get('alt_heuristic')
        if h is None:
            h = {node: 0.0 for node in G}
        dist, prev, visited = astar(G, source, target, h)

    elif algo_name == "Bidirectional Dijkstra":
        best_d, prevs, visited = bidirectional_dijkstra(G, G, source, target)
        dist = {target: best_d}
        prev = prevs['forward']

    elif algo_name == "Contraction Hierarchies":
        ch_cache = cached_precomputations.get('ch')
        dist, prev, visited = contraction_hierarchies_simplified(G, source, precomputed_ch=ch_cache)

    elif algo_name == "Distance Oracle":
        do_cache = cached_precomputations.get('oracle')
        dist, prev, visited = distance_oracle(G, source, precomputed_oracle=do_cache)

    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms, dist, prev, visited



def benchmark_on_named_datasets(verbose: bool = True, skip_heavy: bool = True) -> Dict[str, dict]:
    """
    Orchestrates benchmarks across all 5 collaboration network datasets.

    Time Complexity:
        O(Total Execution Time of All Valid Algorithms Across All Datasets).

    Space Complexity:
        O(Max(V+E) + Precomputations) - memory clears out for each new dataset loop.

    Input:
        verbose: bool to toggle console printing of benchmark progress.
        skip_heavy: bool - if True, skips CH preprocessing on large graphs (>= 2000 nodes)
                    to avoid long waits. Set to False to run ALL algorithms without skipping.

    Output:
        dataset_results: nested dictionary holding 'algo_times', 'stats', and 'info' for each dataset.
    """
    from data.data_loader import COLLAB_DATASETS, load_mtx_dataset, get_graph_stats
    
    dataset_results = {}

    for name, info in COLLAB_DATASETS.items():
        filepath = info['file']
        if not os.path.exists(filepath):
            if verbose:
                print(f"\n[skip] Dataset {name} not found at {filepath}")
            continue
            
        if verbose:
            print(f"\n=== Dataset: {name} ({info['name']}) ===")
            
        G = load_mtx_dataset(filepath)
        stats = get_graph_stats(G)
        
        nodes_list = list(G.nodes())
        if not nodes_list:
            continue
            
        source = nodes_list[0]
        target = nodes_list[len(nodes_list) // 2]
        
        # Build cached precomputations
        cached_precomputations = {}
        
        # Precomputations for all graphs
        try:
            landmarks, landmark_dists = preprocess_alt(G, k=min(4, G.number_of_nodes()))
            cached_precomputations['alt_heuristic'] = {
                node: max(abs(landmark_dists[lm].get(target, 0.0) - landmark_dists[lm].get(node, 0.0)) for lm in landmarks)
                for node in G
            }
        except Exception:
            pass
                
        try:
            # Skip CH preprocessing on large graphs only when skip_heavy is True
            if skip_heavy and stats['nodes'] >= 2000:
                cached_precomputations['ch'] = None
            else:
                cached_precomputations['ch'] = preprocess_ch(G)
        except Exception:
            pass
                
        try:
            cached_precomputations['oracle'] = DistanceOracle(G, k=min(5, G.number_of_nodes()))
        except Exception:
            pass

        algo_times = {}
        for algo in ALGORITHMS:
            # Skip CH on large graphs only when skip_heavy is True
            if skip_heavy and stats['nodes'] >= 2000 and algo == "Contraction Hierarchies":
                if verbose:
                    print(f"  {algo:<30} [skipped - use skip_heavy=False to run]")
                algo_times[algo] = 0.0
                continue
            try:
                elapsed, _, _, _ = run_algorithm(algo, G, source, target, cached_precomputations)
                algo_times[algo] = elapsed
                if verbose:
                    print(f"  {algo:<30} {elapsed:.2f} ms")
            except Exception as ex:
                algo_times[algo] = 0.0
                if verbose:
                    print(f"  {algo:<30} ERROR: {ex}")

        dataset_results[name] = {
            'algo_times': algo_times,
            'stats': stats,
            'info': info
        }

    return dataset_results
