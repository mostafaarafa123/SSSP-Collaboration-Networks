

import os
import sys
import csv
import time
import math
import networkx as nx

# Ensure imports work from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import (
    print_dataset_info,
    load_mtx_dataset,
    get_graph_stats,
    COLLAB_DATASETS
)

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
    distance_oracle,
    build_reverse_graph
)

from visualization.visualizer import (
    plot_sssp_incremental,
    animate_sssp_gif,
    plot_benchmark_results,
    plot_algorithm_comparison_bar
)

from benchmarks.benchmark import (
    benchmark_on_named_datasets,
    run_algorithm
)

# Output Directories
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
VIZ_DIR    = os.path.join(OUTPUT_DIR, 'visualizations')
BENCH_DIR  = os.path.join(OUTPUT_DIR, 'benchmarks')
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)


def print_header():
    print("*" * 70)
    print("   Final Mini-Project  - SSSP Benchmarking and Visualization")
    print("*" * 70)
    print(f"  Output Directory: {os.path.abspath(OUTPUT_DIR)}\n")


def generate_visualizations():
    print("\n Generating SSSP Visualizations (PNG and GIF)")
    print("*" * 60)

    viz_graphs = []
    for ds_key, info in COLLAB_DATASETS.items():
        ds_file = info['file']
        if os.path.exists(ds_file):
            viz_graphs.append((ds_key, load_mtx_dataset(ds_file)))
            
    if not viz_graphs:
        print("No datasets found for visualization.")
        return

    # Map SSSP category names to key and call mapping
    ALGO_CONFIGS = [
        ("Dijkstra (Binary Heap)", "dijkstra"),
        ("Dial's Algorithm",       "dial"),
        ("A* Search (ALT)",        "astar"),
        ("Bidirectional Dijkstra", "bidir"),
        ("Contraction Hierarchies","ch"),
        ("Distance Oracle",        "oracle"),
    ]

    for name, G in viz_graphs:
        stats = get_graph_stats(G)
        print(f"\nGraph: {name} ({stats['nodes']} nodes, {stats['edges']} edges)")
        
        nodes = sorted(list(G.nodes()))
        source = nodes[0]
        target = nodes[len(nodes) // 2]
        
        # Build cached precomputations for this visualization run
        cached_precomputations = {}
        try:
            landmarks, landmark_dists = preprocess_alt(G, k=min(4, stats['nodes']))
            cached_precomputations['alt_heuristic'] = {
                node: max(abs(landmark_dists[lm].get(target, 0.0) - landmark_dists[lm].get(node, 0.0)) for lm in landmarks)
                for node in G
            }
        except Exception:
            pass
            
        try:
            if stats['nodes'] < 2000:
                cached_precomputations['ch'] = preprocess_ch(G)
        except Exception:
            pass
            
        try:
            cached_precomputations['oracle'] = DistanceOracle(G, k=min(5, stats['nodes']))
        except Exception:
            pass

        for algo_label, algo_key in ALGO_CONFIGS:
            # Skip CH on large graphs in visualization mode for speed
            if stats['nodes'] >= 2000 and algo_key == "ch":
                print(f"  Skipping {algo_label} on {name} (use notebook for full results) ")
                continue

            print(f"  Running {algo_label}  ", end="", flush=True)
            t0 = time.perf_counter()
            
            try:
                if algo_key == "dijkstra":
                    dist, prev, visited = dijkstra_binary_heap(G, source)
                elif algo_key == "dial":
                    dist, prev, visited = dial_algorithm(G, source)
                elif algo_key == "astar":
                    h = cached_precomputations.get('alt_heuristic')
                    dist, prev, visited = astar(G, source, target, h)
                elif algo_key == "bidir":
                    _, prevs, visited = bidirectional_dijkstra(G, G, source, target)
                    dist = {n: 0.0 for n in G}
                    prev = prevs['forward']
                elif algo_key == "ch":
                    ch_cache = cached_precomputations.get('ch')
                    dist, prev, visited = contraction_hierarchies_simplified(G, source, precomputed_ch=ch_cache)
                elif algo_key == "oracle":
                    do_cache = cached_precomputations.get('oracle')
                    dist, prev, visited = distance_oracle(G, source, precomputed_oracle=do_cache)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                print(f"{elapsed_ms:.2f} ms     plotting     ", end="", flush=True)

                out_path = os.path.join(VIZ_DIR, f"{name}_{algo_key}.png")
                
                # Static multi-frame PNG
                plot_sssp_incremental(
                    G, source, visited, prev, dist,
                    algorithm_name=algo_label,
                    dataset_name=f"{name} ({stats['nodes']}V, {stats['edges']}E)",
                    output_path=out_path,
                    max_nodes_display=min(200, stats['nodes']),
                    target=target if algo_key in ["astar", "bidir"] else None
                )
                
                # Animated GIF
                animate_sssp_gif(
                    G, source, visited, prev, dist,
                    algorithm_name=algo_label,
                    dataset_name=f"{name} ({stats['nodes']}V, {stats['edges']}E)",
                    output_path=out_path,
                    max_nodes_display=min(200, stats['nodes']),
                    target=target if algo_key in ["astar", "bidir"] else None
                )
                print("done.")

            except Exception as ex:
                print(f"FAILED: {ex}")

    print("\nSSSP Visualizations successfully generated in outputs/visualizations/")


def run_benchmarks_and_plots():
    print("\n Running Benchmarks and Plotting Growth Curves...")
    print("*" * 60)
    dataset_results = benchmark_on_named_datasets(verbose=True)

    from benchmarks.benchmark import ALGORITHMS
    growth_results = {algo: {'nodes': [], 'edges': [], 'times': []} for algo in ALGORITHMS}

    for ds_name, data in dataset_results.items():
        # 1. Plot comparison bar charts for each dataset
        bar_out = os.path.join(BENCH_DIR, f"comparison_{ds_name}.png")
        plot_algorithm_comparison_bar(
            data['algo_times'],
            dataset_name=f"{ds_name} ({data['stats']['nodes']:,}V)",
            output_path=bar_out
        )
        
        # 2. Collect data for growth curves
        nodes = data['stats']['nodes']
        edges = data['stats']['edges']
        for algo, t in data['algo_times'].items():
            if t > 0: # > 0 means the algorithm successfully executed and was not skipped
                growth_results[algo]['nodes'].append(nodes)
                growth_results[algo]['edges'].append(edges)
                growth_results[algo]['times'].append(t)

    # Filter out algorithms with empty/None results, and sort the arrays by node count
    clean_results = {}
    for algo, data in growth_results.items():
        if data['times']:
            # Sort the points by nodes to ensure the lines in the plot connect left-to-right
            sorted_points = sorted(zip(data['nodes'], data['edges'], data['times']), key=lambda x: x[0])
            n_list, e_list, t_list = zip(*sorted_points)
            clean_results[algo] = {'nodes': list(n_list), 'edges': list(e_list), 'times': list(t_list)}

    growth_out = os.path.join(BENCH_DIR, "growth_curves.png")
    plot_benchmark_results(clean_results, output_path=growth_out)
    
    print("\nDataset performance comparison charts and growth curves saved in outputs/benchmarks/")
    return dataset_results


def save_summary_csv(dataset_results: dict):
    print("\n Writing SSSP Benchmarking Summary CSV...")
    csv_path = os.path.join(OUTPUT_DIR, "results_summary.csv")

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset", "Nodes", "Edges",
            "Algorithm", "Execution_Time_ms"
        ])
        for ds_name, data in dataset_results.items():
            stats = data['stats']
            for algo, t in data['algo_times'].items():
                writer.writerow([
                    ds_name,
                    stats['nodes'],
                    stats['edges'],
                    algo,
                    round(t, 8)
                ])

    print(f"  Summary saved -> {csv_path}")


def print_summary_table(dataset_results: dict):
    print("\n\n" + "*" * 90)
    print("  SSSP BENCHMARK PERFORMANCE DASHBOARD ".center(90))
    print("*" * 90)
    print(f" {'Dataset':<15} | {'Nodes (V)':<10} | {'Edges (E)':<10} | {'Algorithm':<28} | {'Time (ms)':<10}")
    print("*" * 90)
    
    for ds_name, data in sorted(dataset_results.items(), key=lambda kv: kv[1]['stats']['nodes']):
        stats = data['stats']
        is_first = True
        for algo, t in sorted(data['algo_times'].items(), key=lambda kv: kv[1] if kv[1] > 0 else float('inf')):
            ds_str = ds_name if is_first else ""
            node_str = f"{stats['nodes']:,}" if is_first else ""
            edge_str = f"{stats['edges']:,}" if is_first else ""
            
            if t > 0:
                t_str = f"{t:8.2f} ms"
            else:
                t_str = "Skipped"
                
            print(f" {ds_str:<15} | {node_str:<10} | {edge_str:<10} | {algo:<28} | {t_str}")
            is_first = False
        print("*" * 90)
    print("*" * 90 + "\n")


# Main Execution
print_header()

#  Ensure datasets are ready and print their stats
print("\n Loading Collaboration Network Datasets...")
print_dataset_info()

#  Run Visualizations
generate_visualizations()

#  Run Benchmarks and Plots on real datasets
ds_results = run_benchmarks_and_plots()

#  Save summary CSV
save_summary_csv(ds_results)

# Print summary performance dashboard in the terminal
print_summary_table(ds_results)

print("\n" + "*" * 70)
print("  ALL SHORTEST PATHS RESULTS SUCCESSFULLY GENERATED!")
print(f"  Visuals and graphs folder: {OUTPUT_DIR}")
print("*" * 70)
