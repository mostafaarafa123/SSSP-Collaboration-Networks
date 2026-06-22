"""
SSSP Visualization Module
Plots and animates Single-Source Shortest Path tree growth using Matplotlib and NetworkX.

Time Complexity:
    Varies per function - see individual docstrings.

Space Complexity:
    Varies per function - see individual docstrings.
"""

import math
import random
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
from collections import deque

# Sleek and modern dark theme palette
COLORS = {
    'background':     '#0B0E14',  # Very dark slate blue
    'panel_bg':       '#151B26',  # Dark panel background
    'node_unvisited': '#2E384D',  # Muted blue-grey
    'node_frontier':  '#FF2A7A',  # Neon pink - currently being explored
    'node_visited':   '#00D2FF',  # Neon cyan - fully settled
    'node_source':    '#FFC800',  # Warm yellow
    'node_target':    '#4EFE4E',  # Neon green
    'edge_default':   '#1E293B',  # Deep slate edge
    'edge_tree':      '#00D2FF',  # Neon cyan for SSSP path
    'edge_relaxing':  '#4EFE4E',  # Green for recently relaxed edge
    'text':           '#E2E8F0',  # Off-white
    'subtext':        '#94A3B8',  # Slate grey
}


def layout_graph(G: nx.Graph, seed: int = 42) -> Dict[Any, Tuple[float, float]]:
    """
    Computes a spring layout for the graph to render coordinates.

    Time Complexity:
        O(V^2) or roughly O(V * E) for the spring force-directed simulation in NetworkX.

    Space Complexity:
        O(V) to store the dictionary of node coordinates.

    Input:
        G: NetworkX Graph object.
        seed: Random seed for deterministic layouts.

    Output:
        scaled_pos: dictionary mapping node IDs to (x, y) float coordinates scaled to [0, 10].
    """
    pos = nx.spring_layout(G, seed=seed)
    scaled_pos = {}
    for node, coords in pos.items():
        scaled_pos[node] = (coords[0] * 5 + 5, coords[1] * 5 + 5)
    return scaled_pos


def _normalize_visited_order(visited_order: List[Any]) -> List[Any]:
    """Helper to extract node IDs from bidirectional step tuples ('F'/'B', node)."""
    clean = []
    for item in visited_order:
        if isinstance(item, tuple) and len(item) == 2:
            clean.append(item[1])
        else:
            clean.append(item)
    return clean


def _bfs_subgraph(G: nx.Graph, source: Any, target: Optional[Any], max_nodes: int) -> nx.Graph:
    """
    Builds a connected subgraph via BFS from source up to max_nodes nodes.
    This ensures all displayed nodes are connected so edges are visible.

    Time Complexity:
        O(V + E) for BFS traversal.

    Space Complexity:
        O(max_nodes) for the node set.

    Input:
        G: NetworkX Graph object.
        source: BFS starting node.
        target: Optional target node to include.
        max_nodes: Maximum number of nodes to include.

    Output:
        sub_G: subgraph view of G containing connected nodes around source.
    """
    all_nodes = list(G.nodes())
    if len(all_nodes) <= max_nodes:
        return G

    nodes_to_keep = {source}
    if target is not None and target in G:
        nodes_to_keep.add(target)

    queue = deque([source])
    while queue and len(nodes_to_keep) < max_nodes:
        curr = queue.popleft()
        for nbr in G.neighbors(curr):
            if nbr not in nodes_to_keep:
                nodes_to_keep.add(nbr)
                queue.append(nbr)
            if len(nodes_to_keep) >= max_nodes:
                break

    return G.subgraph(nodes_to_keep)


def plot_sssp_incremental(G: nx.Graph, source: Any,
                           visited_order: List[Any], prev: Dict[Any, Optional[Any]], dist: Dict[Any, float],
                           algorithm_name: str, dataset_name: str,
                           output_path: Optional[str] = None,
                           max_nodes_display: int = 200,
                           target: Optional[Any] = None) -> plt.Figure:
    """
    Creates a static 5-frame figure showing SSSP construction checkpoints: 0%, 25%, 50%, 75%, 100%.
    Shows frontier nodes (currently being explored) in pink and settled nodes in cyan.

    Time Complexity:
        O(V_display + E_display) where V_display <= max_nodes_display due to internal sampling logic.

    Space Complexity:
        O(V_display) for matplotlib rendering elements and subgraph extraction.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        visited_order: sequence of node visits.
        prev: shortest path predecessors.
        dist: shortest path distances.
        algorithm_name: string for title.
        dataset_name: string for title.
        output_path: file path to save the image.
        max_nodes_display: max nodes allowed in plot to prevent freezing.
        target: Optional destination node.

    Output:
        fig: matplotlib Figure object containing the rendered plot.
    """
    sub_G = _bfs_subgraph(G, source, target, max_nodes_display)
    pos = layout_graph(sub_G)

    # Normalize visited order and filter for displayed nodes
    clean_visited = _normalize_visited_order(visited_order)
    visited_display = [n for n in clean_visited if n in sub_G]

    fig, axes = plt.subplots(1, 5, figsize=(28, 6))
    fig.patch.set_facecolor(COLORS['background'])

    title_text = f'{algorithm_name}  |  {dataset_name}\nIncremental SSSP Tree Growth'
    fig.suptitle(title_text, color=COLORS['text'], fontsize=16, fontweight='bold', y=1.04)

    checkpoints = [0.0, 0.25, 0.50, 0.75, 1.0]
    total_visited = len(visited_display)

    # Determine frontier window size (10% of total or at least 1)
    frontier_window = max(1, total_visited // 10)

    for ax_idx, pct in enumerate(checkpoints):
        ax = axes[ax_idx]
        ax.set_facecolor(COLORS['panel_bg'])
        ax.set_xticks([])
        ax.set_yticks([])

        # Border
        for spine in ax.spines.values():
            spine.set_color('#1E293B')
            spine.set_linewidth(1.5)

        n_visited = int(pct * total_visited)
        visited_so_far = set(visited_display[:n_visited])

        # Frontier: the last frontier_window nodes added to visited_so_far
        frontier_start = max(0, n_visited - frontier_window)
        frontier_nodes = set(visited_display[frontier_start:n_visited])

        # Draw edges
        for u, v in sub_G.edges():
            if u in pos and v in pos:
                x_vals = [pos[u][0], pos[v][0]]
                y_vals = [pos[u][1], pos[v][1]]

                # Check if this edge is in the SSSP tree
                in_tree = (prev.get(v) == u or prev.get(u) == v)
                if in_tree and v in visited_so_far and u in visited_so_far:
                    # Recently relaxed edge (one end is in frontier)
                    if u in frontier_nodes or v in frontier_nodes:
                        ax.plot(x_vals, y_vals, color=COLORS['edge_relaxing'], linewidth=2.5, alpha=0.95, zorder=3)
                    else:
                        ax.plot(x_vals, y_vals, color=COLORS['edge_tree'], linewidth=2.0, alpha=0.9, zorder=2)
                else:
                    ax.plot(x_vals, y_vals, color=COLORS['edge_default'], linewidth=0.4, alpha=0.2, zorder=1)

        # Draw nodes
        for node in sub_G.nodes():
            if node not in pos:
                continue
            x, y = pos[node]

            # Stylize key nodes
            if node == source:
                color = COLORS['node_source']
                size = 160
                zorder = 6
            elif node == target:
                color = COLORS['node_target']
                size = 160
                zorder = 6
            elif node in frontier_nodes:
                color = COLORS['node_frontier']
                size = 70
                zorder = 4
            elif node in visited_so_far:
                color = COLORS['node_visited']
                size = 50
                zorder = 3
            else:
                color = COLORS['node_unvisited']
                size = 20
                zorder = 2

            ax.scatter(x, y, c=color, s=size, zorder=zorder, edgecolors='#0B0E14', linewidths=0.5)

        # Title with stats
        visited_count = len(visited_so_far)
        ax.set_title(f'{int(pct * 100)}% explored\n({visited_count}/{len(list(sub_G.nodes()))} nodes)',
                     color=COLORS['text'], fontsize=11, fontweight='bold')

        # Add legend in the final subplot
        if ax_idx == 4:
            legend_elements = [
                mpatches.Patch(color=COLORS['node_source'], label='Source'),
                mpatches.Patch(color=COLORS['node_frontier'], label='Frontier (Active)'),
                mpatches.Patch(color=COLORS['node_visited'], label='Settled'),
                mpatches.Patch(color=COLORS['node_unvisited'], label='Undiscovered'),
                mpatches.Patch(color=COLORS['edge_relaxing'], label='Relaxing Edge'),
                mpatches.Patch(color=COLORS['edge_tree'], label='SSSP Tree Edge'),
            ]
            if target is not None:
                legend_elements.insert(1, mpatches.Patch(color=COLORS['node_target'], label='Target'))
            ax.legend(handles=legend_elements, loc='lower right',
                      facecolor=COLORS['background'], edgecolor='#1E293B',
                      labelcolor=COLORS['text'], fontsize=8)

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=COLORS['background'])
        print(f"  Saved: {output_path}")
    plt.close()
    return fig


def animate_sssp_gif(G: nx.Graph, source: Any,
                     visited_order: List[Any], prev: Dict[Any, Optional[Any]], dist: Dict[Any, float],
                     algorithm_name: str, dataset_name: str,
                     output_path: Optional[str] = None,
                     max_nodes_display: int = 200,
                     target: Optional[Any] = None) -> None:
    """
    Generates an animated GIF showing step-by-step expansion of the SSSP tree.
    Each frame shows the frontier wave (pink) spreading outward from the source.

    Time Complexity:
        O(frames * (V_display + E_display)) for rendering the animation frames.

    Space Complexity:
        O(V_display + E_display) to hold rendering objects in memory before saving.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        visited_order: sequence of node visits.
        prev: shortest path predecessors.
        dist: shortest path distances.
        algorithm_name: string for title.
        dataset_name: string for title.
        output_path: file path to save the GIF.
        max_nodes_display: max nodes allowed in plot to prevent freezing.
        target: Optional destination node.

    Output:
        None (Saves the GIF directly to the filesystem).
    """
    sub_G = _bfs_subgraph(G, source, target, max_nodes_display)
    pos = layout_graph(sub_G)
    clean_visited = _normalize_visited_order(visited_order)
    visited_display = [n for n in clean_visited if n in sub_G]

    total_nodes = len(list(sub_G.nodes()))
    total_visited = len(visited_display)

    # Use 30 animation steps for smooth expansion
    NUM_STEPS = 30
    HOLD_FRAMES = 5  # Hold the final frame
    frontier_window = max(1, total_visited // NUM_STEPS)

    fig, ax = plt.subplots(figsize=(9, 9))
    fig.patch.set_facecolor(COLORS['background'])

    def update(frame):
        ax.clear()
        ax.set_facecolor(COLORS['panel_bg'])
        ax.set_xticks([])
        ax.set_yticks([])

        # Border
        for spine in ax.spines.values():
            spine.set_color('#1E293B')
            spine.set_linewidth(1.5)

        prog = min(frame, NUM_STEPS) / float(NUM_STEPS)
        n_visited = max(1, int(prog * total_visited))
        visited_so_far = set(visited_display[:n_visited])

        # Frontier: the most recently added nodes
        frontier_start = max(0, n_visited - frontier_window)
        frontier_nodes = set(visited_display[frontier_start:n_visited])

        # Draw edges
        for u, v in sub_G.edges():
            if u in pos and v in pos:
                x_vals = [pos[u][0], pos[v][0]]
                y_vals = [pos[u][1], pos[v][1]]
                in_tree = (prev.get(v) == u or prev.get(u) == v)
                if in_tree and v in visited_so_far and u in visited_so_far:
                    if u in frontier_nodes or v in frontier_nodes:
                        ax.plot(x_vals, y_vals, color=COLORS['edge_relaxing'], linewidth=2.5, alpha=0.95, zorder=3)
                    else:
                        ax.plot(x_vals, y_vals, color=COLORS['edge_tree'], linewidth=2.0, alpha=0.9, zorder=2)
                else:
                    ax.plot(x_vals, y_vals, color=COLORS['edge_default'], linewidth=0.4, alpha=0.2, zorder=1)

        # Draw nodes
        for node in sub_G.nodes():
            if node not in pos:
                continue
            x, y = pos[node]
            if node == source:
                color = COLORS['node_source']
                size = 160
                zorder = 6
            elif node == target:
                color = COLORS['node_target']
                size = 160
                zorder = 6
            elif node in frontier_nodes:
                color = COLORS['node_frontier']
                size = 70
                zorder = 4
            elif node in visited_so_far:
                color = COLORS['node_visited']
                size = 50
                zorder = 3
            else:
                color = COLORS['node_unvisited']
                size = 20
                zorder = 2

            ax.scatter(x, y, c=color, s=size, zorder=zorder, edgecolors='#0B0E14', linewidths=0.5)

        pct = int(prog * 100)
        visited_count = len(visited_so_far)
        ax.set_title(f'{algorithm_name}  |  {dataset_name}\n'
                     f'Exploration: {pct}%  |  Settled: {visited_count}/{total_nodes} nodes',
                     color=COLORS['text'], fontsize=13, fontweight='bold')

        legend_elements = [
            mpatches.Patch(color=COLORS['node_source'], label='Source'),
            mpatches.Patch(color=COLORS['node_frontier'], label='Frontier (Active)'),
            mpatches.Patch(color=COLORS['node_visited'], label='Settled'),
            mpatches.Patch(color=COLORS['node_unvisited'], label='Undiscovered'),
            mpatches.Patch(color=COLORS['edge_relaxing'], label='Relaxing Edge'),
            mpatches.Patch(color=COLORS['edge_tree'], label='SSSP Tree Edge'),
        ]
        if target is not None:
            legend_elements.insert(1, mpatches.Patch(color=COLORS['node_target'], label='Target'))

        ax.legend(handles=legend_elements, loc='lower right',
                  facecolor=COLORS['background'], edgecolor='#1E293B',
                  labelcolor=COLORS['text'], fontsize=9)

    total_frames = NUM_STEPS + HOLD_FRAMES
    ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=200, repeat=False)

    if output_path:
        gif_path = output_path.replace('.png', '.gif') if output_path.endswith('.png') else output_path + '.gif'
        os.makedirs(os.path.dirname(gif_path), exist_ok=True)
        try:
            writer = animation.PillowWriter(fps=5)
            ani.save(gif_path, writer=writer)
            print(f"  [Visualizer] Animated GIF saved -> {gif_path}")
        except Exception as e:
            print(f"  [Visualizer] Error saving GIF: {e}")

    plt.close()


def plot_benchmark_results(results: Dict[str, Dict[str, List[float]]], output_path: Optional[str] = None) -> plt.Figure:
    """
    Plots the computational cost growth curves (time vs V and E) on a dual-axes plot.

    Time Complexity:
        O(A * N) where A is algorithms and N is datasets to plot the points.

    Space Complexity:
        O(A * N) to store axes objects for matplotlib.

    Input:
        results: Dictionary mapping algorithm names to nodes, edges, and times arrays.
        output_path: string destination to save the PNG file.

    Output:
        fig: matplotlib Figure object containing the rendered plot.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.5))
    fig.patch.set_facecolor(COLORS['background'])

    # Custom dashboard palette
    palette = ['#FF2A7A', '#00D2FF', '#FFC800', '#B026FF', '#3B82F6', '#10B981', '#F59E0B', '#EF4444']
    markers = ['o', 's', '^', 'D', '*', 'P', 'X', 'v']

    for ax in [ax1, ax2]:
        ax.set_facecolor(COLORS['panel_bg'])
        ax.tick_params(colors=COLORS['text'])
        ax.spines['bottom'].set_color('#1E293B')
        ax.spines['left'].set_color('#1E293B')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.label.set_color(COLORS['text'])
        ax.xaxis.label.set_color(COLORS['text'])
        ax.title.set_color(COLORS['text'])
        ax.grid(True, color='#1E293B', linestyle='--', alpha=0.6)

    for idx, (algo_name, data) in enumerate(results.items()):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]

        # Plot execution time vs nodes
        ax1.plot(data['nodes'], data['times'], color=color,
                 marker=marker, linewidth=2, markersize=8,
                 label=algo_name, alpha=0.9)

        # Plot execution time vs edges
        ax2.plot(data['edges'], data['times'], color=color,
                 marker=marker, linewidth=2, markersize=8,
                 label=algo_name, alpha=0.9)

    ax1.set_xlabel('Number of Nodes (V)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Execution Time (ms)', fontsize=12, fontweight='bold')
    ax1.set_title('Execution Time vs. Number of Nodes', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.legend(facecolor=COLORS['background'], edgecolor='#1E293B', labelcolor=COLORS['text'], fontsize=10)

    ax2.set_xlabel('Number of Edges (E)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Execution Time (ms)', fontsize=12, fontweight='bold')
    ax2.set_title('Execution Time vs. Number of Edges', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.legend(facecolor=COLORS['background'], edgecolor='#1E293B', labelcolor=COLORS['text'], fontsize=10)

    supt = 'SSSP Algorithm Computational Growth Curves\nCSAI 330 | Spring 2026'
    fig.suptitle(supt, color=COLORS['text'], fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=COLORS['background'])
        print(f"  [Visualizer] Benchmark curves saved -> {output_path}")
    plt.close()
    return fig


def plot_algorithm_comparison_bar(results_single: Dict[str, float], dataset_name: str,
                                   output_path: Optional[str] = None) -> None:
    """
    Plots a comparative bar chart for execution times on a single dataset.

    Time Complexity:
        O(A) where A is the number of algorithms.

    Space Complexity:
        O(A) to build chart variables.

    Input:
        results_single: Dictionary mapping algorithm names to float execution times.
        dataset_name: Name of the dataset for the title.
        output_path: Location to save the bar chart.

    Output:
        None (Saves the bar chart directly to the filesystem).
    """
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.patch.set_facecolor(COLORS['background'])
    ax.set_facecolor(COLORS['panel_bg'])

    algos = list(results_single.keys())
    times = [results_single[a] for a in algos]

    palette = ['#FF2A7A', '#00D2FF', '#FFC800', '#B026FF', '#3B82F6', '#10B981', '#F59E0B', '#EF4444']
    colors = [palette[i % len(palette)] for i in range(len(algos))]

    bars = ax.bar(range(len(algos)), times, color=colors, width=0.55, alpha=0.9, edgecolor='#0B0E14', linewidth=0.5)

    # Label execution times directly on top of the bars
    for bar, t in zip(bars, times):
        height = bar.get_height()
        label_text = f'{t:.2f} ms'
        ax.text(bar.get_x() + bar.get_width() / 2, height * 1.03,
                label_text, ha='center', va='bottom',
                color=COLORS['text'], fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels(algos, rotation=20, ha='right', color=COLORS['text'], fontsize=10, fontweight='bold')
    ax.set_ylabel('Execution Time (ms)', color=COLORS['text'], fontsize=12, fontweight='bold')
    ax.set_title(f'Algorithm Performance Comparison on {dataset_name}', color=COLORS['text'], fontsize=14, fontweight='bold')

    ax.tick_params(colors=COLORS['text'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#1E293B')
    ax.spines['left'].set_color('#1E293B')
    ax.grid(axis='y', color='#1E293B', linestyle='--', alpha=0.5)

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=COLORS['background'])
        print(f"  [Visualizer] Bar chart saved -> {output_path}")
    plt.close()
