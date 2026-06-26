"""
SSSP Algorithms for Collaboration Networks.
Operating natively on NetworkX Graph objects.
Follows the clean-code naming, commenting, and docstring style of the Algorithm Practical Recap.
"""

import heapq
import math
import itertools
import random
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional, Set, Any

from algorithms.queues import DaryHeap, CircularQueue, RadixHeap

# =============================================================================
# 1. DIJKSTRA FAMILY
# =============================================================================

tiebreaker = itertools.count()

def dijkstra_binary_heap(G, source):
    """
    Dijkstra SSSP using standard Binary Heap (heapq).

    Time Complexity:
        O((V + E) log V) - standard runtime for binary heap SSSP.

    Space Complexity:
        O(V) - for tracking distances, predecessors, and heap nodes.

    Input:
        G: NetworkX Graph object.
        source: starting node.

    Output:
        dist: dictionary mapping each node to its shortest distance from source.
        prev: dictionary mapping each node to its parent in the SSSP tree.
        visited_order: list of nodes in the order they were settled.
    """
    # Initialize distance and predecessor dictionaries
    dist = {node: math.inf for node in G}
    dist[source] = 0.0
    prev = {node: None for node in G}
    visited_order = []
    
    # Priority queue stores (distance, node_id) tuples
    heap = [(0.0, next(tiebreaker), source)]
    settled = set()
    
    while heap:
        d, _, u = heapq.heappop(heap)
        
        # Skip if the node has already been settled
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)
        
        # Relax edges of the settled node
        for v in G[u]:
            weight = G[u][v].get('weight', 1.0)
            if dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight
                prev[v] = u
                heapq.heappush(heap, (dist[v], next(tiebreaker), v))
                
    return dist, prev, visited_order


def dijkstra_dary_heap(G, source, cost=4):
    """
    Dijkstra SSSP using custom D-ary Heap.

    Time Complexity:
        O(V * d * log_d V + E * log_d V) - optimizes decrease-key operations when E is large.

    Space Complexity:
        O(V) - auxiliary memory for the D-ary heap and shortest-path trees.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        d: branching factor of the D-ary heap (default is 4).

    Output:
        dist: dictionary mapping each node to its shortest distance from source.
        prev: dictionary mapping each node to its parent in the SSSP tree.
        visited_order: list of nodes in the order they were settled.
    """
    # Initialize distance and predecessor dictionaries
    dist = {node: math.inf for node in G}
    dist[source] = 0.0
    prev = {node: None for node in G}
    visited_order = []
    
    # Custom D-ary priority queue
    heap = DaryHeap(d=cost)
    heap.push(0.0, source)
    settled = set()
    
    while heap:
        item = heap.pop()
        if not item:
            break
        cost, u = item
        
        # Skip if the node has already been settled
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)
        
        # Relax edges and update D-ary heap
        for v in G[u]:
            weight = G[u][v].get('weight', 1.0)
            if dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight
                prev[v] = u
                heap.push(dist[v], v)
                
    return dist, prev, visited_order


def dial_algorithm(G, source, max_weight=None):
    """
    Dial's SSSP using custom CircularQueue (bucket queue).

    Time Complexity:
        O(V + E + W * V) theoretically, but O(E + C) amortized with buckets, where C is max_weight.

    Space Complexity:
        O(V + C) - allocating bucket circular array of size C.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        max_weight: maximum integer edge weight in the graph.

    Output:
        dist: dictionary mapping each node to its shortest distance from source.
        prev: dictionary mapping each node to its parent in the SSSP tree.
        visited_order: list of nodes in the order they were settled.
    """
    # Initialize distance and predecessor dictionaries
    dist = {node: math.inf for node in G}
    dist[source] = 0.0
    prev = {node: None for node in G}
    visited_order = []
    
    # Determine max edge weight automatically if not provided
    if max_weight is None:
        max_w = 1.0
        for u, v, data in G.edges(data=True):
            max_w = max(max_w, data.get('weight', 1.0))
        max_weight = int(max_w)
        
    # Circular bucket queue size
    C = int(max_weight) + 1
    q = CircularQueue(C)
    q.store(source, 0.0)
    settled = set()
    
    while q:
        u = q.next()
        if u is None:
            break
        
        # Skip if the node has already been settled
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)
        
        # Relax edges and store in circular bucket queue
        for v in G[u]:
            weight = G[u][v].get('weight', 1.0)
            if dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight
                prev[v] = u
                q.store(v, dist[v])
                
    return dist, prev, visited_order


def dijkstra_radix_heap(G, source):
    """
    Dijkstra SSSP using custom Monotone Radix Heap.

    Time Complexity:
        O(E + V log C) amortized, where C is the maximum edge weight.

    Space Complexity:
        O(V + log(V*C)) - bounded by buckets and node references.

    Input:
        G: NetworkX Graph object.
        source: starting node.

    Output:
        dist: dictionary mapping each node to its shortest distance from source.
        prev: dictionary mapping each node to its parent in the SSSP tree.
        visited_order: list of nodes in the order they were settled.
    """
    # Initialize distance and predecessor dictionaries
    dist = {node: math.inf for node in G}
    dist[source] = 0.0
    prev = {node: None for node in G}
    visited_order = []
    
    # Estimate max possible distance to size radix buckets
    max_w = 1.0
    for u, v, data in G.edges(data=True):
        max_w = max(max_w, data.get('weight', 1.0))
    max_val = int(max_w) * G.number_of_nodes()
    
    q = RadixHeap(max_val)
    q.store(source, 0)
    settled = set()
    
    while q:
        item = q.next()
        if item is None:
            break
        d, u = item
        
        # Skip if the node has already been settled
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)
        
        # Relax edges and store in radix heap
        for v in G[u]:
            weight = G[u][v].get('weight', 1.0)
            if dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight
                prev[v] = u
                q.store(v, int(dist[v]))
                
    return dist, prev, visited_order


# =============================================================================
# 2. HEURISTIC-GUIDED ALGORITHMS (A* and ALT)
# =============================================================================

def astar(G, source, target, heuristic=None):
    """
    A* Algorithm with an admissible heuristic.

    Time Complexity:
        O((V + E) log V) theoretically, but effectively much faster (often near O(E')) due to heuristic pruning.

    Space Complexity:
        O(V) - for priority queue, distances, and path reconstruction mapping.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        target: destination node.
        heuristic: dictionary mapping nodes to estimated distance to target.

    Output:
        dist: dictionary mapping each node to its shortest distance from source.
        prev: dictionary mapping each node to its parent in the SSSP tree.
        visited_order: list of nodes in the order they were settled.
    """
    # Use zero heuristic if none provided
    if heuristic is None:
        heuristic = {node: 0.0 for node in G}
        
    dist = {node: math.inf for node in G}
    dist[source] = 0.0
    prev = {node: None for node in G}
    visited_order = []
    
    # Priority queue stores (f_score, g_score, node) tuples
    heap = [(heuristic.get(source, 0.0), next(tiebreaker), 0.0, source)]
    settled = set()
    
    while heap:
        _, _, g, u = heapq.heappop(heap)
        
        # Skip if the node has already been settled
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)
        
        # Terminate early if target is reached
        if u == target:
            break
            
        # Relax edges and update f_scores
        for v in G[u]:
            weight = G[u][v].get('weight', 1.0)
            new_g = g + weight
            if new_g < dist[v]:
                dist[v] = new_g
                prev[v] = u
                f_score = new_g + heuristic.get(v, 0.0)
                heapq.heappush(heap, (f_score, next(tiebreaker), new_g, v))
                
    return dist, prev, visited_order


def preprocess_alt(G, k=4, seed=42):
    """
    Precompute SSSP distances from k landmarks using farthest-point sampling.

    Input:
        G: NetworkX Graph object.
        k: number of landmarks to select.
        seed: random seed for initial landmark selection.

    Output:
        landmarks: list of selected landmark node IDs.
        landmark_dists: dictionary of landmark -> node -> exact distance.
    """
    # Select the first landmark randomly
    rng = random.Random(seed)
    nodes = list(G.nodes())
    if not nodes:
        return [], {}
        
    landmarks = [rng.choice(nodes)]
    
    # Dijkstra SSSP to find exact distances from a landmark
    def get_dijkstra_dists(src):
        dists = {node: math.inf for node in G}
        dists[src] = 0.0
        heap = [(0.0, next(tiebreaker), src)]
        settled = set()
        while heap:
            d, _, u = heapq.heappop(heap)
            if u in settled:
                continue
            settled.add(u)
            for v in G[u]:
                w = G[u][v].get('weight', 1.0)
                if dists[u] + w < dists[v]:
                    dists[v] = dists[u] + w
                    heapq.heappush(heap, (dists[v], next(tiebreaker), v))
        return dists

    # Compute distances for the first landmark
    landmark_dists = {landmarks[0]: get_dijkstra_dists(landmarks[0])}
    
    # Choose the next landmark that is farthest from existing landmarks
    for _ in range(k - 1):
        best_lm = None
        best_d = -1.0
        for node in nodes:
            min_d = min(landmark_dists[lm].get(node, math.inf) for lm in landmarks)
            if min_d > best_d and min_d != math.inf:
                best_d = min_d
                best_lm = node
        if best_lm is None:
            break
        landmarks.append(best_lm)
        landmark_dists[best_lm] = get_dijkstra_dists(best_lm)
        
    return landmarks, landmark_dists


# =============================================================================
# 3. BIDIRECTIONAL ALGORITHMS
# =============================================================================

def bidirectional_dijkstra(G, reverse_graph, source, target):
    """
    Bidirectional Dijkstra SSSP query from source to target.

    Time Complexity:
        O((V + E) log V) in worst-case, but effectively ~O(sqrt(V) log V) on average due to search space halving.

    Space Complexity:
        O(V) - holding two distinct priority queues and distance trackers.

    Input:
        G: NetworkX Graph object.
        reverse_graph: unused parameter, since G is undirected.
        source: starting node.
        target: destination node.

    Output:
        mu: shortest path distance between source and target.
        prevs: dictionary {'forward': prev_f, 'backward': prev_b} of parent pointers.
        visited_order: list of steps taken in forward ('F', u) or backward ('B', u) directions.
    """
    # Forward and backward searches initialization
    dist_f = {source: 0.0}
    dist_b = {target: 0.0}
    prev_f = {source: None}
    prev_b = {target: None}
    visited_order = []
    
    heap_f = [(0.0, next(tiebreaker), source)]
    heap_b = [(0.0, next(tiebreaker), target)]
    
    settled_f = set()
    settled_b = set()
    
    mu = math.inf
    
    # Alternate forward and backward expansion steps
    while heap_f or heap_b:
        # Forward expansion step
        if heap_f:
            df, _, u = heapq.heappop(heap_f)
            if u not in settled_f:
                settled_f.add(u)
                visited_order.append(('F', u))
                
                if u in settled_b:
                    mu = min(mu, dist_f[u] + dist_b[u])
                    
                for v in G[u]:
                    weight = G[u][v].get('weight', 1.0)
                    nd = df + weight
                    if nd < dist_f.get(v, math.inf):
                        dist_f[v] = nd
                        prev_f[v] = u
                        heapq.heappush(heap_f, (nd, next(tiebreaker), v))
                        
                    if v in settled_b:
                        mu = min(mu, nd + dist_b[v])
                        
        # Backward expansion step
        if heap_b:
            db, _, u = heapq.heappop(heap_b)
            if u not in settled_b:
                settled_b.add(u)
                visited_order.append(('B', u))
                
                if u in settled_f:
                    mu = min(mu, dist_f[u] + dist_b[u])
                    
                for v in G[u]:
                    weight = G[u][v].get('weight', 1.0)
                    nd = db + weight
                    if nd < dist_b.get(v, math.inf):
                        dist_b[v] = nd
                        prev_b[v] = u
                        heapq.heappush(heap_b, (nd, next(tiebreaker), v))
                        
                    if v in settled_f:
                        mu = min(mu, dist_f[v] + nd)
                        
        # Termination check
        top_f = heap_f[0][0] if heap_f else math.inf
        top_b = heap_b[0][0] if heap_b else math.inf
        if top_f + top_b >= mu:
            break
            
    # Scan mutually settled nodes to refine best distance
    for v in settled_f & settled_b:
        cand = dist_f[v] + dist_b[v]
        if cand < mu:
            mu = cand
            
    return mu, {'forward': prev_f, 'backward': prev_b}, visited_order


# =============================================================================
# 5. PREPROCESSING-BASED (Contraction Hierarchies)
# =============================================================================

def preprocess_ch(G):
    """
    Contract nodes by ascending degree order and insert shortcuts.

    Input:
        G: NetworkX Graph object.

    Output:
        rank: dictionary mapping node IDs to contraction importance ranks.
        upward_adj: dictionary mapping node to neighbors with higher rank.
    """
    # Order nodes by degree importance
    nodes = sorted(G.nodes(), key=lambda n: G.degree(n))
    rank = {n: i for i, n in enumerate(nodes)}
    
    # Local copies of adjacencies that we modify during contraction
    adj = {u: {v: G[u][v].get('weight', 1.0) for v in G[u]} for u in G}
    
    contracted = set()
    shortcuts = {}
    
    # Witness search helper
    def witness_search(src, skip_node, max_dist):
        dists = {src: 0.0}
        heap = [(0.0, next(tiebreaker), src)]
        while heap:
            d, _, u = heapq.heappop(heap)
            if d > dists.get(u, math.inf):
                continue
            if d > max_dist or len(dists) > 30:
                break
            for v, w in adj[u].items():
                if v == skip_node or v in contracted:
                    continue
                nd = d + w
                if nd < dists.get(v, math.inf):
                    dists[v] = nd
                    heapq.heappush(heap, (nd, next(tiebreaker), v))
        return dists

    # Contract nodes and add shortcuts
    for v in nodes:
        contracted.add(v)
        higher_neighbors = [u for u in adj[v] if u not in contracted and rank[u] > rank[v]]
        
        for a in higher_neighbors:
            for b in higher_neighbors:
                if a == b:
                    continue
                d_avb = adj[v][a] + adj[v][b]
                wit = witness_search(a, skip_node=v, max_dist=d_avb)
                if wit.get(b, math.inf) > d_avb:
                    shortcuts[(a, b)] = d_avb
                    shortcuts[(b, a)] = d_avb
                    adj[a][b] = min(adj[a].get(b, math.inf), d_avb)
                    adj[b][a] = min(adj[b].get(a, math.inf), d_avb)

    # Build upward adjacency graph
    upward_adj = {u: {} for u in G}
    for u in G:
        for v in G[u]:
            w = G[u][v].get('weight', 1.0)
            if rank[v] > rank[u]:
                upward_adj[u][v] = min(upward_adj[u].get(v, math.inf), w)
                
    for (u, v), w in shortcuts.items():
        if rank[v] > rank[u]:
            upward_adj[u][v] = min(upward_adj[u].get(v, math.inf), w)
            
    return rank, upward_adj


def contraction_hierarchies_simplified(G, source, precomputed_ch=None):
    """
    Simplified CH query using upward search followed by downward sweep.

    Time Complexity:
        O((V' + E') log V') where V', E' are the number of nodes/shortcuts visited in the upward graph.

    Space Complexity:
        O(V) - storing rank, upward adjacency, and SSSP result maps.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        precomputed_ch: (rank, upward_adj) tuple.

    Output:
        dist: dictionary mapping each node to its shortest distance from source.
        prev: dictionary mapping each node to its parent in the SSSP tree.
        visited_order: list of nodes in the order they were settled in upward pass.
    """
    if precomputed_ch is None:
        rank, upward_adj = preprocess_ch(G)
    else:
        rank, upward_adj = precomputed_ch
        
    # 1. Forward search on the upward graph
    dist = {node: math.inf for node in G}
    dist[source] = 0.0
    prev = {node: None for node in G}
    visited_order = []
    
    heap = [(0.0, next(tiebreaker), source)]
    settled = set()
    
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)
        
        for v, w in upward_adj.get(u, {}).items():
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                heapq.heappush(heap, (dist[v], next(tiebreaker), v))
                
    # 2. Downward sweep to propagate distances to lower-ranked nodes
    nodes_descending = sorted(G.nodes(), key=lambda n: rank[n], reverse=True)
    
    # Build downward adjacency list
    downward_adj = defaultdict(list)
    for v in G:
        for u, w in upward_adj.get(v, {}).items():
            downward_adj[u].append((v, w))
            
    for u in nodes_descending:
        if dist[u] == math.inf:
            continue
        for v, w in downward_adj[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                
    return dist, prev, visited_order


# =============================================================================
# 6. APPROXIMATE / ACCELERATED (Distance Oracle)
# =============================================================================

class DistanceOracle:
    """
    Landmark-based 3-Approximate Distance Oracle.
    Precomputes SSSP from k high-degree landmarks.
    """
    def __init__(self, G, k=5):
        # Choose landmarks with highest degree
        self.landmarks = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:k]
        self.landmark_dists = {}
        for lm in self.landmarks:
            d, _, _ = dijkstra_binary_heap(G, lm)
            self.landmark_dists[lm] = d
            
    def get_dist(self, u, v):
        # 3-approximate distance: min_L (d(u, L) + d(L, v))
        best = math.inf
        for lm in self.landmarks:
            du = self.landmark_dists[lm].get(u, math.inf)
            dv = self.landmark_dists[lm].get(v, math.inf)
            if du != math.inf and dv != math.inf:
                best = min(best, du + dv)
        return best


def distance_oracle(G, source, precomputed_oracle=None):
    """
    SSSP using Landmark Distance Oracle approximation.

    Time Complexity:
        O(V * k) during query time, where k is the number of precomputed landmarks.

    Space Complexity:
        O(V) - purely for returning distance arrays and path maps.

    Input:
        G: NetworkX Graph object.
        source: starting node.
        precomputed_oracle: DistanceOracle object if cached.

    Output:
        dist: dictionary mapping each node to its approximate distance from source.
        prev: dictionary mapping each node to its reconstructed parent in the SSSP tree.
        visited_order: list containing the source node.
    """
    if precomputed_oracle is None:
        oracle = DistanceOracle(G, k=min(5, G.number_of_nodes()))
    else:
        oracle = precomputed_oracle
        
    dist = {}
    prev = {}
    
    # Compute approximate distances using landmark distance oracle
    for node in G:
        d = oracle.get_dist(source, node)
        dist[node] = d if d != math.inf else math.inf
    dist[source] = 0.0
    
    # Simulate an exploration wave for visualization
    visited_order = sorted([n for n in dist if dist[n] != math.inf], key=lambda x: dist[x])
    # Greedily reconstruct parent paths
    for node in G:
        if node == source:
            prev[node] = None
            continue
        best_p = None
        min_g = math.inf
        for nbr in G[node]:
            w = G[node][nbr].get('weight', 1.0)
            if dist[nbr] + w < min_g:
                min_g = dist[nbr] + w
                best_p = nbr
        prev[node] = best_p
        
    return dist, prev, visited_order


# =============================================================================
# UTILITIES
# =============================================================================

def build_reverse_graph(G):
    """
    Identity function since G is undirected.

    Input:
        G: NetworkX Graph object.

    Output:
        G: NetworkX Graph object.
    """
    return G


def reconstruct_path(prev, source, target):
    """
    Reconstruct path from source to target using parent map.

    Input:
        prev: dictionary mapping nodes to parents.
        source: starting node.
        target: destination node.

    Output:
        path: list of nodes from source to target.
    """
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        curr = prev.get(curr)
        if curr == source:
            path.append(source)
            break
    return path[::-1]
