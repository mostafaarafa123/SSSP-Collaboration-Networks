# Shortest Paths in Collaboration Networks

> **CSAI 330 -- Design and Analysis of Algorithms (Spring 2026)**  
> New Giza University | Dr. Muhammad Rushdi  
> Final Mini-Project: Construction and Visualization of SSSP in Graphs

---

## Network Category: Collaboration Networks

Collaboration networks model co-authorship relationships in academic research. Nodes represent researchers and edges connect pairs of researchers who have co-authored at least one paper together. Edge weights indicate collaboration strength (number of joint publications). Finding shortest paths in these networks reveals hidden connections between researchers across different fields and institutions.

### Why Collaboration Networks?
- **Rich real-world structure**: Co-authorship networks exhibit small-world properties, power-law degree distributions, and dense clustering
- **Diverse sizes**: From small departmental networks (~36 nodes) to massive DBLP co-authorship graphs (~317K nodes)
- **Practical applications**: Measuring academic influence, finding potential collaborators, tracking knowledge diffusion

---

## Selected Datasets

| Dataset | Nodes | Edges | Description | Size |
|---------|-------|-------|-------------|------|
| `ca-CSphd` | 36 | 171 | CS PhD Co-authorship | Tiny |
| `ca-netscience` | 379 | 914 | Network Science Co-authorship | Small |
| `ca-GrQc` | 4,158 | 13,428 | General Relativity (arXiv) | Medium |
| `ca-HepTh` | 8,638 | 24,827 | High Energy Physics Theory (arXiv) | Medium-Large |
| `ca-dblp-2012` | 317,080 | 1,049,866 | DBLP Computer Science Co-authorship | Large |

All datasets are available at [Network Repository](https://networkrepository.com/).

---

## 📂 Project Structure

```text
CSAI330_Final_Project/
├── algorithms/
│   ├── queues.py                # Specialized priority queue implementations
│   └── sssp_algorithms.py       # Core SSSP algorithm logic
├── benchmarks/
│   └── benchmark.py             # Timing and execution benchmarks
├── data/
│   └── data_loader.py           # MTX dataset parsing and NetworkX conversion
├── visualization/
│   └── visualizer.py            # Matplotlib animations and graph plotting
├── outputs/                     # Generated results (PNGs, GIFs, CSVs)
│   ├── benchmarks/
│   └── visualizations/
├── main.py                      # Main entry point to run the pipeline
├── comparisons.ipynb            # Jupyter Notebook with in-depth analysis
├── Algorithm_Practical_Recap.ipynb
├── CSAI330_Neat_Results.csv     # Clean benchmark results
├── requirements.txt
└── README.md
```

---

## ⚙️ Implemented Algorithms

We implement one algorithm from each of the 6 required categories:

### 1. Dijkstra Family -- Binary Heap Dijkstra
Standard Dijkstra using a min-heap priority queue.  
- **Complexity**: O((V + E) log V)  
- **Best for**: Sparse graphs with non-negative weights  
- Also implemented: D-ary Heap variant, Dial's Algorithm (bucket queue), Radix Heap

### 2. Heuristic-Guided -- A\* Search with ALT Landmarks
Extends Dijkstra with an admissible heuristic h(n) using ALT (A\*, Landmarks, Triangle inequality) preprocessing. Selects k landmarks via farthest-point sampling and uses triangle inequality lower bounds.  
- **Complexity**: O(E log V) with good heuristic  
- **Best for**: Point-to-point queries

### 3. Bidirectional -- Bidirectional Dijkstra
Simultaneously expands from source AND target, meeting in the middle. Drastically reduces explored nodes for point-to-point queries.  
- **Complexity**: ~O((V/2 + E/2) log V) in practice  
- **Best for**: Point-to-point shortest path with known target

### 4. Structured Graphs -- Grid Graph Dijkstra
Dijkstra optimized for grid topology (rows x cols), exploiting the 4-connectivity structure.  
- **Complexity**: O(V log V) where V = rows x cols  
- **Best for**: Grid-based routing in structured layouts

### 5. Preprocessing-Based -- Contraction Hierarchies (simplified)
Assigns importance ranks to nodes (by degree), contracts low-rank nodes with shortcut insertion, builds an upward-only graph, and runs Dijkstra on it with a downward sweep for full SSSP.  
- **Complexity**: O(V log V) query after preprocessing  
- **Best for**: Repeated queries on fixed networks

### 6. Approximate / Accelerated -- Distance Oracle
A Thorup-Zwick style oracle: builds landmark hierarchies offline using high-degree landmarks and answers queries with approximate distances.  
- **Complexity**: O(k) query, O(k * n^(1+1/k)) preprocessing  
- **Best for**: Massive graphs where exact answers aren't critical

---

## Custom Priority Queues

| Queue | Description |
|-------|-------------|
| D-ary Heap | D-ary heap with true decrease-key support |
| Circular Bucket Queue | Dial's circular bucket queue for integer SSSP |
| Monotone Radix Heap | Radix heap for monotone integer priority queues |

---

## Visualizations

Each image shows the SSSP tree growing from 0% -> 25% -> 50% -> 75% -> 100%.

| Dataset | Dijkstra | Dial | A\* | Bidirectional | CH | Oracle |
|---------|----------|------|-----|---------------|----|--------|
| netscience | [PNG](outputs/visualizations/netscience_dijkstra.png) | [PNG](outputs/visualizations/netscience_dial.png) | [PNG](outputs/visualizations/netscience_astar.png) | [PNG](outputs/visualizations/netscience_bidir.png) | [PNG](outputs/visualizations/netscience_ch.png) | [PNG](outputs/visualizations/netscience_oracle.png) |
| grid_graph | [PNG](outputs/visualizations/grid_graph_dijkstra.png) | [PNG](outputs/visualizations/grid_graph_dial.png) | [PNG](outputs/visualizations/grid_graph_astar.png) | [PNG](outputs/visualizations/grid_graph_bidir.png) | [PNG](outputs/visualizations/grid_graph_ch.png) | [PNG](outputs/visualizations/grid_graph_oracle.png) |

Animated GIFs for each algorithm are also available in `outputs/visualizations/`.

**Color legend:**
- Yellow = Source node  
- Cyan = Visited node  
- Dark = Unvisited node  
- Cyan lines = SSSP tree edges  
- Green = Target node (for A\* and Bidirectional)

---

## Benchmark Results

Growth curves (execution time vs. V and E) and per-dataset comparisons are in `outputs/benchmarks/`.

**Key findings:**
- **Bidirectional Dijkstra** is fastest for point-to-point (~10x over standard Dijkstra)
- **A\*** matches Dijkstra quality with less exploration when heuristics are available
- **Dial's Algorithm** is slowest in our Python implementation due to bucket overhead at large edge weights
- **Contraction Hierarchies** shows clear preprocessing benefit at scale

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run everything (visualizations + benchmarks)
python main.py
```

**Outputs generated in** `outputs/`:
```
outputs/
  visualizations/       # SSSP construction frames per algorithm (PNG + GIF)
  benchmarks/           # Growth curves + comparison bar charts
  results_summary.csv   # All timing results
```

---

## Project Structure

```
all_project_files/
  algorithms/
    __init__.py
    sssp_algorithms.py       # All 6 SSSP algorithm implementations
    queues.py                # Custom priority queues (D-ary, Circular, Radix)
  data/
    __init__.py
    data_loader.py           # MTX dataset loader + auto-downloader
  visualization/
    __init__.py
    visualizer.py            # Matplotlib-based SSSP visualizer (PNG + GIF)
  benchmarks/
    __init__.py
    benchmark.py             # Timing + growth curve analysis
  outputs/                   # Generated figures and CSV
  main.py                    # Master runner
  requirements.txt
  README.md
```

---

## References

1. Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik*, 1(1), 269-271.
2. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100-107.
3. Goldberg, A. V., & Harrelson, C. (2005). Computing the shortest path: A* search meets graph theory. *SODA 2005*.
4. Geisberger, R., et al. (2008). Contraction hierarchies: Faster and simpler hierarchical routing in road networks. *WEA 2008*.
5. Thorup, M., & Zwick, U. (2005). Approximate distance oracles. *Journal of the ACM*, 52(1), 1-24.
6. Network Repository: https://networkrepository.com/

---

*CSAI 330 -- Spring 2026 | New Giza University*
