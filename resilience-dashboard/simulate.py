"""
simulate.py
===========
Pure simulation functions — no Streamlit imports.
All functions operate on the NetworkX graph loaded from disk.

Features:
  - resilience_index         : efficiency delta after single node removal
  - get_rerouted_path        : shortest path avoiding disabled nodes
  - simulate_node_removal    : full impact report for node removal
  - get_node_info            : node attributes for popup
  - simulate_cascade         : Phase 3.4 — cascading failure with load redistribution
"""

import random
import networkx as nx


# ── Function 1 ──────────────────────────────────────────────────────────────
def resilience_index(G, node_to_remove, baseline_efficiency):
    """
    Compute the resilience index after removing a single node.

    Returns a float in [0, 1]:
        1.0  → no loss in global efficiency
        0.0  → network completely collapses
    """
    G_copy = G.copy()
    G_copy.remove_node(node_to_remove)

    components = list(nx.connected_components(G_copy))
    if not components:
        return 0.0

    largest_cc = max(components, key=len)
    G_sub      = G_copy.subgraph(largest_cc).copy()

    post_efficiency = nx.global_efficiency(G_sub)

    if baseline_efficiency == 0:
        return 1.0

    ri = post_efficiency / baseline_efficiency
    return round(ri, 4)


# ── Function 2 ──────────────────────────────────────────────────────────────
def get_rerouted_path(G, source, target, disabled_nodes=None):
    """
    Find the shortest path between source and target, avoiding disabled nodes.

    Returns:
        (path_nodes, total_length_m, coord_list, message)

        path_nodes      — list of node IDs, or None on failure
        total_length_m  — total path length in metres, or None
        coord_list      — list of (lat, lon) tuples for map rendering, or []
        message         — human-readable status string
    """
    if disabled_nodes is None:
        disabled_nodes = []

    if source == target:
        return None, None, [], "Source and target are the same node."

    G_work = G.copy()

    # Remove disabled nodes (guard against removing source/target)
    for nd in disabled_nodes:
        if nd in G_work and nd != source and nd != target:
            G_work.remove_node(nd)

    if source not in G_work:
        return None, None, [], f"Source node {source} is disabled or missing."
    if target not in G_work:
        return None, None, [], f"Target node {target} is disabled or missing."

    try:
        path_nodes = nx.shortest_path(G_work, source, target, weight="length")
    except nx.NetworkXNoPath:
        return None, None, [], (
            "No path found — nodes are disconnected due to network failure."
        )
    except nx.NodeNotFound as exc:
        return None, None, [], f"Node not found: {exc}"

    # Total length
    total_length = 0.0
    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        edge_data = G_work.get_edge_data(u, v)
        if edge_data:
            # MultiGraph: pick first key
            if isinstance(edge_data, dict) and 0 in edge_data:
                total_length += edge_data[0].get("length", 0)
            else:
                total_length += edge_data.get("length", 0)

    # Build (lat, lon) list
    coord_list = []
    for nd in path_nodes:
        ndata = G_work.nodes[nd]
        lat   = ndata.get("node_lat", ndata.get("y", 0))
        lon   = ndata.get("node_lon", ndata.get("x", 0))
        coord_list.append((lat, lon))

    return path_nodes, round(total_length, 1), coord_list, "Path found."


# ── Function 3 ──────────────────────────────────────────────────────────────
def simulate_node_removal(G, node_id, baseline_efficiency):
    """
    Full impact report when a single node is removed.

    Returns a dict with resilience metrics.
    """
    ri = resilience_index(G, node_id, baseline_efficiency)

    G_copy = G.copy()
    G_copy.remove_node(node_id)

    components      = list(nx.connected_components(G_copy))
    largest_cc_size = max(len(c) for c in components) if components else 0
    nodes_isolated  = G.number_of_nodes() - 1 - largest_cc_size   # -1 for removed node
    frag_ratio      = nodes_isolated / G.number_of_nodes()

    return {
        "resilience_index":    ri,
        "efficiency_loss_pct": round((1 - ri) * 100, 2),
        "nodes_isolated":      nodes_isolated,
        "largest_cc_size":     largest_cc_size,
        "fragmentation_ratio": round(frag_ratio, 4),
    }


# ── Function 4 ──────────────────────────────────────────────────────────────
def get_node_info(G, node_id, bc_scores):
    """
    Return a formatted dict of attributes for a given node.
    """
    if node_id not in G:
        return {"error": f"Node {node_id} not in graph."}

    data = G.nodes[node_id]

    lat = data.get("node_lat", data.get("y", 0))
    lon = data.get("node_lon", data.get("x", 0))

    # Collect names of connected roads
    road_names = set()
    for _, _, edata in G.edges(node_id, data=True):
        name = edata.get("name", "Unnamed Road")
        if isinstance(name, list):
            road_names.update(name)
        elif name:
            road_names.add(name)

    return {
        "node_id":              node_id,
        "lat":                  round(lat, 6),
        "lon":                  round(lon, 6),
        "degree":               data.get("degree", G.degree(node_id)),
        "betweenness_centrality": round(bc_scores.get(node_id, 0), 6),
        "closeness_centrality": round(data.get("closeness_centrality", 0), 6),
        "degree_centrality":    round(data.get("degree_centrality", 0), 6),
        "criticality_score":    round(data.get("criticality_score", 0), 6),
        "pagerank":             round(data.get("pagerank", 0), 8),
        "clustering":           round(data.get("clustering", 0), 6),
        "connected_roads":      sorted(road_names) if road_names else ["Unnamed Road"],
    }


# ── Function 5 (Phase 3.4) ──────────────────────────────────────────────────
def simulate_cascade(G, initial_failed_nodes, baseline_efficiency, sample_size=150, overload_threshold=1.5, max_steps=20):
    """
    Cascading failure simulation using a Traffic Gravity Model.
    """
    G_work = G.copy()

    # Initialise current_load and capacity to 0
    for u, v, key in G_work.edges(keys=True):
        G_work[u][v][key]["current_load"] = 0.0

    total_failed_nodes = []
    total_failed_edges = []
    steps = []

    # ── 1. Create a FIXED SAMPLE for stable load calculation ──────────────
    all_nodes = list(G_work.nodes())
    k_samp = min(sample_size, len(all_nodes))
    fixed_sample = random.sample(all_nodes, k_samp)
    fixed_sample_set = set(fixed_sample)

    # Pre-fetch PageRank values for the Gravity Model
    # Min bound of 1e-6 to prevent zero-gravity
    pr = {n: max(1e-6, G_work.nodes[n].get("pagerank", 1e-6)) for n in fixed_sample}

    # ── Helper: estimate load with Gravity Model ──────────────────────────
    def _estimate_loads(graph):
        for u, v, key in graph.edges(keys=True):
            graph[u][v][key]["current_load"] = 0.0

        for src in fixed_sample:
            # Dijkstra from src
            lengths, paths = nx.single_source_dijkstra(
                graph, src, weight="travel_time", cutoff=None
            )
            for tgt in fixed_sample_set:
                if tgt == src:
                    continue
                path = paths.get(tgt)
                if not path or len(path) < 2:
                    continue
                
                # Gravity weight: PageRank(src) * PageRank(tgt)
                gravity = pr[src] * pr[tgt]
                # Scale up to make the numbers human readable (e.g. 10,000 multiplier)
                load_val = gravity * 10000000.0 

                for a, b in zip(path[:-1], path[1:]):
                    if graph.has_edge(a, b):
                        key = next(iter(graph[a][b]))
                        graph[a][b][key]["current_load"] += load_val

    # ── 2. Calculate Baseline Load & Dynamic Capacity ─────────────────────
    _estimate_loads(G_work)
    
    # Calculate average baseline load to set a floor capacity
    all_loads = [G_work[u][v][k]["current_load"] for u, v, k in G_work.edges(keys=True)]
    mean_load = sum(all_loads) / max(1, len(all_loads))
    
    for u, v, key in G_work.edges(keys=True):
        baseline_load = G_work[u][v][key]["current_load"]
        # Capacity is the max of the actual baseline load and half the network mean.
        # This stops quiet residential streets from failing instantly if 1 car reroutes there.
        G_work[u][v][key]["capacity"] = max(baseline_load, mean_load * 0.5)

    # ── Helper: identify overloaded edges ─────────────────────────────────
    def _find_overloaded(graph, threshold):
        overloaded = []
        for u, v, key, edata in graph.edges(keys=True, data=True):
            cap  = edata.get("capacity", 1.0)
            load = edata.get("current_load", 0.0)
            if cap > 0 and load > threshold * cap:
                overloaded.append((u, v, key, load, cap))
        return overloaded

    # ── Helper: efficiency on sampled subgraph ────────────────────────────
    def _sample_efficiency(graph):
        nodes = list(graph.nodes())
        if not nodes: return 0.0
        k = min(500, len(nodes))
        samp = random.sample(nodes, k)
        G_samp = graph.subgraph(samp).copy()
        if not nx.is_connected(G_samp):
            lcc = max(nx.connected_components(G_samp), key=len)
            G_samp = G_samp.subgraph(lcc).copy()
        return nx.global_efficiency(G_samp)

    # ── 3. Step 0: Remove initial failed nodes ────────────────────────────
    newly_failed_nodes = []
    for nid in initial_failed_nodes:
        if nid in G_work.nodes():
            G_work.remove_node(nid)
            newly_failed_nodes.append(nid)
            total_failed_nodes.append(nid)

    # Re-estimate loads after initial failure
    _estimate_loads(G_work)

    # Compute efficiency
    components = list(nx.connected_components(G_work))
    largest_cc = max(components, key=len) if components else set()
    G_lcc      = G_work.subgraph(largest_cc).copy() if largest_cc else G_work.copy()
    eff        = _sample_efficiency(G_lcc)
    ri         = round(eff / baseline_efficiency, 4) if baseline_efficiency else 1.0
    ni         = G.number_of_nodes() - len(total_failed_nodes) - len(largest_cc)

    overloaded_info = []
    for u, v, key, load, cap in _find_overloaded(G_work, overload_threshold * 0.8):
        overloaded_info.append([int(u), int(v), round(load, 1), cap])

    steps.append({
        "step":                0,
        "newly_failed_nodes":  [int(n) for n in newly_failed_nodes],
        "newly_failed_edges":  [],
        "total_failed_nodes":  [int(n) for n in total_failed_nodes],
        "total_failed_edges":  [list(e) for e in total_failed_edges],
        "efficiency":          round(eff, 4),
        "resilience_index":    ri,
        "fragmentation_ratio": round(max(0, ni) / G.number_of_nodes(), 4),
        "largest_cc_size":     len(largest_cc),
        "nodes_isolated":      max(0, ni),
        "overloaded_edges":    overloaded_info,
    })

    cascade_stopped = False

    # ── 4. Cascade loop ───────────────────────────────────────────────────
    for step in range(1, max_steps + 1):
        overloaded = _find_overloaded(G_work, overload_threshold)
        if not overloaded:
            cascade_stopped = True
            break

        newly_failed_edges_this_step = []
        nodes_to_fail_this_step = set()

        for u, v, key, load, cap in overloaded:
            if G_work.has_edge(u, v, key):
                G_work.remove_edge(u, v, key)
                newly_failed_edges_this_step.append([int(u), int(v)])
                total_failed_edges.append((int(u), int(v)))

        # Fail isolated nodes
        isolated = [n for n in list(G_work.nodes()) if G_work.degree(n) == 0]
        for nid in isolated:
            G_work.remove_node(nid)
            nodes_to_fail_this_step.add(nid)
            total_failed_nodes.append(nid)

        _estimate_loads(G_work)

        components = list(nx.connected_components(G_work))
        largest_cc = max(components, key=len) if components else set()
        G_lcc      = G_work.subgraph(largest_cc).copy() if largest_cc else G_work.copy()
        eff        = _sample_efficiency(G_lcc)
        ri         = round(eff / baseline_efficiency, 4) if baseline_efficiency else 1.0
        ni         = (G.number_of_nodes() - len(total_failed_nodes) - len(largest_cc))

        overloaded_info = []
        for u2, v2, key2, load2, cap2 in _find_overloaded(G_work, overload_threshold * 0.8):
            overloaded_info.append([int(u2), int(v2), round(load2, 1), cap2])

        steps.append({
            "step":                step,
            "newly_failed_nodes":  [int(n) for n in nodes_to_fail_this_step],
            "newly_failed_edges":  newly_failed_edges_this_step,
            "total_failed_nodes":  [int(n) for n in total_failed_nodes],
            "total_failed_edges":  [list(e) for e in total_failed_edges],
            "efficiency":          round(eff, 4),
            "resilience_index":    ri,
            "fragmentation_ratio": round(max(0, ni) / G.number_of_nodes(), 4),
            "largest_cc_size":     len(largest_cc),
            "nodes_isolated":      max(0, ni),
            "overloaded_edges":    overloaded_info,
        })

        # Stop if network has fully collapsed
        if len(largest_cc) < 5:
            cascade_stopped = True
            break

    final_step = steps[-1]
    return {
        "steps":                steps,
        "total_steps":          len(steps),
        "final_efficiency":     final_step["efficiency"],
        "final_resilience_index": final_step["resilience_index"],
        "cascade_stopped":      cascade_stopped,
        "total_nodes_failed":   len(total_failed_nodes),
        "total_edges_failed":   len(total_failed_edges),
    }
