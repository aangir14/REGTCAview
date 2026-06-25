"""
simulate.py
===========
Pure simulation functions — no Streamlit imports.
All functions operate on the NetworkX graph loaded from disk.
"""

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
        "connected_roads":      sorted(road_names) if road_names else ["Unnamed Road"],
    }
