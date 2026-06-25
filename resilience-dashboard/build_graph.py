"""
build_graph.py
==============
Run this once before launching the dashboard.
Pulls the Bengaluru road network from OpenStreetMap, simplifies topology,
computes centrality metrics, and saves everything to disk.

Usage:
    python build_graph.py
"""

import os
import pickle
import warnings
import numpy as np
import networkx as nx
import osmnx as ox
import pandas as pd

warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────
CENTER_POINT = (12.9716, 77.5946)   # Majestic / KSR area, central Bengaluru
DIST_METERS  = 15000                  # 15 km radius
DATA_DIR     = "data"

CUSTOM_FILTER = (
    '["highway"~"motorway|trunk|primary|secondary|tertiary|'
    'motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"]'
)

SPEED_MAP = {
    "motorway":     80,
    "trunk":        65,
    "primary":      50,
    "secondary":    40,
    "tertiary":     35,
    "residential":  25,
    "living_street":15,
    "unclassified": 30,
    "service":      20,
}
DEFAULT_SPEED = 30  # km/h

# Highway tier classification for LOD rendering
# Tier 1 = major arterials, Tier 2 = connectors, Tier 3 = local
HIGHWAY_TIER_MAP = {
    "motorway": 1, "motorway_link": 1,
    "trunk": 1, "trunk_link": 1,
    "primary": 1, "primary_link": 1,
    "secondary": 2, "secondary_link": 2,
    "tertiary": 2, "tertiary_link": 2,
    "residential": 3, "living_street": 3,
    "service": 3, "unclassified": 3, "road": 3,
}

# ── Setup ───────────────────────────────────────────────────────────────────
os.makedirs(DATA_DIR, exist_ok=True)


def _highway_speed(hw):
    """Return speed (km/h) for a given highway tag (may be a list or str)."""
    if isinstance(hw, list):
        hw = hw[0]
    if hw is None:
        return DEFAULT_SPEED
    for key in SPEED_MAP:
        if key in str(hw):
            return SPEED_MAP[key]
    return DEFAULT_SPEED


def _highway_tier(hw):
    """Return road tier (1=major, 2=medium, 3=local) for a highway tag."""
    if isinstance(hw, list):
        hw = hw[0]
    hw_str = str(hw) if hw else "unclassified"
    # Exact match first
    if hw_str in HIGHWAY_TIER_MAP:
        return HIGHWAY_TIER_MAP[hw_str]
    # Substring match (handles composite tags)
    for key, tier in HIGHWAY_TIER_MAP.items():
        if key in hw_str:
            return tier
    return 3


def main():
    print("=" * 60)
    print("  Bengaluru Road Network - Graph Builder (15km)")
    print("=" * 60)

    # ── Step 1: Pull OSM graph ──────────────────────────────────────────
    print("\n[1/9] Downloading road network from OpenStreetMap (Custom Filter) ...")
    G_raw = ox.graph_from_point(CENTER_POINT, dist=DIST_METERS, custom_filter=CUSTOM_FILTER)
    print(f"      Raw graph: {G_raw.number_of_nodes()} nodes, "
          f"{G_raw.number_of_edges()} edges")

    # ── Step 2: Project to metric CRS ────────────────────────────────────
    print("\n[2/9] Projecting to metric CRS ...")
    G_proj = ox.project_graph(G_raw)

    # ── Step 3: Consolidate Intersections ───────────────────────────────
    print("\n[3/9] Consolidating complex intersections (tolerance=15m) ...")
    G_cons_dir = ox.consolidate_intersections(
        G_proj, 
        rebuild_graph=True, 
        tolerance=15, 
        dead_ends=False
    )
    print(f"      Consolidated graph: {G_cons_dir.number_of_nodes()} nodes, "
          f"{G_cons_dir.number_of_edges()} edges")
    
    # Convert consolidated graph to undirected
    G_cons = ox.convert.to_undirected(G_cons_dir)

    # Ensure we work on the largest connected component
    if not nx.is_connected(G_cons):
        print("      Graph is not fully connected - extracting LCC ...")
        lcc_nodes = max(nx.connected_components(G_cons), key=len)
        G_undirected = G_cons.subgraph(lcc_nodes).copy()
        print(f"      LCC: {G_undirected.number_of_nodes()} nodes, "
              f"{G_undirected.number_of_edges()} edges")
    else:
        G_undirected = G_cons.copy()

    # ── Step 4: Extract WGS84 coordinates from projected graph ──────────
    print("\n[4/9] Extracting WGS84 coordinates for UI ...")
    # Project the consolidated graph back to WGS84 to get lat/lon
    G_wgs84 = ox.project_graph(G_undirected, to_crs="EPSG:4326")
    for node_id, data in G_undirected.nodes(data=True):
        wgs_data = G_wgs84.nodes[node_id]
        data["node_lat"] = wgs_data["y"]
        data["node_lon"] = wgs_data["x"]

    # ── Step 5: Betweenness centrality ───────────────────────────────────
    n = G_undirected.number_of_nodes()
    k_samples = min(n, 500)
    print(f"\n[5/9] Computing betweenness centrality (k={k_samples}) ...")
    bc = nx.betweenness_centrality(G_undirected, k=k_samples, weight="length", normalized=True)
    nx.set_node_attributes(G_undirected, bc, "betweenness_centrality")
    print("      [OK] Betweenness centrality done.")

    # ── Step 6: Additional centrality metrics ────────────────────────────
    print("\n[6/9] Computing closeness & degree centrality ...")
    closeness_centrality = nx.closeness_centrality(G_undirected, distance="length")
    degree_centrality    = nx.degree_centrality(G_undirected)

    nx.set_node_attributes(G_undirected, closeness_centrality, "closeness_centrality")
    nx.set_node_attributes(G_undirected, degree_centrality,    "degree_centrality")

    # Degree (raw count)
    degree_dict = dict(G_undirected.degree())
    nx.set_node_attributes(G_undirected, degree_dict, "degree")

    # Normalize each metric to [0,1] then combine into composite criticality
    bc_arr  = np.array([bc[nd]                  for nd in G_undirected.nodes()])
    cc_arr  = np.array([closeness_centrality[nd] for nd in G_undirected.nodes()])
    dc_arr  = np.array([degree_centrality[nd]    for nd in G_undirected.nodes()])

    def _norm(arr):
        mn, mx = arr.min(), arr.max()
        if mx == mn:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    bc_norm = _norm(bc_arr)
    cc_norm = _norm(cc_arr)
    dc_norm = _norm(dc_arr)

    criticality_scores = 0.6 * bc_norm + 0.25 * cc_norm + 0.15 * dc_norm

    criticality_dict = {
        nd: float(criticality_scores[i])
        for i, nd in enumerate(G_undirected.nodes())
    }
    nx.set_node_attributes(G_undirected, criticality_dict, "criticality_score")
    print("      [OK] Additional metrics done.")

    # ── Step 7: Top 20 gatekeeper nodes ─────────────────────────────────
    print("\n[7/9] Identifying top 20 gatekeeper nodes ...")
    sorted_bc   = sorted(bc.items(), key=lambda x: x[1], reverse=True)
    sorted_bc   = [(nd, s) for nd, s in sorted_bc if nd in G_undirected.nodes()]
    top_nodes   = [nd for nd, _ in sorted_bc[:20]]
    print("      [OK] Top 20 identified.")

    # ── Step 8: Edge attributes (highway tier + travel time) ─────────────
    print("\n[8/9] Computing edge attributes ...")
    for u, v, key, data in G_undirected.edges(keys=True, data=True):
        hw     = data.get("highway", "unclassified")
        speed  = _highway_speed(hw)
        length = data.get("length", 50.0)
        data["travel_time"] = length / (speed * 1000 / 3600)   # seconds
        data["tier"] = _highway_tier(hw)
        if "name" not in data or data["name"] is None:
            data["name"] = "Unnamed Road"
        if "highway" not in data or data["highway"] is None:
            data["highway"] = "unclassified"

    # Compute node_tier: the highest-importance (lowest tier number) of any connected edge
    for nid in G_undirected.nodes():
        best_tier = 3
        for _, _, edata in G_undirected.edges(nid, data=True):
            best_tier = min(best_tier, edata.get("tier", 3))
        G_undirected.nodes[nid]["node_tier"] = best_tier

    print("      [OK] Edge tiers & travel times done.")

    # ── Step 9: Baseline network metrics ─────────────────────────────────
    print("\n[9/9] Computing baseline network metrics ...")
    baseline_efficiency = nx.global_efficiency(G_undirected)
    num_nodes           = G_undirected.number_of_nodes()
    num_edges           = G_undirected.number_of_edges()
    avg_degree          = sum(dict(G_undirected.degree()).values()) / num_nodes

    # Average path length on a 200-node sample
    sample_nodes  = list(G_undirected.nodes())[:200]
    G_sample      = G_undirected.subgraph(sample_nodes).copy()
    if nx.is_connected(G_sample):
        avg_path_length = nx.average_shortest_path_length(G_sample, weight="length")
    else:
        lcc_s = max(nx.connected_components(G_sample), key=len)
        avg_path_length = nx.average_shortest_path_length(
            G_sample.subgraph(lcc_s).copy(), weight="length"
        )

    baseline_stats = {
        "num_nodes":          num_nodes,
        "num_edges":          num_edges,
        "avg_degree":         avg_degree,
        "avg_path_length_m":  avg_path_length,
        "baseline_efficiency":baseline_efficiency,
    }
    print(f"      Nodes:              {num_nodes}")
    print(f"      Edges:              {num_edges}")
    print(f"      Avg Degree:         {avg_degree:.2f}")
    print(f"      Avg Path Length:    {avg_path_length:.1f} m")
    print(f"      Baseline Efficiency:{baseline_efficiency:.4f}")

    # ── Save to disk ─────────────────────────────────────────────────────
    graph_path = os.path.join(DATA_DIR, "graph.pkl")
    bc_path    = os.path.join(DATA_DIR, "bc_scores.pkl")

    print(f"\nSaving graph   -> {graph_path}")
    with open(graph_path, "wb") as f:
        pickle.dump(G_undirected, f)

    print(f"Saving metrics -> {bc_path}")
    with open(bc_path, "wb") as f:
        pickle.dump({
            "bc":                  bc,
            "top_nodes":           top_nodes,
            "baseline_stats":      baseline_stats,
            "baseline_efficiency": baseline_efficiency,
            "closeness":           closeness_centrality,
            "degree_centrality":   degree_centrality,
            "criticality":         criticality_dict,
        }, f)

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TOP 5 GATEKEEPER NODES")
    print("=" * 60)
    for rank, (nid, score) in enumerate(sorted_bc[:5], 1):
        deg  = G_undirected.nodes[nid].get("degree", "?")
        lat  = G_undirected.nodes[nid].get("node_lat", 0)
        lon  = G_undirected.nodes[nid].get("node_lon", 0)
        tier = G_undirected.nodes[nid].get("node_tier", 3)
        print(f"  #{rank}  Node {nid}")
        print(f"       BC Score : {score:.6f}")
        print(f"       Degree   : {deg}  |  Road Tier: {tier}")
        print(f"       Location : ({lat:.5f}, {lon:.5f})")

    print("\n" + "=" * 60)
    print("  BUILD COMPLETE")
    print("=" * 60)
    print("\n  Next step:")
    print("  python -m uvicorn server:app --port 8000\n")


if __name__ == "__main__":
    main()
