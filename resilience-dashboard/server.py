"""
server.py
=========
FastAPI backend for the Route Resilience Dashboard — Bengaluru.
Loads the cached graph once on startup, exposes JSON endpoints.

Run:
    uvicorn server:app --reload --port 8000

Then open: http://localhost:8000
"""

import math
import pickle
import random
import asyncio
import numpy as np
from scipy.spatial import ConvexHull
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Optional

import networkx as nx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from simulate import get_rerouted_path, get_node_info, simulate_cascade

# ── Globals ──────────────────────────────────────────────────────────────────
G             = None
cache         = None
_graph_cache  = None
executor      = ThreadPoolExecutor(max_workers=4)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global G, cache
    print("[startup] Loading pickled graph …")
    with open("data/graph.pkl", "rb") as f:
        G = pickle.load(f)
    with open("data/bc_scores.pkl", "rb") as f:
        cache = pickle.load(f)
    print(f"[startup] Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    yield
    executor.shutdown(wait=False)


app = FastAPI(title="Route Resilience API — Bengaluru", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", include_in_schema=False)
def root():
    return FileResponse("static/index.html")


# ── Type-safe helpers ─────────────────────────────────────────────────────────
def _f(v, default: float = 0.0) -> float:
    """Safe float — handles numpy scalars, NaN, Inf."""
    try:
        x = float(v)
        return default if (math.isnan(x) or math.isinf(x)) else x
    except (TypeError, ValueError):
        return default


def _i(v, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _s(v, default: str = "") -> str:
    """Safe string — flatten lists."""
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        v = v[0] if v else default
    return str(v) if v is not None else default


# ── Graph response (built once, cached) ──────────────────────────────────────
def _build_graph_response() -> dict:
    global _graph_cache
    if _graph_cache is not None:
        return _graph_cache

    bc      = cache["bc"]
    top_set = set(cache["top_nodes"])
    stats   = cache["baseline_stats"]
    pr_norm = cache.get("pagerank_norm", {})

    # Attempt to build a projected-CRS → WGS84 transformer for edge geometry
    transformer = None
    try:
        import pyproj
        crs = G.graph.get("crs") if hasattr(G, "graph") else None
        if crs is not None:
            transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    except Exception:
        pass

    # Build node lookup (WGS84 coords stored before projection in build_graph.py)
    node_ll: dict = {}
    for nid, nd in G.nodes(data=True):
        lat = _f(nd.get("node_lat", nd.get("y", 0)))
        lon = _f(nd.get("node_lon", nd.get("x", 0)))
        node_ll[nid] = (lat, lon)

    # ── Nodes ────────────────────────────────────────────────────────────────
    nodes = []
    for nid, nd in G.nodes(data=True):
        lat, lon = node_ll[nid]
        if lat == 0.0 and lon == 0.0:
            continue
        nodes.append({
            "id":            int(nid),
            "lat":           lat,
            "lon":           lon,
            "bc":            _f(bc.get(nid, 0)),
            "degree":        _i(nd.get("degree", G.degree(nid))),
            "criticality":   _f(nd.get("criticality_score", 0)),
            "node_tier":     _i(nd.get("node_tier", 3)),
            "pagerank_norm": _f(pr_norm.get(nid, nd.get("pagerank_norm", 0))),
            "clustering":    _f(nd.get("clustering", 0)),
            "is_gatekeeper": nid in top_set,
        })

    # ── Edges (one display-line per unique road segment) ─────────────────────
    seen:  set  = set()
    edges: list = []

    for u, v, edata in G.edges(data=True):
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)

        u_lat, u_lon = node_ll.get(u, (0, 0))
        v_lat, v_lon = node_ll.get(v, (0, 0))
        if u_lat == 0 and u_lon == 0:
            continue
        if v_lat == 0 and v_lon == 0:
            continue

        # Try to unproject Shapely edge geometry → WGS84 lat/lon
        coords = None
        geom   = edata.get("geometry")
        if geom is not None and transformer is not None:
            try:
                pts = []
                for px, py in geom.coords:
                    lo, la = transformer.transform(px, py)
                    pts.append([_f(la), _f(lo)])
                if len(pts) >= 2:
                    coords = pts
            except Exception:
                pass

        if coords is None:
            coords = [[u_lat, u_lon], [v_lat, v_lon]]

        edges.append({
            "from":     int(u),
            "to":       int(v),
            "name":     _s(edata.get("name"), "Unnamed Road") or "Unnamed Road",
            "highway":  _s(edata.get("highway"), "unclassified") or "unclassified",
            "tier":     _i(edata.get("tier", 3)),
            "length":   _f(edata.get("length", 0)),
            "capacity": _i(edata.get("capacity", 400)),
            "edge_bc":  _f(edata.get("edge_bc", 0)),
            "coords":   coords,
        })

    _graph_cache = {
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "num_nodes":              _i(stats.get("num_nodes", 0)),
            "num_edges":              _i(stats.get("num_edges", 0)),
            "baseline_efficiency":    _f(stats.get("baseline_efficiency", 0)),
            "avg_degree":             _f(stats.get("avg_degree", 0)),
            "avg_clustering":         _f(stats.get("avg_clustering", 0)),
            "algebraic_connectivity": _f(stats.get("algebraic_connectivity", 0)),
        },
        "top_nodes": [int(n) for n in cache["top_nodes"]],
    }
    return _graph_cache


# ── Fast sample-based simulation ──────────────────────────────────────────────
def _fast_simulate(node_id: int) -> dict:
    """
    Sample-based resilience simulation keeps response time under ~5 seconds.
    Computes both baseline and post-failure efficiency on the EXACT same sample 
    to guarantee accurate relative percentages.
    """
    SAMPLE = 500
    all_nodes = list(G.nodes())
    sample = random.sample(all_nodes, min(SAMPLE, len(all_nodes)))
    
    # 1. Baseline efficiency on the sample
    G_samp_base = G.subgraph(sample).copy()
    if not nx.is_connected(G_samp_base):
        lcc_b = max(nx.connected_components(G_samp_base), key=len)
        G_samp_base = G_samp_base.subgraph(lcc_b).copy()
    base_eff = nx.global_efficiency(G_samp_base)

    # 2. Apply failure
    G_copy = G.copy()
    G_copy.remove_node(node_id)

    components = list(nx.connected_components(G_copy))
    if not components:
        return {
            "resilience_index":    0.0,
            "efficiency_loss_pct": 100.0,
            "nodes_isolated":      G.number_of_nodes() - 1,
            "largest_cc_size":     0,
            "fragmentation_ratio": 1.0,
        }

    largest_cc = max(components, key=len)
    
    # 3. Post-failure efficiency on the same sample
    sample_post = [n for n in sample if n != node_id]
    G_samp_post = G_copy.subgraph(sample_post).copy()
    if not nx.is_connected(G_samp_post):
        lcc_p = max(nx.connected_components(G_samp_post), key=len)
        G_samp_post = G_samp_post.subgraph(lcc_p).copy()
    post_eff = nx.global_efficiency(G_samp_post)

    denom = base_eff if base_eff > 0 else 1.0
    ri    = round(min(1.0, post_eff / denom), 4)
    ni    = max(0, G.number_of_nodes() - 1 - len(largest_cc))

    return {
        "resilience_index":    ri,
        "efficiency_loss_pct": round((1.0 - ri) * 100.0, 2),
        "nodes_isolated":      ni,
        "largest_cc_size":     len(largest_cc),
        "fragmentation_ratio": round(ni / G.number_of_nodes(), 4),
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/graph")
def api_graph():
    """Full graph data for client-side map rendering."""
    return _build_graph_response()


@app.get("/api/simulate/{node_id}")
async def api_simulate(node_id: int):
    """
    Simulate removal of a single node and return resilience metrics.
    Runs in a thread-pool so the event loop stays responsive.
    """
    if node_id not in G.nodes():
        raise HTTPException(404, detail=f"Node {node_id} not in graph")

    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, _fast_simulate, node_id)

    ri       = result["resilience_index"]
    severity = "CRITICAL" if ri < 0.75 else "HIGH_RISK" if ri < 0.90 else "MODERATE"

    return {
        "node_id":             node_id,
        "resilience_index":    result["resilience_index"],
        "efficiency_loss_pct": result["efficiency_loss_pct"],
        "nodes_isolated":      result["nodes_isolated"],
        "largest_cc_size":     result["largest_cc_size"],
        "fragmentation_ratio": result["fragmentation_ratio"],
        "severity":            severity,
    }


class RerouteRequest(BaseModel):
    source:         int
    target:         int
    disabled_nodes: List[int] = []


@app.post("/api/reroute")
def api_reroute(req: RerouteRequest):
    """Find shortest path avoiding disabled nodes."""
    path_nodes, total_length, coord_list, message = get_rerouted_path(
        G, req.source, req.target, req.disabled_nodes
    )
    if path_nodes is None:
        return {"found": False, "message": message}
    return {
        "found":          True,
        "path_coords":    [[_f(la), _f(lo)] for la, lo in coord_list],
        "total_length_m": _f(total_length or 0),
        "node_count":     len(path_nodes),
    }


@app.get("/api/node/{node_id}")
def api_node(node_id: int):
    """Full attributes for a single node (on-demand popup data)."""
    if node_id not in G.nodes():
        raise HTTPException(404, detail=f"Node {node_id} not in graph")
    bc   = cache["bc"]
    info = get_node_info(G, node_id, bc)
    return {
        "id":              node_id,
        "lat":             _f(info.get("lat", 0)),
        "lon":             _f(info.get("lon", 0)),
        "bc":              _f(info.get("betweenness_centrality", 0)),
        "degree":          _i(info.get("degree", 0)),
        "criticality":     _f(info.get("criticality_score", 0)),
        "pagerank":        _f(info.get("pagerank", 0)),
        "clustering":      _f(info.get("clustering", 0)),
        "is_gatekeeper":   node_id in set(cache["top_nodes"]),
        "connected_roads": info.get("connected_roads", ["Unnamed Road"]),
    }


@app.get("/api/top_nodes")
def api_top_nodes():
    """Top 20 gatekeeper node stats (sidebar list & chart)."""
    bc        = cache["bc"]
    top_nodes = cache["top_nodes"]
    pr_norm   = cache.get("pagerank_norm", {})
    result    = []
    for nid in top_nodes:
        if nid not in G.nodes():
            continue
        nd  = G.nodes[nid]
        lat = _f(nd.get("node_lat", nd.get("y", 0)))
        lon = _f(nd.get("node_lon", nd.get("x", 0)))
        result.append({
            "id":            int(nid),
            "bc":            _f(bc.get(nid, 0)),
            "degree":        _i(nd.get("degree", G.degree(nid))),
            "criticality":   _f(nd.get("criticality_score", 0)),
            "pagerank_norm": _f(pr_norm.get(nid, nd.get("pagerank_norm", 0))),
            "clustering":    _f(nd.get("clustering", 0)),
            "lat":           lat,
            "lon":           lon,
        })
    return {"nodes": result}


# ── Phase 3.4: Cascade Failure Simulation ─────────────────────────────────────

class CascadeRequest(BaseModel):
    initial_failed_nodes: List[int]
    overload_threshold:   float = 1.5    # × capacity before edge fails
    max_steps:            int   = 20     # safety cap on cascade iterations


def _run_cascade(req: CascadeRequest) -> dict:
    """Blocking cascade simulation — called in thread pool."""
    # Validate all node IDs
    valid_nodes = [n for n in req.initial_failed_nodes if n in G.nodes()]
    if not valid_nodes:
        return {"error": "None of the provided node IDs exist in the graph."}

    baseline_efficiency = cache["baseline_efficiency"]
    result = simulate_cascade(
        G,
        initial_failed_nodes   = valid_nodes,
        baseline_efficiency    = baseline_efficiency,
        overload_threshold     = req.overload_threshold,
        max_steps              = req.max_steps,
        sample_size            = 400,
    )
    return result


@app.post("/api/cascade_simulate")
async def api_cascade_simulate(req: CascadeRequest):
    """
    Phase 3.4 — Cascading failure simulation with load redistribution.

    Simulates how failure of initial nodes redistributes traffic load,
    overloads adjacent roads, and triggers secondary / tertiary failures.

    Returns a step-by-step cascade chain suitable for animation.
    """
    if not req.initial_failed_nodes:
        raise HTTPException(400, detail="Provide at least one initial_failed_nodes.")

    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, _run_cascade, req)

    if "error" in result:
        raise HTTPException(400, detail=result["error"])

    return result


@app.get("/api/network_health")
def api_network_health():
    """
    Returns current baseline network health metrics.
    Useful for the dashboard's stats panel.
    """
    stats = cache.get("baseline_stats", {})
    return {
        "num_nodes":              _i(stats.get("num_nodes", G.number_of_nodes())),
        "num_edges":              _i(stats.get("num_edges", G.number_of_edges())),
        "baseline_efficiency":    _f(stats.get("baseline_efficiency", 0)),
        "avg_degree":             _f(stats.get("avg_degree", 0)),
        "avg_clustering":         _f(stats.get("avg_clustering", 0)),
        "algebraic_connectivity": _f(stats.get("algebraic_connectivity", 0)),
        "avg_path_length_m":      _f(stats.get("avg_path_length_m", 0)),
    }


class IsochroneRequest(BaseModel):
    source_node: int
    time_limit: float
    disabled_nodes: List[int] = []

@app.post("/api/isochrone")
def api_isochrone(req: IsochroneRequest):
    """
    Computes a reachability polygon (Isochrone) from a source node
    within a given time limit (e.g. 5 minutes).
    """
    if req.source_node not in G:
        raise HTTPException(404, "Source node not found")
        
    G_iso = G.copy()
    for n in req.disabled_nodes:
        if n in G_iso:
            G_iso.remove_node(n)
            
    if req.source_node not in G_iso:
         raise HTTPException(400, "Source node is disabled")

    # Get all nodes reachable within time limit (travel_time is in seconds, so 5 mins = 300)
    time_limit_sec = req.time_limit * 60.0
    lengths = nx.single_source_dijkstra_path_length(G_iso, req.source_node, cutoff=time_limit_sec, weight="travel_time")
    
    reachable_nodes = list(lengths.keys())
    
    # Need at least 3 points for a polygon
    if len(reachable_nodes) < 3:
        # Just return the points if we can't make a polygon
        pts = []
        for n in reachable_nodes:
            d = G.nodes[n]
            if "node_lat" in d and "node_lon" in d:
                pts.append([d["node_lat"], d["node_lon"]])
            elif "y" in d and "x" in d:
                pts.append([d["y"], d["x"]])
        return {"polygon": pts, "nodes_count": len(reachable_nodes)}
        
    # Build Convex Hull
    points = []
    for n in reachable_nodes:
        d = G.nodes[n]
        lat = d.get("node_lat", d.get("y"))
        lon = d.get("node_lon", d.get("x"))
        if lat and lon:
            points.append([lat, lon])
            
    if len(points) < 3:
        return {"polygon": points, "nodes_count": len(reachable_nodes)}
        
    pts_array = np.array(points)
    try:
        hull = ConvexHull(pts_array)
        hull_points = pts_array[hull.vertices].tolist()
        # Close the polygon
        hull_points.append(hull_points[0])
        return {"polygon": hull_points, "nodes_count": len(reachable_nodes)}
    except Exception as e:
        return {"polygon": points, "nodes_count": len(reachable_nodes), "error": str(e)}
