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
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List

import networkx as nx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from simulate import get_rerouted_path, get_node_info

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
            "id":          int(nid),
            "lat":         lat,
            "lon":         lon,
            "bc":          _f(bc.get(nid, 0)),
            "degree":      _i(nd.get("degree", G.degree(nid))),
            "criticality": _f(nd.get("criticality_score", 0)),
            "node_tier":   _i(nd.get("node_tier", 3)),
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
            "from":    int(u),
            "to":      int(v),
            "name":    _s(edata.get("name"), "Unnamed Road") or "Unnamed Road",
            "highway": _s(edata.get("highway"), "unclassified") or "unclassified",
            "tier":    _i(edata.get("tier", 3)),
            "length":  _f(edata.get("length", 0)),
            "coords":  coords,
        })

    _graph_cache = {
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "num_nodes":           _i(stats.get("num_nodes", 0)),
            "num_edges":           _i(stats.get("num_edges", 0)),
            "baseline_efficiency": _f(stats.get("baseline_efficiency", 0)),
            "avg_degree":          _f(stats.get("avg_degree", 0)),
        },
        "top_nodes": [int(n) for n in cache["top_nodes"]],
    }
    return _graph_cache


# ── Fast sample-based simulation ──────────────────────────────────────────────
def _fast_simulate(node_id: int) -> dict:
    """
    Sample-based resilience simulation keeps response time under ~5 seconds.
    Uses 500-node sample of LCC to estimate global efficiency rather than
    running full O(n²) all-pairs shortest path on 8000+ nodes.
    """
    baseline_efficiency = cache["baseline_efficiency"]

    G_copy = G.copy()
    G_copy.remove_node(node_id)

    components = list(nx.connected_components(G_copy))
    if not components:
        total = G.number_of_nodes()
        return {
            "resilience_index":    0.0,
            "efficiency_loss_pct": 100.0,
            "nodes_isolated":      total - 1,
            "largest_cc_size":     0,
            "fragmentation_ratio": 1.0,
        }

    largest_cc = max(components, key=len)
    G_sub      = G_copy.subgraph(largest_cc).copy()

    SAMPLE     = 500
    all_nodes  = list(G_sub.nodes())
    if len(all_nodes) > SAMPLE:
        sample = random.sample(all_nodes, SAMPLE)
        G_samp = G_sub.subgraph(sample).copy()
        if not nx.is_connected(G_samp):
            lcc_s  = max(nx.connected_components(G_samp), key=len)
            G_samp = G_samp.subgraph(lcc_s).copy()
        post_eff = nx.global_efficiency(G_samp)
    else:
        post_eff = nx.global_efficiency(G_sub)

    denom = baseline_efficiency if baseline_efficiency else 1.0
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
        "id":            node_id,
        "lat":           _f(info.get("lat", 0)),
        "lon":           _f(info.get("lon", 0)),
        "bc":            _f(info.get("betweenness_centrality", 0)),
        "degree":        _i(info.get("degree", 0)),
        "criticality":   _f(info.get("criticality_score", 0)),
        "is_gatekeeper": node_id in set(cache["top_nodes"]),
        "connected_roads": info.get("connected_roads", ["Unnamed Road"]),
    }


@app.get("/api/top_nodes")
def api_top_nodes():
    """Top 20 gatekeeper node stats (sidebar list & chart)."""
    bc        = cache["bc"]
    top_nodes = cache["top_nodes"]
    result    = []
    for nid in top_nodes:
        if nid not in G.nodes():
            continue
        nd  = G.nodes[nid]
        lat = _f(nd.get("node_lat", nd.get("y", 0)))
        lon = _f(nd.get("node_lon", nd.get("x", 0)))
        result.append({
            "id":          int(nid),
            "bc":          _f(bc.get(nid, 0)),
            "degree":      _i(nd.get("degree", G.degree(nid))),
            "criticality": _f(nd.get("criticality_score", 0)),
            "lat":         lat,
            "lon":         lon,
        })
    return {"nodes": result}
