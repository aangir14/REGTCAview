"""
utils.py
========
Helper functions for color mapping, coordinate retrieval, and Folium map
construction.
"""

import folium
import networkx as nx


# ── Color scale ──────────────────────────────────────────────────────────────
def criticality_to_color(score: float) -> str:
    """
    Map a normalised criticality score [0, 1] to a hex color string.

    0.0–0.2  →  #2ecc71  (green)
    0.2–0.4  →  #f1c40f  (yellow)
    0.4–0.6  →  #e67e22  (orange)
    0.6–0.8  →  #e74c3c  (red)
    0.8–1.0  →  #8e0a0a  (dark red)
    """
    score = max(0.0, min(1.0, float(score)))

    if score < 0.2:
        return "#2ecc71"
    elif score < 0.4:
        return "#f1c40f"
    elif score < 0.6:
        return "#e67e22"
    elif score < 0.8:
        return "#e74c3c"
    else:
        return "#8e0a0a"


# ── Coordinate helper ────────────────────────────────────────────────────────
def get_node_coordinates(G, node_id):
    """
    Return (lat, lon) for a node in WGS84.

    We store node_lat / node_lon before projection — use those.
    """
    data = G.nodes.get(node_id, {})
    lat  = data.get("node_lat", data.get("y", 0.0))
    lon  = data.get("node_lon", data.get("x", 0.0))
    return float(lat), float(lon)


# ── Map builder ──────────────────────────────────────────────────────────────
def build_folium_map(
    G,
    bc_scores,
    disabled_nodes=None,
    highlight_path=None,
    center=(12.9716, 77.5946),
    show_heatmap=True,
):
    """
    Build and return a fully-rendered folium.Map object.

    Parameters
    ----------
    G               : NetworkX graph (undirected, with node_lat/node_lon attrs)
    bc_scores       : dict  {node_id: betweenness_centrality}
    disabled_nodes  : list  of node IDs to mark as disabled/failed
    highlight_path  : list  of (lat, lon) tuples for the rerouted path
    center          : (lat, lon) map centre
    show_heatmap    : bool  — colour all nodes by criticality if True,
                              show only gatekeepers highlighted if False
    """
    if disabled_nodes is None:
        disabled_nodes = []

    # ── Identify top 20 gatekeeper nodes ────────────────────────────────
    sorted_bc  = sorted(bc_scores.items(), key=lambda x: x[1], reverse=True)
    top20_ids  = {n for n, _ in sorted_bc[:20] if n in G.nodes()}

    # ── Calculate map centroid from actual node data ─────────────────────
    lats = [G.nodes[n].get("node_lat", 0) for n in G.nodes()]
    lons = [G.nodes[n].get("node_lon", 0) for n in G.nodes()]
    if lats and lons:
        center = (sum(lats) / len(lats), sum(lons) / len(lons))

    # ── Base map ─────────────────────────────────────────────────────────
    m = folium.Map(
        location=center,
        zoom_start=14,
        tiles="CartoDB dark_matter",
        prefer_canvas=True,
    )

    # ── 1) Draw edges (roads) ────────────────────────────────────────────
    edge_layer = folium.FeatureGroup(name="Roads", show=True)

    for u, v, key, edge_data in G.edges(keys=True, data=True):
        try:
            u_lat, u_lon = get_node_coordinates(G, u)
            v_lat, v_lon = get_node_coordinates(G, v)
        except Exception:
            continue

        geom = edge_data.get("geometry")
        if geom is not None:
            try:
                # Shapely stores coords as (lon, lat) — swap for folium
                coords = [(lat, lon) for lon, lat in geom.coords]
            except Exception:
                coords = [(u_lat, u_lon), (v_lat, v_lon)]
        else:
            coords = [(u_lat, u_lon), (v_lat, v_lon)]

        if len(coords) < 2:
            continue

        folium.PolyLine(
            locations=coords,
            color="#444444",
            weight=1,
            opacity=0.5,
        ).add_to(edge_layer)

    edge_layer.add_to(m)

    # ── 2) Draw nodes ────────────────────────────────────────────────────
    node_layer = folium.FeatureGroup(name="Nodes", show=True)

    disabled_set = set(disabled_nodes)

    for node_id, ndata in G.nodes(data=True):
        try:
            lat, lon = get_node_coordinates(G, node_id)
        except Exception:
            continue

        if lat == 0.0 and lon == 0.0:
            continue

        score    = ndata.get("criticality_score", 0.0)
        bc_val   = bc_scores.get(node_id, 0.0)
        degree   = ndata.get("degree", G.degree(node_id))
        is_gate  = node_id in top20_ids
        is_dis   = node_id in disabled_set

        # Build popup HTML
        gate_label = "<br><b style='color:#ff4444;'>⚠️ GATEKEEPER NODE</b>" if is_gate else ""
        dis_label  = "<br><b style='color:#ff0000;'>💀 DISABLED — Simulating Failure</b>" if is_dis else ""

        popup_html = f"""
        <div style="font-family:monospace;font-size:12px;min-width:200px;">
            <b>Node ID:</b> {node_id}<br>
            <b>Betweenness Centrality:</b> {bc_val:.4f}<br>
            <b>Degree (roads):</b> {degree}<br>
            <b>Criticality Score:</b> {score:.4f}
            {gate_label}
            {dis_label}
        </div>
        """

        if is_dis:
            # Disabled node — large black marker with red border
            folium.CircleMarker(
                location=(lat, lon),
                radius=12,
                color="#ff0000",
                weight=3,
                fill=True,
                fill_color="#000000",
                fill_opacity=0.95,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip="💀 DISABLED NODE",
            ).add_to(node_layer)

        elif is_gate:
            # Gatekeeper node — prominent red circle with black border
            folium.CircleMarker(
                location=(lat, lon),
                radius=8,
                color="#000000",
                weight=2,
                fill=True,
                fill_color="#e74c3c",
                fill_opacity=0.95,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"⚠️ Gatekeeper | BC: {bc_val:.4f}",
            ).add_to(node_layer)

        else:
            if show_heatmap:
                color = criticality_to_color(score)
                radius = 3
            else:
                color  = "#555555"
                radius = 2

            folium.CircleMarker(
                location=(lat, lon),
                radius=radius,
                color=color,
                weight=0,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=260),
            ).add_to(node_layer)

    node_layer.add_to(m)

    # ── 3) Highlight rerouted path ────────────────────────────────────────
    if highlight_path and len(highlight_path) >= 2:
        path_layer = folium.FeatureGroup(name="Rerouted Path", show=True)

        folium.PolyLine(
            locations=highlight_path,
            color="#ff6b00",
            weight=5,
            opacity=0.9,
            dash_array="10",
            tooltip="🔁 Rerouted Path",
        ).add_to(path_layer)

        # Start marker
        folium.Marker(
            location=highlight_path[0],
            icon=folium.Icon(color="green", icon="play", prefix="fa"),
            tooltip="Start",
        ).add_to(path_layer)

        # End marker
        folium.Marker(
            location=highlight_path[-1],
            icon=folium.Icon(color="red", icon="stop", prefix="fa"),
            tooltip="End",
        ).add_to(path_layer)

        path_layer.add_to(m)

    # ── 4) Legend ─────────────────────────────────────────────────────────
    legend_html = """
    <div style="
        position: fixed;
        bottom: 30px;
        right: 30px;
        z-index: 1000;
        background: rgba(14,17,23,0.92);
        border: 1px solid #333;
        border-radius: 10px;
        padding: 14px 18px;
        font-family: monospace;
        font-size: 12px;
        color: #eee;
        box-shadow: 0 4px 20px rgba(0,0,0,0.6);
        min-width: 190px;
    ">
        <b style="font-size:13px;">Criticality Scale</b><br><br>
        <span style="color:#2ecc71;">&#9632;</span> Low (0.0 – 0.2)<br>
        <span style="color:#f1c40f;">&#9632;</span> Moderate (0.2 – 0.4)<br>
        <span style="color:#e67e22;">&#9632;</span> High (0.4 – 0.6)<br>
        <span style="color:#e74c3c;">&#9632;</span> Very High (0.6 – 0.8)<br>
        <span style="color:#8e0a0a;">&#9632;</span> Critical (0.8 – 1.0)<br><br>
        <hr style="border-color:#333;margin:6px 0;">
        <span style="color:#e74c3c;">⬤</span> <b>Gatekeeper Node</b> (Top 20 BC)<br>
        <span style="color:#000;background:#ff0000;border-radius:50%;padding:0 3px;">✕</span>
        &nbsp;<b>Disabled Node</b><br>
        <span style="color:#ff6b00;">━ ━</span> Rerouted Path
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # ── Layer control ─────────────────────────────────────────────────────
    folium.LayerControl(collapsed=True).add_to(m)

    return m
