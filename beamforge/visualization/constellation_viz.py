"""Constellation visualization module.

Provides 3D Earth visualization with satellite orbits, ISL links,
and ground tracks. Uses matplotlib 3D with professional dark theme.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from numpy.typing import NDArray

from beamforge.core.orbit_mechanics import (
    EARTH_RADIUS_KM,
    GroundStation,
    WalkerConstellation,
)
from beamforge.core.routing import ISL_MIN_CLEARANCE_KM, RoutingPath, _segment_clearance_km

# Professional dark theme colors
COLORS = {
    "background": "#0B0C10",
    "panel": "#1F2833",
    "earth_wireframe": "#45A29E",
    "earth_solid": "#1a1a2e",
    "orbit": "#66FCF1",
    "satellite": "#66FCF1",
    "satellite_active": "#4ECDC4",
    "satellite_handover": "#FFE66D",
    "satellite_link_broken": "#FF6B6B",
    "isl_link": "#4ECDC4",
    "ground_station": "#FF6B6B",
    "ground_track": "#45A29E",
    "routing_path": "#66FCF1",
    "gs_link": "#FFE66D",
    "text": "#C5C6C7",
    "grid": "#333333",
    "accent": "#66FCF1",
}

# Visual altitude exaggeration: the real shell sits only ~9% above the surface;
# boosting the shell keeps the satellite ring and the GS uplink/downlink lines
# clearly visible above the Earth wireframe.
SHELL_BOOST = 1.2


def _sat_norm_factor(scale_factor: float) -> float:
    """Normalization factor for satellite-space coordinates (boosted shell)."""
    return EARTH_RADIUS_KM * scale_factor / SHELL_BOOST


def _raise_link_from_sphere(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    sphere_r: float,
    margin: float = 0.02,
) -> NDArray[np.float64]:
    """Return a start point on segment [p0, p1] lying just outside the sphere.

    Trims the start of a ground-station link so the connecting line never
    dips through the Earth. ``p1`` (the satellite) is assumed to be outside.

    Parameters:
        p0: Start point (ground station, may be on the surface).
        p1: End point (satellite, outside the sphere).
        sphere_r: Sphere radius (visual units).
        margin: Fraction of the segment to keep clear of the surface.

    Returns:
        A start point strictly outside the sphere, or ``p0`` unchanged
        when the segment does not intersect the sphere.
    """
    d = p1 - p0
    dd = float(np.dot(d, d))
    if dd < 1e-12:
        return p0

    # Solve |p0 + t*d|^2 = sphere_r^2 for the exit root t2.
    b = 2.0 * float(np.dot(p0, d))
    c = float(np.dot(p0, p0)) - sphere_r * sphere_r
    disc = b * b - 4.0 * dd * c
    if disc <= 0.0:
        return p0
    t2 = (-b + math.sqrt(disc)) / (2.0 * dd)
    if t2 <= 0.0 or t2 >= 1.0:
        return p0
    # Never push the start point past the satellite endpoint.
    t_start = min(t2 + margin, 0.999)
    return p0 + t_start * d


def create_earth_wireframe(ax: Axes3D, radius: float = 1.0, n_lat: int = 20, n_lon: int = 40) -> None:
    """Draw a wireframe Earth sphere.

    Parameters:
        ax: Matplotlib 3D axes.
        radius: Earth radius (normalized units).
        n_lat: Number of latitude lines.
        n_lon: Number of longitude lines.
    """
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)

    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))

    ax.plot_wireframe(x, y, z, color=COLORS["earth_wireframe"], alpha=0.35, linewidth=0.8)


def create_earth_sphere(ax: Axes3D, radius: float = 1.0, n_lat: int = 40, n_lon: int = 80) -> None:
    """Draw a solid Earth sphere using dense wireframe for solid appearance.

    Parameters:
        ax: Matplotlib 3D axes.
        radius: Earth radius (normalized units).
        n_lat: Number of latitude segments.
        n_lon: Number of longitude segments.
    """
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)

    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))

    # Draw dense wireframe for solid appearance
    ax.plot_wireframe(x, y, z, color="#1A5C6E", alpha=0.6, linewidth=0.5)
    
    # Add a second wireframe for cross-hatching
    ax.plot_wireframe(x.T, y.T, z.T, color="#1A5C6E", alpha=0.4, linewidth=0.3)


def draw_orbit(
    ax: Axes3D,
    constellation: WalkerConstellation,
    plane_idx: int,
    radius: float = 1.0,
    n_points: int = 100,
    alpha: float = 0.3,
    linewidth: float = 0.8,
) -> None:
    """Draw an orbital plane.

    Parameters:
        ax: Matplotlib 3D axes.
        constellation: Walker constellation.
        plane_idx: Orbital plane index.
        radius: Normalization radius (Earth radius in normalized units).
        n_points: Number of points for orbit curve.
        alpha: Line transparency.
        linewidth: Line width.
    """
    from beamforge.core.orbit_mechanics import EARTH_RADIUS_KM, KeplerPropagator, OrbitalElements

    propagator = KeplerPropagator()
    config = constellation.config

    a = EARTH_RADIUS_KM + config.altitude_km
    omega_capital = plane_idx * (360.0 / config.planes)

    # Generate orbit points
    nu_values = np.linspace(0, 360, n_points)
    orbit_x = np.zeros(n_points)
    orbit_y = np.zeros(n_points)
    orbit_z = np.zeros(n_points)

    for i, nu in enumerate(nu_values):
        elements = OrbitalElements(
            a=a, e=0.0, i=config.inclination_deg,
            omega_capital=omega_capital, omega_small=0.0, nu=nu,
        )
        pos = propagator.eci_position(elements)
        norm = np.linalg.norm(pos)
        if norm > 0:
            pos_normalized = pos / _sat_norm_factor(scale_factor=1.0 / radius)  # boost shell above Earth
        else:
            pos_normalized = pos
        orbit_x[i], orbit_y[i], orbit_z[i] = pos_normalized

    ax.plot(orbit_x, orbit_y, orbit_z, color=COLORS["orbit"], alpha=alpha, linewidth=linewidth)


def draw_constellation(
    ax: Axes3D,
    constellation: WalkerConstellation,
    scale_factor: float = 3.0,
) -> None:
    """Draw all satellites in the constellation.

    Parameters:
        ax: Matplotlib 3D axes.
        constellation: Walker constellation.
        scale_factor: Earth radius multiplier for normalization.
    """
    positions = constellation.get_positions_eci()

    # Normalize positions (boost shell so satellites sit clearly above Earth)
    norm_factor = _sat_norm_factor(scale_factor)
    positions_normalized = positions / norm_factor

    ax.scatter(
        positions_normalized[:, 0],
        positions_normalized[:, 1],
        positions_normalized[:, 2],
        c=COLORS["satellite"],
        s=50,
        alpha=1.0,
        edgecolors="white",
        linewidths=0.5,
        zorder=10,
    )


def draw_isl_links(
    ax: Axes3D,
    constellation: WalkerConstellation,
    scale_factor: float = 3.0,
    max_distance_km: float = 5000.0,
    alpha: float = 0.5,
) -> None:
    """Draw inter-satellite links.

    Parameters:
        ax: Matplotlib 3D axes.
        constellation: Walker constellation.
        scale_factor: Earth radius multiplier for normalization.
        max_distance_km: Maximum ISL distance to show.
        alpha: Line transparency.
    """
    norm_factor = _sat_norm_factor(scale_factor)
    drawn_edges: set[tuple[str, str]] = set()

    for sat in constellation.satellites:
        adjacent = constellation.get_adjacent_satellites(sat.satellite_id)

        for adj_sat in adjacent:
            edge = tuple(sorted([sat.satellite_id, adj_sat.satellite_id]))
            if edge in drawn_edges:
                continue
            drawn_edges.add(edge)

            distance = np.linalg.norm(sat.position_eci - adj_sat.position_eci)
            if distance > max_distance_km:
                continue
            # Skip links whose chord dips through the Earth.
            if _segment_clearance_km(sat.position_eci, adj_sat.position_eci) < (
                EARTH_RADIUS_KM + ISL_MIN_CLEARANCE_KM
            ):
                continue

            sat1_pos = sat.position_eci / norm_factor
            sat2_pos = adj_sat.position_eci / norm_factor

            ax.plot(
                [sat1_pos[0], sat2_pos[0]],
                [sat1_pos[1], sat2_pos[1]],
                [sat1_pos[2], sat2_pos[2]],
                color=COLORS["isl_link"],
                alpha=alpha,
                linewidth=1.0,
            )


def draw_ground_stations(
    ax: Axes3D,
    ground_stations: list[GroundStation],
    scale_factor: float = 3.0,
) -> None:
    """Draw ground stations on Earth surface.

    Parameters:
        ax: Matplotlib 3D axes.
        ground_stations: List of ground stations.
        scale_factor: Earth radius multiplier for normalization.
    """
    for gs in ground_stations:
        pos = gs.position_ecef() / (EARTH_RADIUS_KM * scale_factor)
        pos = pos * 1.03  # lift markers clear of the Earth wireframe

        ax.scatter(
            pos[0], pos[1], pos[2],
            c=COLORS["ground_station"],
            s=120,
            marker="^",
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        ax.text(
            pos[0], pos[1], pos[2] + 0.05,
            gs.name,
            color="#E5E7EB",
            fontsize=8,
            ha="center",
        )


def draw_routing_path(
    ax: Axes3D,
    constellation: WalkerConstellation,
    path: RoutingPath,
    scale_factor: float = 3.0,
    ground_stations: list[GroundStation] | None = None,
    source_gs: GroundStation | None = None,
    target_gs: GroundStation | None = None,
) -> None:
    """Draw a routing path through the constellation.

    Parameters:
        ax: Matplotlib 3D axes.
        constellation: Walker constellation.
        path: RoutingPath to draw.
        scale_factor: Earth radius multiplier for normalization.
        ground_stations: Optional ground stations for GS-sat links.
        source_gs: Optional source ground station (fallback: first of ground_stations).
        target_gs: Optional target ground station (fallback: last of ground_stations).
    """
    if not path.path:
        return

    earth_norm = EARTH_RADIUS_KM * scale_factor
    sat_norm = _sat_norm_factor(scale_factor)
    earth_r = 1.0 / scale_factor
    positions = []

    for sat_id in path.path:
        sat = constellation.get_satellite_by_id(sat_id)
        if sat is not None:
            pos = sat.position_eci / sat_norm
            positions.append(pos)

    if len(positions) < 2:
        return

    # Draw ground station uplink/downlink links (kept clear of the Earth).
    if ground_stations and len(ground_stations) >= 1:
        src = source_gs if source_gs is not None else ground_stations[0]
        tgt = target_gs if target_gs is not None else ground_stations[-1]

        first_sat = constellation.get_satellite_by_id(path.path[0])
        if first_sat:
            gs_pos = src.position_ecef() / earth_norm * 1.03
            sat_pos = first_sat.position_eci / sat_norm
            start = _raise_link_from_sphere(gs_pos, sat_pos, earth_r)
            ax.plot(
                [start[0], sat_pos[0]],
                [start[1], sat_pos[1]],
                [start[2], sat_pos[2]],
                color=COLORS["gs_link"],
                linewidth=2.5,
                alpha=0.95,
                linestyle="--",
                zorder=12,
            )

        # Last sat to target GS
        last_sat = constellation.get_satellite_by_id(path.path[-1])
        if last_sat:
            gs_pos = tgt.position_ecef() / earth_norm * 1.03
            sat_pos = last_sat.position_eci / sat_norm
            start = _raise_link_from_sphere(gs_pos, sat_pos, earth_r)
            ax.plot(
                [sat_pos[0], start[0]],
                [sat_pos[1], start[1]],
                [sat_pos[2], start[2]],
                color=COLORS["gs_link"],
                linewidth=2.5,
                alpha=0.95,
                linestyle="--",
                zorder=12,
            )

    positions = np.array(positions)

    # Dark underlay so the route separates cleanly from orbit/ISL clutter.
    ax.plot(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        color="#0B0C10",
        linewidth=5.0,
        alpha=0.85,
        zorder=19,
    )
    ax.plot(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        color=COLORS["routing_path"],
        linewidth=3.2,
        alpha=1.0,
        zorder=20,
    )

    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        c=COLORS["routing_path"],
        s=110,
        edgecolors="#0B0C10",
        linewidths=1.5,
        zorder=21,
    )


def plot_constellation_3d(
    constellation: WalkerConstellation,
    ground_stations: list[GroundStation] | None = None,
    routing_path: RoutingPath | None = None,
    title: str = "LEO Satellite Constellation",
    figsize: tuple[int, int] = (12, 10),
    show_isl: bool = True,
    show_orbits: bool = True,
    elev_angle: float = 25,
    azim_angle: float = 45,
    source_gs: GroundStation | None = None,
    target_gs: GroundStation | None = None,
    ax: Axes3D | None = None,
) -> Figure:
    """Plot complete constellation visualization.

    Parameters:
        constellation: Walker constellation.
        ground_stations: Optional ground stations to show.
        routing_path: Optional routing path to highlight.
        title: Plot title.
        figsize: Figure size.
        show_isl: Whether to show ISL links.
        show_orbits: Whether to show orbital planes.
        elev_angle: Elevation viewing angle (degrees).
        azim_angle: Azimuth viewing angle (degrees).
        source_gs: Optional source ground station for routing links.
        target_gs: Optional target ground station for routing links.
        ax: Optional existing 3D axes to draw into.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig = plt.figure(figsize=figsize, facecolor=COLORS["background"])
        ax = fig.add_subplot(111, projection="3d", facecolor=COLORS["background"])
    else:
        fig = ax.get_figure()

    # Scale factor for normalization (Earth radius multiplier)
    scale_factor = 3.0
    earth_radius_norm = 1.0 / scale_factor  # Earth at same scale as satellites

    # Draw Earth at correct scale
    create_earth_sphere(ax, radius=earth_radius_norm)

    # When a route is shown, dim the background clutter so the path reads cleanly.
    has_route = bool(routing_path and routing_path.path)
    orbit_alpha = 0.15 if has_route else 0.3
    isl_alpha = 0.22 if has_route else 0.5

    # Draw orbits
    if show_orbits:
        for p in range(constellation.config.planes):
            draw_orbit(ax, constellation, p, radius=earth_radius_norm, alpha=orbit_alpha)

    # Draw ISL links
    if show_isl:
        draw_isl_links(ax, constellation, scale_factor=scale_factor, alpha=isl_alpha)

    # Draw satellites
    draw_constellation(ax, constellation, scale_factor=scale_factor)

    # Draw ground stations
    if ground_stations:
        draw_ground_stations(ax, ground_stations, scale_factor=scale_factor)

    # Draw routing path
    if has_route:
        draw_routing_path(
            ax,
            constellation,
            routing_path,
            scale_factor=scale_factor,
            ground_stations=ground_stations,
            source_gs=source_gs,
            target_gs=target_gs,
        )

    # Highlight source/target ground stations in routing mode
    if has_route and ground_stations:
        _highlight_route_endpoints(
            ax,
            ground_stations,
            routing_path,
            scale_factor,
            source_gs=source_gs,
            target_gs=target_gs,
        )

    # Style
    ax.set_xlabel("X", color=COLORS["text"], fontsize=10)
    ax.set_ylabel("Y", color=COLORS["text"], fontsize=10)
    ax.set_zlabel("Z", color=COLORS["text"], fontsize=10)
    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold")

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(COLORS["grid"])
    ax.yaxis.pane.set_edgecolor(COLORS["grid"])
    ax.zaxis.pane.set_edgecolor(COLORS["grid"])
    ax.tick_params(colors=COLORS["text"], labelsize=7)

    ax.view_init(elev=elev_angle, azim=azim_angle)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["satellite"],
               markersize=8, label="Satellite"),
        Line2D([0], [0], color=COLORS["orbit"], linewidth=1, label="Orbit"),
        Line2D([0], [0], color=COLORS["isl_link"], linewidth=1, label="ISL"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=COLORS["ground_station"],
               markersize=10, label="Ground Station"),
    ]
    if routing_path and routing_path.path:
        legend_elements.append(
            Line2D([0], [0], color=COLORS["routing_path"], linewidth=2, label="Route"),
        )
        legend_elements.append(
            Line2D([0], [0], color=COLORS["gs_link"], linewidth=2, linestyle="--", label="GS Uplink/Downlink"),
        )

    ax.legend(
        handles=legend_elements,
        loc="upper left",
        fontsize=9,
        facecolor=COLORS["panel"],
        edgecolor=COLORS["grid"],
        framealpha=0.95,
        labelcolor="#FFFFFF",
    )

    # Metrics overlay
    n_sats = len(constellation.satellites)
    metrics_text = (
        f"Sats: {n_sats}\n"
        f"Planes: {constellation.config.planes}\n"
        f"Alt: {constellation.config.altitude_km:.0f} km"
    )
    fig.text(
        0.02, 0.02, metrics_text,
        fontsize=9,
        fontfamily="monospace",
        color=COLORS["accent"],
        bbox={"boxstyle": "round,pad=0.4", "facecolor": COLORS["panel"], "alpha": 0.85},
    )

    return fig


def _highlight_route_endpoints(
    ax: Axes3D,
    ground_stations: list[GroundStation],
    routing_path: RoutingPath,
    scale_factor: float = 3.0,
    source_gs: GroundStation | None = None,
    target_gs: GroundStation | None = None,
) -> None:
    """Highlight source and target ground stations for routing."""
    if len(routing_path.path) < 2:
        return
    # Only the true endpoints get the star marker so the route reads clearly.
    src = source_gs if source_gs is not None else (ground_stations[0] if ground_stations else None)
    tgt = target_gs if target_gs is not None else (ground_stations[-1] if ground_stations else None)

    earth_norm = EARTH_RADIUS_KM * scale_factor
    for gs in (g for g in (src, tgt) if g is not None):
        pos = gs.position_ecef() / earth_norm
        pos = pos * 1.03
        ax.scatter(
            pos[0], pos[1], pos[2],
            c=COLORS["routing_path"],
            s=260,
            marker="*",
            edgecolors="#FFFFFF",
            linewidths=1.5,
            zorder=15,
        )
        ax.text(
            pos[0], pos[1] + 0.03, pos[2] + 0.06,
            gs.name,
            color="#FFFFFF",
            fontsize=9,
            fontweight="bold",
            ha="center",
            zorder=16,
        )
