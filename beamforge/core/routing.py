"""Routing module for inter-satellite link (ISL) network.

Implements graph-based routing algorithms on LEO constellation topology:
    - Dijkstra: Minimize hop count
    - A*: Minimize latency (distance/c + processing_delay)

Supports elevation angle filtering and handover detection with hysteresis.

Complexity Analysis:
    Dijkstra: O((V + E) log V) with binary heap
    A*: O((V + E) log V) with admissible heuristic
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from beamforge.core.orbit_mechanics import (
    EARTH_RADIUS_KM,
    GroundStation,
    Satellite,
    WalkerConstellation,
)

# Speed of light
C_KM_S = 299792.458  # km/s

# Minimum altitude clearance above the surface for a valid ISL chord (km).
# Cross-plane links between far-apart satellites can otherwise dip through
# the Earth, which is physically blocked by the planet.
ISL_MIN_CLEARANCE_KM = 50.0


def _segment_clearance_km(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    earth_radius_km: float = EARTH_RADIUS_KM,
) -> float:
    """Closest-approach distance of segment [a, b] from the Earth's center."""
    d = b - a
    dd = float(np.dot(d, d))
    if dd < 1e-12:
        return float(np.linalg.norm(a))
    t = float(np.clip(-float(np.dot(a, d)) / dd, 0.0, 1.0))
    return float(np.linalg.norm(a + t * d))


class Algorithm(Enum):
    """Supported routing algorithms."""

    DIJKSTRA = "dijkstra"
    ASTAR = "astar"


@dataclass
class RoutingEdge:
    """An edge in the ISL graph.

    Attributes:
        source_id: Source satellite ID.
        target_id: Target satellite ID.
        distance_km: Physical distance between satellites (km).
        latency_ms: One-way propagation latency (ms).
        is_active: Whether the link is currently active.
    """

    source_id: str = ""
    target_id: str = ""
    distance_km: float = 0.0
    latency_ms: float = 0.0
    is_active: bool = True


@dataclass
class RoutingPath:
    """A computed routing path.

    Attributes:
        algorithm: Algorithm used.
        path: List of satellite IDs in order.
        total_distance_km: Total path distance.
        total_latency_ms: Total path latency.
        hop_count: Number of hops.
        visited_nodes: Number of nodes explored during search.
    """

    algorithm: Algorithm = Algorithm.DIJKSTRA
    path: list[str] = field(default_factory=list)
    total_distance_km: float = 0.0
    total_latency_ms: float = 0.0
    hop_count: int = 0
    visited_nodes: int = 0


class RoutingGraph:
    """Graph representation of the ISL network.

    Maintains adjacency list with edge weights for routing algorithms.

    Parameters:
        constellation: WalkerConstellation for satellite positions.
        processing_delay_ms: Processing delay per hop (ms).
    """

    def __init__(
        self,
        constellation: WalkerConstellation,
        processing_delay_ms: float = 5.0,
    ) -> None:
        self.constellation = constellation
        self.processing_delay_ms = processing_delay_ms
        self.adjacency: dict[str, list[RoutingEdge]] = {}
        self._build_graph()

    def _build_graph(self) -> None:
        """Build adjacency list from constellation topology."""
        self.adjacency = {}

        for sat in self.constellation.satellites:
            self.adjacency[sat.satellite_id] = []

            adjacent_sats = self.constellation.get_adjacent_satellites(sat.satellite_id)
            for adj_sat in adjacent_sats:
                # Check if edge already exists (avoid duplicates)
                existing = [
                    e for e in self.adjacency[sat.satellite_id] if e.target_id == adj_sat.satellite_id
                ]
                if existing:
                    continue

                # Drop ISLs whose line of sight is occluded by the Earth.
                if _segment_clearance_km(sat.position_eci, adj_sat.position_eci) < (
                    EARTH_RADIUS_KM + ISL_MIN_CLEARANCE_KM
                ):
                    continue

                distance = np.linalg.norm(sat.position_eci - adj_sat.position_eci)
                latency_ms = (distance / C_KM_S) * 1000.0 + self.processing_delay_ms

                edge = RoutingEdge(
                    source_id=sat.satellite_id,
                    target_id=adj_sat.satellite_id,
                    distance_km=distance,
                    latency_ms=latency_ms,
                    is_active=True,
                )
                self.adjacency[sat.satellite_id].append(edge)

                # Add reverse edge
                reverse_edge = RoutingEdge(
                    source_id=adj_sat.satellite_id,
                    target_id=sat.satellite_id,
                    distance_km=distance,
                    latency_ms=latency_ms,
                    is_active=True,
                )
                if adj_sat.satellite_id not in self.adjacency:
                    self.adjacency[adj_sat.satellite_id] = []
                self.adjacency[adj_sat.satellite_id].append(reverse_edge)

    def update_link_states(self, time_s: float, ground_stations: list[GroundStation] | None = None) -> None:
        """Update link states based on satellite positions.

        Parameters:
            time_s: Current simulation time (seconds).
            ground_stations: Optional list for elevation filtering.
        """
        self.constellation.propagate(time_s)

        # Rebuild graph with updated positions
        self._build_graph()

    def get_satellite_position(self, sat_id: str) -> NDArray[np.float64] | None:
        """Get satellite position by ID.

        Parameters:
            sat_id: Satellite ID.

        Returns:
            Position vector (km) or None.
        """
        sat = self.constellation.get_satellite_by_id(sat_id)
        return sat.position_eci if sat is not None else None


class DijkstraRouter:
    """Dijkstra's algorithm for minimum hop count routing.

    Complexity: O((V + E) log V) with binary heap.

    Parameters:
        graph: RoutingGraph.
    """

    def __init__(self, graph: RoutingGraph) -> None:
        self.graph = graph

    def find_path(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 20,
    ) -> RoutingPath:
        """Find shortest path by hop count.

        Parameters:
            source_id: Source satellite ID.
            target_id: Target satellite ID.
            max_hops: Maximum number of hops.

        Returns:
            RoutingPath with the computed path.
        """
        if source_id not in self.graph.adjacency:
            return RoutingPath(algorithm=Algorithm.DIJKSTRA)
        if target_id not in self.graph.adjacency:
            return RoutingPath(algorithm=Algorithm.DIJKSTRA)

        # Min-heap: (hops, node_id)
        heap: list[tuple[int, str]] = [(0, source_id)]
        distances: dict[str, int] = {source_id: 0}
        predecessors: dict[str, str | None] = {source_id: None}
        visited: set[str] = set()
        visited_count = 0

        while heap:
            current_hops, current_id = heapq.heappop(heap)

            if current_id in visited:
                continue
            visited.add(current_id)
            visited_count += 1

            if current_id == target_id:
                break

            if current_hops >= max_hops:
                continue

            for edge in self.graph.adjacency.get(current_id, []):
                if not edge.is_active:
                    continue
                if edge.target_id in visited:
                    continue

                new_hops = current_hops + 1
                if new_hops < distances.get(edge.target_id, float("inf")):
                    distances[edge.target_id] = new_hops
                    predecessors[edge.target_id] = current_id
                    heapq.heappush(heap, (new_hops, edge.target_id))

        # Reconstruct path
        path = []
        current = target_id
        while current is not None:
            path.append(current)
            current = predecessors.get(current)
        path.reverse()

        if not path or path[0] != source_id:
            return RoutingPath(
                algorithm=Algorithm.DIJKSTRA,
                visited_nodes=visited_count,
            )

        # Compute total metrics
        total_distance = 0.0
        total_latency = 0.0
        for i in range(len(path) - 1):
            for edge in self.graph.adjacency.get(path[i], []):
                if edge.target_id == path[i + 1]:
                    total_distance += edge.distance_km
                    total_latency += edge.latency_ms
                    break

        return RoutingPath(
            algorithm=Algorithm.DIJKSTRA,
            path=path,
            total_distance_km=total_distance,
            total_latency_ms=total_latency,
            hop_count=len(path) - 1,
            visited_nodes=visited_count,
        )


class AStarRouter:
    """A* algorithm for minimum latency routing.

    Uses Euclidean distance / c as heuristic (admissible for latency minimization).

    Complexity: O((V + E) log V) with binary heap.

    Parameters:
        graph: RoutingGraph.
    """

    def __init__(self, graph: RoutingGraph) -> None:
        self.graph = graph

    def _heuristic(self, node_id: str, target_id: str) -> float:
        """Admissible heuristic: Euclidean distance / c.

        Parameters:
            node_id: Current node.
            target_id: Target node.

        Returns:
            Estimated latency (ms) to target.
        """
        pos1 = self.graph.get_satellite_position(node_id)
        pos2 = self.graph.get_satellite_position(target_id)

        if pos1 is None or pos2 is None:
            return 0.0

        distance_km = np.linalg.norm(pos1 - pos2)
        return (distance_km / C_KM_S) * 1000.0

    def find_path(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 20,
    ) -> RoutingPath:
        """Find minimum latency path.

        Parameters:
            source_id: Source satellite ID.
            target_id: Target satellite ID.
            max_hops: Maximum number of hops.

        Returns:
            RoutingPath with the computed path.
        """
        if source_id not in self.graph.adjacency:
            return RoutingPath(algorithm=Algorithm.ASTAR)
        if target_id not in self.graph.adjacency:
            return RoutingPath(algorithm=Algorithm.ASTAR)

        # Min-heap: (f_score, node_id)
        h0 = self._heuristic(source_id, target_id)
        heap: list[tuple[float, str]] = [(h0, source_id)]
        g_scores: dict[str, float] = {source_id: 0.0}
        predecessors: dict[str, str | None] = {source_id: None}
        visited: set[str] = set()
        visited_count = 0
        hop_count: dict[str, int] = {source_id: 0}

        while heap:
            _, current_id = heapq.heappop(heap)

            if current_id in visited:
                continue
            visited.add(current_id)
            visited_count += 1

            if current_id == target_id:
                break

            if hop_count.get(current_id, 0) >= max_hops:
                continue

            for edge in self.graph.adjacency.get(current_id, []):
                if not edge.is_active:
                    continue
                if edge.target_id in visited:
                    continue

                tentative_g = g_scores[current_id] + edge.latency_ms

                if tentative_g < g_scores.get(edge.target_id, float("inf")):
                    g_scores[edge.target_id] = tentative_g
                    predecessors[edge.target_id] = current_id
                    hop_count[edge.target_id] = hop_count.get(current_id, 0) + 1
                    f_score = tentative_g + self._heuristic(edge.target_id, target_id)
                    heapq.heappush(heap, (f_score, edge.target_id))

        # Reconstruct path
        path = []
        current = target_id
        while current is not None:
            path.append(current)
            current = predecessors.get(current)
        path.reverse()

        if not path or path[0] != source_id:
            return RoutingPath(
                algorithm=Algorithm.ASTAR,
                visited_nodes=visited_count,
            )

        total_distance = 0.0
        total_latency = 0.0
        for i in range(len(path) - 1):
            for edge in self.graph.adjacency.get(path[i], []):
                if edge.target_id == path[i + 1]:
                    total_distance += edge.distance_km
                    total_latency += edge.latency_ms
                    break

        return RoutingPath(
            algorithm=Algorithm.ASTAR,
            path=path,
            total_distance_km=total_distance,
            total_latency_ms=total_latency,
            hop_count=len(path) - 1,
            visited_nodes=visited_count,
        )


class RoutingEngine:
    """High-level routing engine with handover support.

    Manages routing between ground stations through the constellation,
    with hysteresis margin to prevent ping-pong handovers.

    Parameters:
        constellation: WalkerConstellation.
        algorithm: Routing algorithm to use.
        min_elevation_deg: Minimum elevation angle for ground-satellite link.
        processing_delay_ms: Processing delay per hop (ms).
        hysteresis_margin_db: Hysteresis margin for handover (dB).
    """

    def __init__(
        self,
        constellation: WalkerConstellation,
        algorithm: Algorithm = Algorithm.DIJKSTRA,
        min_elevation_deg: float = 10.0,
        processing_delay_ms: float = 5.0,
        hysteresis_margin_db: float = 3.0,
    ) -> None:
        self.constellation = constellation
        self.algorithm = algorithm
        self.min_elevation_deg = min_elevation_deg
        self.processing_delay_ms = processing_delay_ms
        self.hysteresis_margin_db = hysteresis_margin_db

        self.graph = RoutingGraph(constellation, processing_delay_ms)
        self._dijkstra = DijkstraRouter(self.graph)
        self._astar = AStarRouter(self.graph)

    def find_best_ground_station_satellite(
        self,
        ground_station: GroundStation,
        time_s: float = 0.0,
    ) -> tuple[Satellite, float] | None:
        """Find the best satellite for a ground station.

        Selects satellite with highest elevation angle above threshold.

        Parameters:
            ground_station: Ground station.
            time_s: Time since epoch (seconds).

        Returns:
            Tuple of (satellite, elevation_angle) or None.
        """
        visible = self.constellation.visible_satellites(
            ground_station, self.min_elevation_deg, time_s
        )

        if not visible:
            return None

        # Return satellite with highest elevation
        best = max(visible, key=lambda x: x[1])
        return best

    def route(
        self,
        source_gs: GroundStation,
        target_gs: GroundStation,
        time_s: float = 0.0,
    ) -> RoutingPath:
        """Route between two ground stations through the constellation.

        Parameters:
            source_gs: Source ground station.
            target_gs: Target ground station.
            time_s: Time since epoch (seconds).

        Returns:
            RoutingPath with the computed route.
        """
        # Update constellation state (propagate exactly once)
        self.constellation.propagate(time_s)
        self.graph._build_graph()

        # Find source and target satellites
        source_sat = self.find_best_ground_station_satellite(source_gs, time_s)
        target_sat = self.find_best_ground_station_satellite(target_gs, time_s)

        if source_sat is None or target_sat is None:
            return RoutingPath(algorithm=self.algorithm)

        source_id = source_sat[0].satellite_id
        target_id = target_sat[0].satellite_id

        # Route through constellation
        if self.algorithm == Algorithm.DIJKSTRA:
            return self._dijkstra.find_path(source_id, target_id)
        else:
            return self._astar.find_path(source_id, target_id)

    def detect_handover(
        self,
        ground_station: GroundStation,
        current_sat_id: str,
        time_s: float,
        time_step_s: float = 10.0,
    ) -> str | None:
        """Detect if handover should occur.

        Uses hysteresis margin to prevent ping-pong effect.

        Parameters:
            ground_station: Ground station.
            current_sat_id: Current serving satellite ID.
            time_s: Current time (seconds).
            time_step_s: Time step for prediction (seconds).

        Returns:
            New satellite ID if handover needed, None otherwise.
        """
        current_el = self.constellation.elevation_angle(
            current_sat_id, ground_station, time_s
        )

        # Find best satellite at current time
        best_current = self.find_best_ground_station_satellite(ground_station, time_s)
        if best_current is None:
            return None

        best_sat, best_el = best_current

        # Check if new satellite is significantly better (hysteresis)
        if best_sat.satellite_id != current_sat_id and best_el > current_el + self.hysteresis_margin_db:
            return best_sat.satellite_id

        return None
