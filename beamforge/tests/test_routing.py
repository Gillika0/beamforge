"""Unit tests for the routing module.

Covers Dijkstra/A* pathfinding, graph construction, and handover detection.
"""

import numpy as np
import pytest

from beamforge.core.orbit_mechanics import (
    EARTH_RADIUS_KM,
    GroundStation,
    WalkerConfig,
    WalkerConstellation,
)
from beamforge.core.routing import (
    ISL_MIN_CLEARANCE_KM,
    Algorithm,
    AStarRouter,
    DijkstraRouter,
    RoutingEngine,
    RoutingGraph,
    _segment_clearance_km,
)


@pytest.fixture
def constellation() -> WalkerConstellation:
    return WalkerConstellation(
        WalkerConfig(planes=6, sats_per_plane=12, inclination_deg=53.0, altitude_km=550.0)
    )


@pytest.fixture
def ground_stations() -> tuple[GroundStation, GroundStation]:
    turin = GroundStation(name="Turin", lat_deg=45.07, lon_deg=7.69)
    new_york = GroundStation(name="New York", lat_deg=40.71, lon_deg=-74.01)
    return turin, new_york


class TestRoutingGraph:
    """Test ISL graph construction."""

    def test_graph_contains_all_satellites(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        assert len(graph.adjacency) == len(constellation.satellites)
        for sat in constellation.satellites:
            assert sat.satellite_id in graph.adjacency

    def test_edges_are_symmetric(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        for sat_id, edges in graph.adjacency.items():
            for edge in edges:
                ids = [e.target_id for e in graph.adjacency[edge.target_id]]
                assert sat_id in ids

    def test_edge_latency_is_positive(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        for edges in graph.adjacency.values():
            for edge in edges:
                assert edge.latency_ms > 0.0
                assert edge.distance_km > 0.0

    def test_adjacency_is_connected(self, constellation) -> None:
        # Every satellite must keep its in-plane links (previous/next slot).
        graph = RoutingGraph(constellation)
        for edges in graph.adjacency.values():
            assert len(edges) >= 2

    def test_no_edge_passes_through_earth(self, constellation) -> None:
        # ISL chords that dip into the Earth are physically blocked and must
        # be excluded from the graph.
        graph = RoutingGraph(constellation)
        poses = {s.satellite_id: s.position_eci for s in constellation.satellites}
        for sat_id, edges in graph.adjacency.items():
            for edge in edges:
                clearance = _segment_clearance_km(poses[sat_id], poses[edge.target_id])
                assert clearance >= EARTH_RADIUS_KM + ISL_MIN_CLEARANCE_KM - 1e-6


class TestDijkstraRouter:
    """Test Dijkstra minimum-hop routing."""

    def test_direct_neighbor_path(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        router = DijkstraRouter(graph)

        path = router.find_path("P0-S0", "P0-S1")
        assert path.hop_count == 1
        assert path.path == ["P0-S0", "P0-S1"]
        assert path.visited_nodes >= 1

    def test_invalid_source_returns_empty(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        router = DijkstraRouter(graph)
        path = router.find_path("NOPE", "P0-S1")
        assert path.path == []
        assert path.hop_count == 0

    def test_find_path(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        router = DijkstraRouter(graph)
        path = router.find_path("P0-S0", "P2-S6")
        assert path.path[0] == "P0-S0"
        assert path.path[-1] == "P2-S6"
        assert path.hop_count == len(path.path) - 1
        assert path.hop_count >= 1
        assert path.total_distance_km > 0.0
        assert path.total_latency_ms > 0.0


class TestAStarRouter:
    """Test A* minimum-latency routing."""

    def test_find_path(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        router = AStarRouter(graph)
        path = router.find_path("P0-S0", "P2-S6")
        assert path.path[0] == "P0-S0"
        assert path.path[-1] == "P2-S6"
        assert path.hop_count >= 1

    def test_heuristic_is_admissible(self, constellation) -> None:
        graph = RoutingGraph(constellation)
        router = AStarRouter(graph)
        # h(source, target) must be <= straight-line latency bound
        h = router._heuristic("P0-S0", "P2-S6")
        path = router.find_path("P0-S0", "P2-S6")
        assert h <= path.total_latency_ms + 1e-6


class TestRoutingEngine:
    """Test end-to-end routing between ground stations."""

    def test_route_between_ground_stations(self, constellation, ground_stations) -> None:
        turin, new_york = ground_stations
        engine = RoutingEngine(constellation, algorithm=Algorithm.DIJKSTRA)
        path = engine.route(turin, new_york, time_s=0.0)

        assert len(path.path) >= 2
        assert path.hop_count >= 1
        assert path.total_distance_km > 0.0
        assert path.total_latency_ms > 0.0

    def test_route_path_is_connected(self, constellation, ground_stations) -> None:
        turin, new_york = ground_stations
        engine = RoutingEngine(constellation, algorithm=Algorithm.DIJKSTRA)
        path = engine.route(turin, new_york, time_s=0.0)

        for i in range(len(path.path) - 1):
            ids = [s.satellite_id for s in constellation.satellites]
            assert path.path[i] in ids
            assert path.path[i + 1] in ids

    def test_astar_route_valid(self, constellation, ground_stations) -> None:
        turin, new_york = ground_stations
        engine = RoutingEngine(constellation, algorithm=Algorithm.ASTAR)
        path = engine.route(turin, new_york, time_s=0.0)
        assert path.algorithm == Algorithm.ASTAR
        assert len(path.path) >= 2

    def test_route_with_no_visible_satellite(self, constellation) -> None:
        # A station 89 deg elevation threshold should be extremely hard to satisfy
        engine = RoutingEngine(
            constellation,
            algorithm=Algorithm.DIJKSTRA,
            min_elevation_deg=89.0,
        )
        turin = GroundStation(name="Turin", lat_deg=45.07, lon_deg=7.69)
        new_york = GroundStation(name="New York", lat_deg=40.71, lon_deg=-74.01)
        path = engine.route(turin, new_york, time_s=0.0)
        assert len(path.path) == 0 or path.hop_count == 0

    def test_route_propagates_constellation_once(self, constellation, ground_stations) -> None:
        """route() must advance time consistently without double propagation."""
        turin, new_york = ground_stations
        before = {
            sat.satellite_id: sat.position_eci.copy() for sat in constellation.satellites
        }
        engine = RoutingEngine(constellation, algorithm=Algorithm.DIJKSTRA)
        engine.route(turin, new_york, time_s=60.0)

        # Compare against a fresh constellation propagated once by 60s
        reference = WalkerConstellation(constellation.config)
        reference.propagate(60.0)
        ref_pos = {s.satellite_id: s.position_eci for s in reference.satellites}

        for sat in constellation.satellites:
            assert np.allclose(sat.position_eci, ref_pos[sat.satellite_id], atol=1e-6)
            assert not np.allclose(sat.position_eci, before[sat.satellite_id], atol=1.0)

    def test_handover_detection(self, constellation, ground_stations) -> None:
        turin, _ = ground_stations
        engine = RoutingEngine(constellation, algorithm=Algorithm.DIJKSTRA)

        visible = constellation.visible_satellites(turin, engine.min_elevation_deg, time_s=0.0)
        assert len(visible) > 0
        serving = visible[0][0].satellite_id

        new_sat = engine.detect_handover(turin, serving, time_s=30.0)
        # Should return either None or a valid satellite id
        if new_sat is not None:
            assert new_sat in {
                s.satellite_id for s in constellation.satellites
            }