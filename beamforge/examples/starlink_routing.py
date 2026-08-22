"""Starlink LEO Routing Demo.

Pre-configured demo for Starlink-like constellation routing.
Demonstrates Dijkstra vs A* routing and handover visualization.
"""

import sys

from beamforge.core.orbit_mechanics import GroundStation, WalkerConfig, WalkerConstellation
from beamforge.core.routing import Algorithm, RoutingEngine


def _enable_unicode_console() -> None:
    """Reconfigure stdout for UTF-8 so unicode symbols work on Windows."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


_enable_unicode_console()


def run_demo() -> None:
    """Run Starlink routing demo."""
    print("=" * 60)
    print("  Starlink LEO Constellation Routing Demo")
    print("=" * 60)

    # Starlink-like constellation
    config = WalkerConfig(
        planes=6,
        sats_per_plane=12,
        inclination_deg=53.0,
        altitude_km=550.0,
    )

    constellation = WalkerConstellation(config)

    print("\nConstellation Configuration:")
    print(f"  Planes: {config.planes}")
    print(f"  Sats/Plane: {config.sats_per_plane}")
    print(f"  Total satellites: {len(constellation.satellites)}")
    print(f"  Inclination: {config.inclination_deg}°")
    print(f"  Altitude: {config.altitude_km} km")

    # Ground stations
    turin = GroundStation(name="Turin", lat_deg=45.07, lon_deg=7.69)
    paris = GroundStation(name="Paris", lat_deg=48.86, lon_deg=2.35)
    new_york = GroundStation(name="New York", lat_deg=40.71, lon_deg=-74.01)

    print("\nGround Stations:")
    print(f"  Turin: {turin.lat_deg}°N, {turin.lon_deg}°E")
    print(f"  Paris: {paris.lat_deg}°N, {paris.lon_deg}°E")
    print(f"  New York: {new_york.lat_deg}°N, {new_york.lon_deg}°E")

    # Find visible satellites
    print("\nVisible Satellites from Turin (elevation > 10°):")
    visible_turin = constellation.visible_satellites(turin, min_elevation_deg=10.0)
    for sat, el in visible_turin[:5]:
        print(f"  {sat.satellite_id}: elevation {el:.1f}°")
    if len(visible_turin) > 5:
        print(f"  ... and {len(visible_turin) - 5} more")

    # Dijkstra routing
    print("\n--- Dijkstra Routing (Minimize Hops) ---")
    dijkstra_engine = RoutingEngine(
        constellation,
        algorithm=Algorithm.DIJKSTRA,
        processing_delay_ms=5.0,
    )

    path_dijkstra = dijkstra_engine.route(turin, new_york, time_s=0.0)
    print("  Turin → New York:")
    print(f"    Path: {' → '.join(path_dijkstra.path)}")
    print(f"    Hops: {path_dijkstra.hop_count}")
    print(f"    Distance: {path_dijkstra.total_distance_km:.0f} km")
    print(f"    Latency: {path_dijkstra.total_latency_ms:.1f} ms")
    print(f"    Nodes explored: {path_dijkstra.visited_nodes}")

    # A* routing
    print("\n--- A* Routing (Minimize Latency) ---")
    astar_engine = RoutingEngine(
        constellation,
        algorithm=Algorithm.ASTAR,
        processing_delay_ms=5.0,
    )

    path_astar = astar_engine.route(turin, new_york, time_s=0.0)
    print("  Turin → New York:")
    print(f"    Path: {' → '.join(path_astar.path)}")
    print(f"    Hops: {path_astar.hop_count}")
    print(f"    Distance: {path_astar.total_distance_km:.0f} km")
    print(f"    Latency: {path_astar.total_latency_ms:.1f} ms")
    print(f"    Nodes explored: {path_astar.visited_nodes}")

    # Compare algorithms
    print("\n--- Algorithm Comparison ---")
    print(f"  {'Metric':<20} {'Dijkstra':>12} {'A*':>12}")
    print(f"  {'-'*44}")
    print(f"  {'Hop count':<20} {path_dijkstra.hop_count:>12} {path_astar.hop_count:>12}")
    print(f"  {'Distance (km)':<20} {path_dijkstra.total_distance_km:>12.0f} {path_astar.total_distance_km:>12.0f}")
    print(f"  {'Latency (ms)':<20} {path_dijkstra.total_latency_ms:>12.1f} {path_astar.total_latency_ms:>12.1f}")
    print(f"  {'Nodes explored':<20} {path_dijkstra.visited_nodes:>12} {path_astar.visited_nodes:>12}")

    # Simulate handover
    print("\n--- Handover Simulation ---")
    print("  Simulating satellite handover for Turin ground station...")
    print("  Time (s) | Serving Sat | Elevation | Handover")
    print("  " + "-" * 55)

    current_sat_id = visible_turin[0][0].satellite_id if visible_turin else "None"

    for t in range(0, 300, 30):
        visible = constellation.visible_satellites(turin, min_elevation_deg=10.0, time_s=t)

        if visible:
            _, best_el = max(visible, key=lambda x: x[1])

            # Check for handover
            new_sat = dijkstra_engine.detect_handover(
                turin, current_sat_id, time_s=t, time_step_s=30.0
            )

            handover = ""
            if new_sat is not None:
                current_sat_id = new_sat
                handover = f"→ {new_sat}"

            print(f"  {t:>7} s | {current_sat_id:<11} | {best_el:>8.1f}° | {handover}")
        else:
            print(f"  {t:>7} s | {'No sat':<11} | {'---':>8} | ---")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
