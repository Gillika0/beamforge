"""Unit tests for orbit mechanics module.

Tests Keplerian propagation, Walker constellation generation,
and coordinate transforms.
"""

import numpy as np

from beamforge.core.orbit_mechanics import (
    EARTH_RADIUS_KM,
    GroundStation,
    KeplerPropagator,
    OrbitalElements,
    Satellite,
    WalkerConfig,
    WalkerConstellation,
)


class TestOrbitalElements:
    """Test OrbitalElements dataclass."""

    def test_default_elements(self) -> None:
        elements = OrbitalElements()
        assert elements.a == 6921.0
        assert elements.e == 0.0
        assert elements.i == 53.0

    def test_circular_orbit(self) -> None:
        elements = OrbitalElements(a=6921.0, e=0.0, i=53.0)
        assert elements.e == 0.0


class TestKeplerPropagator:
    """Test Keplerian orbital propagation."""

    def test_circular_propagation(self) -> None:
        propagator = KeplerPropagator()
        elements = OrbitalElements(a=6921.0, e=0.0, i=53.0, nu=0.0)

        # Propagate for 1 second
        new_elements = propagator.propagate(elements, time_s=1.0)

        # True anomaly should increase
        assert new_elements.nu > elements.nu
        assert new_elements.a == elements.a
        assert new_elements.e == elements.e

    def test_orbital_period(self) -> None:
        propagator = KeplerPropagator()
        period = propagator.orbital_period_s(6921.0)

        # LEO period should be ~90-100 minutes
        assert 3000 < period < 7000

    def test_eci_position_circular(self) -> None:
        propagator = KeplerPropagator()
        elements = OrbitalElements(a=6921.0, e=0.0, i=0.0, nu=0.0)

        pos = propagator.eci_position(elements)

        # Position magnitude should be approximately semi-major axis
        assert abs(np.linalg.norm(pos) - 6921.0) < 1.0

    def test_eci_position_inclined(self) -> None:
        propagator = KeplerPropagator()
        elements = OrbitalElements(a=6921.0, e=0.0, i=53.0, nu=0.0)

        pos = propagator.eci_position(elements)
        assert pos.shape == (3,)

        # Magnitude should still be semi-major axis
        assert abs(np.linalg.norm(pos) - 6921.0) < 1.0


class TestGroundStation:
    """Test GroundStation coordinates."""

    def test_turin_position(self) -> None:
        gs = GroundStation(name="Turin", lat_deg=45.07, lon_deg=7.69)
        pos = gs.position_ecef()

        # Magnitude should be approximately Earth radius
        assert abs(np.linalg.norm(pos) - EARTH_RADIUS_KM) < 10.0

    def test_equator_position(self) -> None:
        gs = GroundStation(name="Equator", lat_deg=0.0, lon_deg=0.0)
        pos = gs.position_ecef()

        # At equator/prime meridian, z should be ~0
        assert abs(pos[2]) < 1.0
        # x should be approximately Earth radius
        assert abs(pos[0] - EARTH_RADIUS_KM) < 1.0


class TestSatellite:
    """Test Satellite dataclass."""

    def test_satellite_creation(self) -> None:
        sat = Satellite(
            satellite_id="P0-S0",
            altitude_km=550.0,
        )
        assert sat.satellite_id == "P0-S0"
        assert sat.altitude_km == 550.0

    def test_position_ecef(self) -> None:
        sat = Satellite(
            satellite_id="P0-S0",
            orbital_elements=OrbitalElements(a=6921.0, e=0.0, i=0.0, nu=0.0),
        )
        sat.position_eci = np.array([6921.0, 0.0, 0.0])

        pos_ecef = sat.position_ecef(time_s=0.0)
        # At t=0, ECI = ECEF
        assert np.allclose(pos_ecef, sat.position_eci, atol=1.0)


class TestWalkerConstellation:
    """Test Walker Delta constellation generation."""

    def test_constellation_creation(self) -> None:
        config = WalkerConfig(
            planes=6,
            sats_per_plane=12,
            inclination_deg=53.0,
            altitude_km=550.0,
        )
        constellation = WalkerConstellation(config)

        # Total satellites = planes * sats_per_plane
        assert len(constellation.satellites) == 72

    def test_satellite_ids(self) -> None:
        config = WalkerConfig(planes=2, sats_per_plane=3)
        constellation = WalkerConstellation(config)

        ids = [sat.satellite_id for sat in constellation.satellites]
        assert "P0-S0" in ids
        assert "P0-S1" in ids
        assert "P0-S2" in ids
        assert "P1-S0" in ids
        assert "P1-S1" in ids
        assert "P1-S2" in ids

    def test_satellite_positions(self) -> None:
        config = WalkerConfig(planes=2, sats_per_plane=3, altitude_km=550.0)
        constellation = WalkerConstellation(config)

        positions = constellation.get_positions_eci()
        assert positions.shape == (6, 3)

        # All positions should be at approximately the same altitude
        for pos in positions:
            assert abs(np.linalg.norm(pos) - (EARTH_RADIUS_KM + 550.0)) < 1.0

    def test_adjacent_satellites(self) -> None:
        config = WalkerConfig(planes=3, sats_per_plane=4)
        constellation = WalkerConstellation(config)

        adjacent = constellation.get_adjacent_satellites("P0-S0")
        adjacent_ids = [sat.satellite_id for sat in adjacent]

        # Should have 4 adjacent satellites
        assert len(adjacent) == 4
        # Same plane: P0-S3 (wrapping) and P0-S1
        assert "P0-S1" in adjacent_ids
        assert "P0-S3" in adjacent_ids
        # Adjacent planes: P1-S0 and P2-S0
        assert "P1-S0" in adjacent_ids
        assert "P2-S0" in adjacent_ids

    def test_elevation_angle(self) -> None:
        config = WalkerConfig(planes=1, sats_per_plane=1, altitude_km=550.0)
        constellation = WalkerConstellation(config)

        gs = GroundStation(name="Equator", lat_deg=0.0, lon_deg=0.0)

        # Satellite should be visible when above
        el = constellation.elevation_angle("P0-S0", gs, time_s=0.0)
        # Elevation angle should be finite
        assert np.isfinite(el)

    def test_propagation(self) -> None:
        config = WalkerConfig(planes=1, sats_per_plane=1, altitude_km=550.0)
        constellation = WalkerConstellation(config)

        initial_pos = constellation.satellites[0].position_eci.copy()

        # Propagate for 60 seconds
        constellation.propagate(time_s=60.0)

        # Position should have changed
        assert not np.allclose(constellation.satellites[0].position_eci, initial_pos, atol=1.0)


class TestWalkerConfig:
    """Test WalkerConfig dataclass."""

    def test_default_config(self) -> None:
        config = WalkerConfig()
        assert config.planes == 6
        assert config.sats_per_plane == 12
        assert config.inclination_deg == 53.0
        assert config.altitude_km == 550.0
