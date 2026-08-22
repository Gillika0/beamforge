"""Unit tests for the link budget module.

Covers the Friis equation, free space path loss, SNR, and link viability.
"""

import numpy as np

from beamforge.core.link_budget import (
    C,
    LinkBudget,
    LinkBudgetConfig,
    LinkBudgetResult,
)
from beamforge.core.orbit_mechanics import GroundStation, Satellite


class TestFreeSpacePathLoss:
    """Test FSPL computation."""

    def test_zero_distance_returns_zero(self) -> None:
        assert LinkBudget.free_space_path_loss(0.0, 5.8e9) == 0.0

    def test_known_reference_value(self) -> None:
        # Reference: 1 km at 5.8 GHz
        # FSPL = 20*log10(4*pi*d*f/c)
        fspl = LinkBudget.free_space_path_loss(1000.0, 5.8e9)
        expected = 20.0 * np.log10(4.0 * np.pi * 1000.0 * 5.8e9 / C)
        assert np.isclose(fspl, expected, atol=1e-6)
        assert 100.0 < fspl < 115.0  # ~107.7 dB for 1 km @ 5.8 GHz

    def test_fspl_increases_with_distance(self) -> None:
        near = LinkBudget.free_space_path_loss(100.0, 5.8e9)
        far = LinkBudget.free_space_path_loss(1000.0, 5.8e9)
        assert far > near
        # Distance x10 => FSPL +20 dB
        assert np.isclose(far - near, 20.0, atol=1e-6)

    def test_eirp(self) -> None:
        assert LinkBudget.eirp(30.0, 25.0) == 55.0
        assert LinkBudget.eirp(30.0, 25.0, tx_line_loss_db=2.0) == 53.0


class TestLinkBudget:
    """Test end-to-end link budget computation."""

    def test_default_config(self) -> None:
        config = LinkBudgetConfig()
        assert config.frequency_hz == 5.8e9
        assert config.threshold_db <= 0.0  # realistic sensitivity threshold

    def test_compute_returns_result(self) -> None:
        lb = LinkBudget(LinkBudgetConfig())
        result = lb.compute(distance_km=1200.0)
        assert isinstance(result, LinkBudgetResult)
        assert result.distance_km == 1200.0
        assert result.fspl_db > 100.0
        assert result.received_power_dbm < 0.0
        assert result.eirp_dbm == result.received_power_dbm + result.fspl_db - (
            LinkBudgetConfig().rx_gain_dbi - LinkBudgetConfig().rx_line_loss_db
        )

    def test_leo_link_is_viable(self) -> None:
        # At 1200 km slant range a viable LEO link should have positive margin
        lb = LinkBudget(LinkBudgetConfig())
        result = lb.compute(distance_km=1200.0)
        assert result.is_link_viable
        assert result.link_margin_db > 0.0
        assert result.snr_db > 10.0

    def test_very_long_link_not_viable(self) -> None:
        lb = LinkBudget(LinkBudgetConfig())
        result = lb.compute(distance_km=20000.0)
        assert not result.is_link_viable

    def test_overrides_used(self) -> None:
        lb = LinkBudget(LinkBudgetConfig())
        default_result = lb.compute(distance_km=1200.0)
        boosted = lb.compute(distance_km=1200.0, tx_power_dbm=50.0)
        assert boosted.received_power_dbm > default_result.received_power_dbm

    def test_snr_uses_bandwidth_not_frequency(self) -> None:
        # Doubling the bandwidth must lower SNR by ~3 dB (not depend on carrier)
        lb = LinkBudget(LinkBudgetConfig(bandwidth_hz=1e6))
        narrow = lb.compute(distance_km=1200.0)
        wide = LinkBudget(LinkBudgetConfig(bandwidth_hz=2e6)).compute(1200.0)
        assert np.isclose(narrow.snr_db - wide.snr_db, 10.0 * np.log10(2.0), atol=1e-6)

    def test_compute_ground_to_satellite(self) -> None:
        lb = LinkBudget(LinkBudgetConfig())
        sat = Satellite(satellite_id="P0-S0")
        sat.position_eci = np.array([6921.0, 0.0, 0.0])
        gs = GroundStation(name="Eq", lat_deg=0.0, lon_deg=0.0)
        result = lb.compute_ground_to_satellite(sat, gs, time_s=0.0)
        assert result.distance_km > 0.0
        assert np.isclose(result.distance_km, 6921.0 - 6371.0, atol=1.0)

    def test_compute_isl(self) -> None:
        lb = LinkBudget(LinkBudgetConfig())
        sat1 = Satellite(satellite_id="A")
        sat2 = Satellite(satellite_id="B")
        sat1.position_eci = np.array([6921.0, 0.0, 0.0])
        sat2.position_eci = np.array([0.0, 6921.0, 0.0])
        result = lb.compute_isl(sat1, sat2)
        assert np.isclose(result.distance_km, np.sqrt(2) * 6921.0, atol=1.0)

    def test_margin_vs_distance(self) -> None:
        lb = LinkBudget(LinkBudgetConfig())
        distances = np.array([500.0, 1000.0, 2000.0, 4000.0])
        _, margins = lb.compute_link_margin_vs_distance(distances)
        assert margins.shape == distances.shape
        # Margin decreases monotonically with distance
        assert np.all(np.diff(margins) < 0.0)