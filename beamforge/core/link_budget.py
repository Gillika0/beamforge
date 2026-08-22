"""Link budget module for satellite communication analysis.

Implements the Friis transmission equation and free space path loss
computation for ground-to-satellite and inter-satellite links.

Mathematical Reference:
    P_r = P_t + G_t + G_r - FSPL
    FSPL = 20·log₁₀(4π·d·f/c)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beamforge.core.orbit_mechanics import GroundStation, Satellite

# Physical constants
C = 299_792_458.0  # speed of light m/s


@dataclass
class LinkBudgetConfig:
    """Configuration for link budget analysis.

    Attributes:
        frequency_hz: Carrier frequency (Hz).
        tx_power_dbm: Transmitter output power (dBm).
        tx_gain_dbi: Transmitter antenna gain (dBi).
        rx_gain_dbi: Receiver antenna gain (dBi).
        tx_line_loss_db: Transmitter line loss (dB).
        rx_line_loss_db: Receiver line loss (dB).
        noise_figure_db: Receiver noise figure (dB).
        threshold_db: Minimum required received power (dBm).
    """

    frequency_hz: float = 5.8e9
    bandwidth_hz: float = 5e6
    tx_power_dbm: float = 40.0
    tx_gain_dbi: float = 30.0
    rx_gain_dbi: float = 25.0
    tx_line_loss_db: float = 0.5
    rx_line_loss_db: float = 0.5
    noise_figure_db: float = 3.0
    threshold_db: float = -95.0


@dataclass
class LinkBudgetResult:
    """Result of link budget computation.

    Attributes:
        distance_km: Path distance (km).
        fspl_db: Free space path loss (dB).
        received_power_dbm: Received power (dBm).
        link_margin_db: Link margin (dB) = received - threshold.
        is_link_viable: True if link margin > 0.
        snr_db: Signal-to-noise ratio (dB).
        eirp_dbm: Effective isotropic radiated power (dBm).
    """

    distance_km: float = 0.0
    fspl_db: float = 0.0
    received_power_dbm: float = 0.0
    link_margin_db: float = 0.0
    is_link_viable: bool = False
    snr_db: float = 0.0
    eirp_dbm: float = 0.0


class LinkBudget:
    """Link budget calculator using Friis transmission equation.

    The Friis equation in dB form:
        P_r(dBm) = P_t(dBm) + G_t(dBi) + G_r(dBi) - L_tx(dB) - L_rx(dB) - FSPL(dB)

    Free Space Path Loss:
        FSPL(dB) = 20·log₁₀(4π·d·f/c)

    Parameters:
        config: LinkBudgetConfig with link parameters.
    """

    def __init__(self, config: LinkBudgetConfig) -> None:
        self.config = config

    @staticmethod
    def free_space_path_loss(distance_m: float, frequency_hz: float) -> float:
        """Compute Free Space Path Loss (FSPL).

        FSPL = (4π·d·f/c)²

        Parameters:
            distance_m: Path distance (meters).
            frequency_hz: Carrier frequency (Hz).

        Returns:
            FSPL in dB.
        """
        if distance_m <= 0:
            return 0.0

        wavelength = C / frequency_hz
        fspl_linear = (4.0 * np.pi * distance_m / wavelength) ** 2
        return float(20.0 * np.log10(fspl_linear) / 2.0)

    @staticmethod
    def eirp(tx_power_dbm: float, tx_gain_dbi: float, tx_line_loss_db: float = 0.0) -> float:
        """Compute Effective Isotropic Radiated Power (EIRP).

        EIRP = P_t + G_t - L_tx

        Parameters:
            tx_power_dbm: Transmitter power (dBm).
            tx_gain_dbi: Transmitter antenna gain (dBi).
            tx_line_loss_db: Transmitter line loss (dB).

        Returns:
            EIRP in dBm.
        """
        return tx_power_dbm + tx_gain_dbi - tx_line_loss_db

    def compute(
        self,
        distance_km: float,
        tx_power_dbm: float | None = None,
        tx_gain_dbi: float | None = None,
        rx_gain_dbi: float | None = None,
    ) -> LinkBudgetResult:
        """Compute link budget for a given distance.

        Parameters:
            distance_km: Path distance (km).
            tx_power_dbm: Override transmitter power (dBm).
            tx_gain_dbi: Override transmitter gain (dBi).
            rx_gain_dbi: Override receiver gain (dBi).

        Returns:
            LinkBudgetResult with all computed metrics.
        """
        p_t = tx_power_dbm if tx_power_dbm is not None else self.config.tx_power_dbm
        g_t = tx_gain_dbi if tx_gain_dbi is not None else self.config.tx_gain_dbi
        g_r = rx_gain_dbi if rx_gain_dbi is not None else self.config.rx_gain_dbi

        distance_m = distance_km * 1000.0

        # EIRP
        eirp_val = self.eirp(p_t, g_t, self.config.tx_line_loss_db)

        # FSPL
        fspl = self.free_space_path_loss(distance_m, self.config.frequency_hz)

        # Received power
        p_r = eirp_val + g_r - self.config.rx_line_loss_db - fspl

        # Link margin
        margin = p_r - self.config.threshold_db

        # SNR using thermal noise floor: k·T·B with T=290K
        # Noise power (dBm) = -174 dBm/Hz + 10·log10(B) + NF
        noise_power_dbm = -174.0 + 10.0 * np.log10(self.config.bandwidth_hz) + self.config.noise_figure_db
        snr = p_r - noise_power_dbm

        return LinkBudgetResult(
            distance_km=distance_km,
            fspl_db=fspl,
            received_power_dbm=p_r,
            link_margin_db=margin,
            is_link_viable=margin > 0,
            snr_db=snr,
            eirp_dbm=eirp_val,
        )

    def compute_ground_to_satellite(
        self,
        satellite: Satellite,
        ground_station: GroundStation,
        time_s: float = 0.0,
    ) -> LinkBudgetResult:
        """Compute link budget for ground station to satellite link.

        Parameters:
            satellite: Target satellite.
            ground_station: Ground station.
            time_s: Time since epoch (seconds).

        Returns:
            LinkBudgetResult with link metrics.
        """
        sat_pos = satellite.position_ecef(time_s)
        gs_pos = ground_station.position_ecef()

        distance_km = np.linalg.norm(sat_pos - gs_pos)

        return self.compute(distance_km)

    def compute_isl(
        self,
        sat1: Satellite,
        sat2: Satellite,
    ) -> LinkBudgetResult:
        """Compute link budget for inter-satellite link.

        Parameters:
            sat1: First satellite.
            sat2: Second satellite.

        Returns:
            LinkBudgetResult with link metrics.
        """
        distance_km = np.linalg.norm(sat1.position_eci - sat2.position_eci)

        return self.compute(distance_km)

    def compute_link_margin_vs_distance(
        self,
        distances_km: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute link margin as a function of distance.

        Parameters:
            distances_km: Array of distances (km).

        Returns:
            Tuple of (distances_km, link_margin_db) arrays.
        """
        margins = np.zeros_like(distances_km, dtype=np.float64)

        for i, d in enumerate(distances_km):
            result = self.compute(float(d))
            margins[i] = result.link_margin_db

        return distances_km, margins
