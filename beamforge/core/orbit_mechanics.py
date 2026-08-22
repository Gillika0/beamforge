"""Orbital mechanics module for LEO satellite constellation simulation.

Implements Walker Delta constellation generation, Keplerian orbital propagation,
and coordinate transforms between ECI (Earth-Centered Inertial) and ECEF
(Earth-Centered, Earth-Fixed) frames.

Mathematical Reference:
    - Keplerian elements: (a, e, i, Ω, ω, ν)
    - ECI position from orbital elements
    - Walker Delta: T/P/F notation
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# Physical constants
EARTH_RADIUS_KM = 6371.0
EARTH_MU_KM3_S2 = 398600.4418  # gravitational parameter km³/s²
EARTH_ROTATION_RATE_DEG_S = 360.9856  # degrees per sidereal day
EARTH_ROTATION_RATE_RAD_S = np.radians(EARTH_ROTATION_RATE_DEG_S)


@dataclass
class OrbitalElements:
    """Keplerian orbital elements.

    Attributes:
        a: Semi-major axis (km).
        e: Eccentricity (0 for circular).
        i: Inclination (degrees).
        omega_capital: Right ascension of ascending node Ω (degrees).
        omega_small: Argument of perigee ω (degrees).
        nu: True anomaly ν (degrees).
    """

    a: float = 6921.0  # km (LEO ~550 km altitude)
    e: float = 0.0
    i: float = 53.0  # degrees
    omega_capital: float = 0.0  # Ω degrees
    omega_small: float = 0.0  # ω degrees
    nu: float = 0.0  # ν degrees


@dataclass
class Satellite:
    """A single satellite with orbital state.

    Attributes:
        satellite_id: Unique identifier (e.g., "P0-S3").
        orbital_elements: Keplerian elements.
        position_eci: Position in ECI frame (km).
        velocity_eci: Velocity in ECI frame (km/s).
        altitude_km: Altitude above Earth surface (km).
    """

    satellite_id: str = ""
    orbital_elements: OrbitalElements = field(default_factory=OrbitalElements)
    position_eci: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    velocity_eci: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    altitude_km: float = 550.0

    def position_ecef(self, time_s: float = 0.0) -> NDArray[np.float64]:
        """Transform ECI position to ECEF frame.

        Parameters:
            time_s: Time since epoch (seconds).

        Returns:
            Position in ECEF frame (km).
        """
        theta = EARTH_ROTATION_RATE_RAD_S * time_s
        rotation = np.array([
            [np.cos(theta), np.sin(theta), 0],
            [-np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ])
        return rotation @ self.position_eci


@dataclass
class GroundStation:
    """Ground station with geodetic coordinates.

    Attributes:
        name: Station name.
        lat_deg: Latitude (degrees, north positive).
        lon_deg: Longitude (degrees, east positive).
        alt_km: Altitude above sea level (km).
    """

    name: str = ""
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    alt_km: float = 0.0

    def position_ecef(self) -> NDArray[np.float64]:
        """Convert geodetic coordinates to ECEF position.

        Uses simple spherical Earth model.

        Returns:
            ECEF position (km).
        """
        lat_rad = np.radians(self.lat_deg)
        lon_rad = np.radians(self.lon_deg)
        r = EARTH_RADIUS_KM + self.alt_km

        x = r * np.cos(lat_rad) * np.cos(lon_rad)
        y = r * np.cos(lat_rad) * np.sin(lon_rad)
        z = r * np.sin(lat_rad)
        return np.array([x, y, z])


class KeplerPropagator:
    """Keplerian orbital propagator.

    Propagates satellite position using Kepler's equation and
    orbital mechanics. Supports circular and elliptical orbits.

    Parameters:
        mu: Gravitational parameter (km³/s²). Default: Earth.
    """

    def __init__(self, mu: float = EARTH_MU_KM3_S2) -> None:
        self.mu = mu

    def propagate(self, elements: OrbitalElements, time_s: float) -> OrbitalElements:
        """Propagate orbital elements by time.

        For circular orbits (e=0), uses mean motion directly.
        For elliptical orbits, solves Kepler's equation iteratively.

        Parameters:
            elements: Initial orbital elements.
            time_s: Propagation time (seconds).

        Returns:
            Updated orbital elements with new true anomaly.
        """
        if elements.e < 1e-10:
            # Circular orbit: simple mean motion
            n = np.sqrt(self.mu / elements.a**3)  # mean motion rad/s
            nu_deg = elements.nu + np.degrees(n * time_s)
            nu_deg = nu_deg % 360.0
            return OrbitalElements(
                a=elements.a,
                e=elements.e,
                i=elements.i,
                omega_capital=elements.omega_capital,
                omega_small=elements.omega_small,
                nu=nu_deg,
            )
        else:
            # Elliptical orbit: solve Kepler's equation
            n = np.sqrt(self.mu / elements.a**3)
            M0 = np.radians(elements.nu)  # initial mean anomaly
            M = M0 + n * time_s

            # Solve Kepler's equation: M = E - e*sin(E)
            E = M
            for _ in range(10):
                E = M + elements.e * np.sin(E)

            # True anomaly from eccentric anomaly
            nu = 2.0 * np.arctan2(
                np.sqrt(1 + elements.e) * np.sin(E / 2),
                np.sqrt(1 - elements.e) * np.cos(E / 2),
            )

            return OrbitalElements(
                a=elements.a,
                e=elements.e,
                i=elements.i,
                omega_capital=elements.omega_capital,
                omega_small=elements.omega_small,
                nu=np.degrees(nu),
            )

    def eci_position(self, elements: OrbitalElements) -> NDArray[np.float64]:
        """Compute ECI position from orbital elements.

        Parameters:
            elements: Orbital elements with true anomaly.

        Returns:
            ECI position vector (km).
        """
        nu_rad = np.radians(elements.nu)
        i_rad = np.radians(elements.i)
        omega_cap_rad = np.radians(elements.omega_capital)
        omega_sm_rad = np.radians(elements.omega_small)

        # Radius in orbital plane
        if elements.e < 1e-10:
            r = elements.a
        else:
            r = elements.a * (1 - elements.e**2) / (1 + elements.e * np.cos(nu_rad))

        # Position in orbital plane
        x_orb = r * np.cos(nu_rad)
        y_orb = r * np.sin(nu_rad)

        # Rotation matrices
        cos_O = np.cos(omega_cap_rad)
        sin_O = np.sin(omega_cap_rad)
        cos_w = np.cos(omega_sm_rad)
        sin_w = np.sin(omega_sm_rad)
        cos_i = np.cos(i_rad)
        sin_i = np.sin(i_rad)

        # ECI transformation
        x = (cos_O * cos_w - sin_O * sin_w * cos_i) * x_orb + \
            (-cos_O * sin_w - sin_O * cos_w * cos_i) * y_orb
        y = (sin_O * cos_w + cos_O * sin_w * cos_i) * x_orb + \
            (-sin_O * sin_w + cos_O * cos_w * cos_i) * y_orb
        z = (sin_w * sin_i) * x_orb + (cos_w * sin_i) * y_orb

        return np.array([x, y, z])

    def orbital_period_s(self, semi_major_axis_km: float) -> float:
        """Compute orbital period.

        Parameters:
            semi_major_axis_km: Semi-major axis (km).

        Returns:
            Orbital period (seconds).
        """
        return 2.0 * np.pi * np.sqrt(semi_major_axis_km**3 / self.mu)


@dataclass
class WalkerConfig:
    """Configuration for Walker Delta constellation.

    Attributes:
        planes: Number of orbital planes (P).
        sats_per_plane: Number of satellites per plane (S).
        inclination_deg: Orbital inclination (degrees).
        altitude_km: Circular orbit altitude (km).
        phasing: Walker phasing parameter F (offset between planes).
    """

    planes: int = 6
    sats_per_plane: int = 12
    inclination_deg: float = 53.0
    altitude_km: float = 550.0
    phasing: int = 1


class WalkerConstellation:
    """Walker Delta constellation generator.

    A Walker Delta constellation is specified by T/P/F where:
        T = total satellites = P × S
        P = number of orbital planes
        F = phasing parameter (inter-plane phase offset)

    Satellite positions within each plane are equally spaced,
    and planes are equally spaced in RAAN.

    Parameters:
        config: WalkerConfig with constellation parameters.
    """

    def __init__(self, config: WalkerConfig) -> None:
        self.config = config
        self.propagator = KeplerPropagator()
        self.satellites: list[Satellite] = []
        self._generate_constellation()

    def _generate_constellation(self) -> None:
        """Generate all satellites in the constellation."""
        self.satellites = []
        a = EARTH_RADIUS_KM + self.config.altitude_km

        # RAAN spacing between planes
        delta_omega = 360.0 / self.config.planes

        # True anomaly spacing within each plane
        delta_nu = 360.0 / self.config.sats_per_plane

        for p in range(self.config.planes):
            omega_capital = p * delta_omega  # RAAN for this plane

            for s in range(self.config.sats_per_plane):
                nu = s * delta_nu + p * self.config.phasing * (delta_nu / self.config.planes)

                elements = OrbitalElements(
                    a=a,
                    e=0.0,  # Circular orbit
                    i=self.config.inclination_deg,
                    omega_capital=omega_capital,
                    omega_small=0.0,
                    nu=nu % 360.0,
                )

                position = self.propagator.eci_position(elements)

                sat = Satellite(
                    satellite_id=f"P{p}-S{s}",
                    orbital_elements=elements,
                    position_eci=position,
                    altitude_km=self.config.altitude_km,
                )
                self.satellites.append(sat)

    def propagate(self, time_s: float) -> None:
        """Propagate all satellites by time.

        Parameters:
            time_s: Propagation time (seconds).
        """
        for sat in self.satellites:
            sat.orbital_elements = self.propagator.propagate(sat.orbital_elements, time_s)
            sat.position_eci = self.propagator.eci_position(sat.orbital_elements)

    def get_positions_eci(self) -> NDArray[np.float64]:
        """Get all satellite positions in ECI frame.

        Returns:
            (N, 3) array of positions in km.
        """
        return np.array([sat.position_eci for sat in self.satellites])

    def get_positions_ecef(self, time_s: float = 0.0) -> NDArray[np.float64]:
        """Get all satellite positions in ECEF frame.

        Parameters:
            time_s: Time since epoch (seconds).

        Returns:
            (N, 3) array of positions in km.
        """
        return np.array([sat.position_ecef(time_s) for sat in self.satellites])

    def get_satellite_by_id(self, sat_id: str) -> Satellite | None:
        """Get satellite by ID.

        Parameters:
            sat_id: Satellite ID (e.g., "P0-S3").

        Returns:
            Satellite if found, None otherwise.
        """
        for sat in self.satellites:
            if sat.satellite_id == sat_id:
                return sat
        return None

    def get_adjacent_satellites(self, sat_id: str) -> list[Satellite]:
        """Get satellites adjacent in the ISL topology.

        Adjacent satellites are:
        - Same plane: ±1 in true anomaly
        - Adjacent planes: same slot index ±1

        Parameters:
            sat_id: Satellite ID.

        Returns:
            List of adjacent satellites.
        """
        parts = sat_id.split("-")
        p = int(parts[0][1:])
        s = int(parts[1][1:])

        adjacent = []

        # Same plane: previous and next
        s_prev = (s - 1) % self.config.sats_per_plane
        s_next = (s + 1) % self.config.sats_per_plane
        adjacent.append(f"P{p}-S{s_prev}")
        adjacent.append(f"P{p}-S{s_next}")

        # Adjacent planes
        p_prev = (p - 1) % self.config.planes
        p_next = (p + 1) % self.config.planes
        adjacent.append(f"P{p_prev}-S{s}")
        adjacent.append(f"P{p_next}-S{s}")

        result = []
        for adj_id in adjacent:
            sat = self.get_satellite_by_id(adj_id)
            if sat is not None:
                result.append(sat)

        return result

    def elevation_angle(
        self, sat_id: str, ground_station: GroundStation, time_s: float = 0.0
    ) -> float:
        """Compute elevation angle from ground station to satellite.

        Parameters:
            sat_id: Satellite ID.
            ground_station: Ground station.
            time_s: Time since epoch (seconds).

        Returns:
            Elevation angle (degrees). Negative if below horizon.
        """
        sat = self.get_satellite_by_id(sat_id)
        if sat is None:
            return -90.0

        sat_pos = sat.position_ecef(time_s)
        gs_pos = ground_station.position_ecef()

        # Vector from ground station to satellite
        los = sat_pos - gs_pos
        distance = np.linalg.norm(los)

        # Unit vector from Earth center to ground station
        gs_hat = gs_pos / np.linalg.norm(gs_pos)

        # Elevation angle
        cos_el = np.dot(los, gs_hat) / distance
        el_rad = np.arcsin(np.clip(cos_el, -1.0, 1.0))

        return float(np.degrees(el_rad))

    def visible_satellites(
        self, ground_station: GroundStation, min_elevation_deg: float = 10.0, time_s: float = 0.0
    ) -> list[tuple[Satellite, float]]:
        """Get satellites visible from a ground station.

        Parameters:
            ground_station: Ground station.
            min_elevation_deg: Minimum elevation angle (degrees).
            time_s: Time since epoch (seconds).

        Returns:
            List of (satellite, elevation_angle) tuples for visible satellites.
        """
        visible = []
        for sat in self.satellites:
            el = self.elevation_angle(sat.satellite_id, ground_station, time_s)
            if el >= min_elevation_deg:
                visible.append((sat, el))
        return visible
