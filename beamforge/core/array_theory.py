"""Array theory module for phased array antenna simulation.

Implements Uniform Linear Array (ULA) and Uniform Planar Array (UPA)
with vectorized NumPy computations for array factor, steering vectors,
beamwidth estimation, grating lobe detection, and side lobe level calculation.

Mathematical Reference:
    AF(θ,φ) = Σ w_n · e^(j·k·(x_n·sinθ·cosφ + y_n·sinθ·sinφ + z_n·cosθ))
    where k = 2π/λ is the wavenumber.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray


class ArrayType(Enum):
    """Supported antenna array geometries."""

    ULA = "ULA"
    UPA = "UPA"


@dataclass
class ArrayConfig:
    """Configuration parameters for an antenna array.

    Attributes:
        array_type: Geometry type (ULA or UPA).
        frequency_hz: Operating frequency in Hz.
        nx: Number of elements along x-axis.
        ny: Number of elements along y-axis (1 for ULA).
        spacing_lambda: Element spacing in wavelengths (d/λ).
        steering_theta_deg: Steering angle theta in degrees (0 = broadside).
        steering_phi_deg: Steering angle phi in degrees.
    """

    array_type: ArrayType = ArrayType.UPA
    frequency_hz: float = 5.8e9
    nx: int = 8
    ny: int = 8
    spacing_lambda: float = 0.5
    steering_theta_deg: float = 0.0
    steering_phi_deg: float = 0.0

    @property
    def wavelength(self) -> float:
        """Wavelength λ = c / f in meters."""
        c = 299_792_458.0  # speed of light m/s
        return c / self.frequency_hz

    @property
    def spacing_m(self) -> float:
        """Element spacing in meters."""
        return self.spacing_lambda * self.wavelength

    @property
    def num_elements(self) -> int:
        """Total number of elements."""
        return self.nx * self.ny


@dataclass
class ArrayResult:
    """Result of an array factor computation.

    Attributes:
        theta_deg: Theta angle array (degrees).
        phi_deg: Phi angle array (degrees).
        array_factor_db: Array factor magnitude in dB (normalized).
        array_factor_linear: Array factor magnitude (linear, normalized).
        directivity_dbi: Peak directivity in dBi.
        hpbw_theta_deg: Half-power beamwidth in theta (degrees).
        peak_sll_db: Peak side lobe level in dB.
        grating_lobe_warning: True if grating lobes detected.
        element_positions: Element positions (N, 3) in wavelengths.
    """

    theta_deg: NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    phi_deg: NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    array_factor_db: NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    array_factor_linear: NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    directivity_dbi: float = 0.0
    hpbw_theta_deg: float = 0.0
    peak_sll_db: float = 0.0
    grating_lobe_warning: bool = False
    element_positions: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0, 3))
    )


class UniformLinearArray:
    """Uniform Linear Array (ULA) simulator.

    A ULA consists of N equally spaced elements along the x-axis.
    The array factor for a ULA along the x-axis is:

        AF(θ) = Σ_{n=0}^{N-1} w_n · e^(j·n·k·d·sinθ)

    where θ is measured from broadside (perpendicular to array axis).

    Convention: θ=0° is broadside, θ=±90° is endfire.

    Parameters:
        config: ArrayConfig with ULA-specific parameters.
    """

    def __init__(self, config: ArrayConfig) -> None:
        if config.array_type != ArrayType.ULA:
            raise ValueError("config.array_type must be ArrayType.ULA for UniformLinearArray")
        self.config = config

    def element_positions(self) -> NDArray[np.float64]:
        """Compute element positions along x-axis.

        Returns:
            (N, 3) array of element positions in wavelengths.
        """
        n = np.arange(self.config.nx)
        positions = np.zeros((self.config.nx, 3), dtype=np.float64)
        positions[:, 0] = n * self.config.spacing_lambda  # along x-axis
        return positions

    def steering_vector(self, theta_deg: float, phi_deg: float = 0.0) -> NDArray[np.complex128]:
        """Compute steering vector for a given direction.

        Parameters:
            theta_deg: Observation angle theta in degrees (0 = broadside).
            phi_deg: Observation angle phi in degrees (unused for ULA).

        Returns:
            Complex steering vector of shape (N,).
        """
        n = self.config.nx
        theta_rad = np.radians(theta_deg)

        # Phase progression: k*d*n*sin(θ) for x-axis ULA
        # θ=0 is broadside (perpendicular to array axis)
        phase = 2.0 * np.pi * self.config.spacing_lambda * np.arange(n) * np.sin(theta_rad)
        return np.exp(1j * phase)

    def array_factor(
        self,
        theta_scan: NDArray[np.float64],
        weights: NDArray[np.complex128] | None = None,
        steering_theta_deg: float | None = None,
    ) -> NDArray[np.complex128]:
        """Compute array factor for ULA over a range of theta angles.

        Parameters:
            theta_scan: 1D array of theta angles (degrees) to evaluate.
            weights: Complex weights of shape (N,). Uniform if None.
            steering_theta_deg: Steering angle override (degrees).

        Returns:
            Complex array factor values of shape (len(theta_scan),).
        """
        n = self.config.nx
        if weights is None:
            weights = np.ones(n, dtype=np.complex128)

        theta_s = steering_theta_deg if steering_theta_deg is not None else self.config.steering_theta_deg
        theta_rad = np.radians(theta_scan)
        theta_s_rad = np.radians(theta_s)

        # Element indices
        elem_idx = np.arange(n)

        # Spatial frequency: k*d*n*(sinθ - sinθ₀)
        # For x-axis ULA: ψ_n = k*d*n*(sinθ - sinθ₀)
        # AF(θ) = Σ w_n · e^(j·ψ_n)
        psi = 2.0 * np.pi * self.config.spacing_lambda * np.outer(
            np.sin(theta_rad) - np.sin(theta_s_rad), elem_idx
        )

        # Vectorized AF computation: sum over elements
        # psi shape: (len(theta_scan), N), weights shape: (N,)
        af = np.sum(np.exp(1j * psi) * np.conj(weights), axis=1)
        return af

    def compute(
        self,
        theta_scan: NDArray[np.float64] | None = None,
        weights: NDArray[np.complex128] | None = None,
    ) -> ArrayResult:
        """Full array factor computation with metrics.

        Parameters:
            theta_scan: Theta angles (degrees). Default: -90 to 90, 0.1-degree steps.
            weights: Complex element weights. Uniform if None.

        Returns:
            ArrayResult with all computed metrics.
        """
        if theta_scan is None:
            theta_scan = np.linspace(-90.0, 90.0, 721)

        af = self.array_factor(theta_scan, weights)

        # Normalize
        af_linear = np.abs(af) / np.max(np.abs(af))
        af_db = 20.0 * np.log10(np.maximum(af_linear, 1e-10))

        # Compute metrics
        directivity = self._compute_directivity(af_linear)
        hpbw = self._compute_hpbw(theta_scan, af_linear)
        sll = self._compute_sll(af_linear, theta_scan)
        grating = self._check_grating_lobes()

        return ArrayResult(
            theta_deg=theta_scan,
            phi_deg=np.array([0.0]),
            array_factor_db=af_db,
            array_factor_linear=af_linear,
            directivity_dbi=directivity,
            hpbw_theta_deg=hpbw,
            peak_sll_db=sll,
            grating_lobe_warning=grating,
            element_positions=self.element_positions(),
        )

    def _compute_directivity(self, af_linear: NDArray[np.float64]) -> float:
        """Estimate directivity from array factor.

        For a broadside ULA: D ≈ N (for uniform weights, d=λ/2).
        """
        n = self.config.nx
        d_lambda = self.config.spacing_lambda
        if d_lambda <= 0.5:
            return float(10.0 * np.log10(n))
        else:
            return float(10.0 * np.log10(n) - 3.0 * np.log10(d_lambda / 0.5))

    def _compute_hpbw(self, theta_scan: NDArray[np.float64], af_linear: NDArray[np.float64]) -> float:
        """Compute half-power beamwidth (HPBW) in theta."""
        peak_idx = np.argmax(af_linear)
        half_power = 1.0 / np.sqrt(2.0)

        # Search to the right of peak
        right_idx = peak_idx
        for i in range(peak_idx, len(af_linear)):
            if af_linear[i] < half_power:
                right_idx = i
                break

        # Search to the left of peak
        left_idx = peak_idx
        for i in range(peak_idx, -1, -1):
            if af_linear[i] < half_power:
                left_idx = i
                break

        if right_idx == left_idx:
            n = self.config.nx
            return float(np.degrees(0.886 * self.config.wavelength / (n * self.config.spacing_m)))

        return float(theta_scan[right_idx] - theta_scan[left_idx])

    def _compute_sll(self, af_linear: NDArray[np.float64], theta_scan: NDArray[np.float64]) -> float:
        """Compute peak side lobe level in dB.

        Finds the first nulls on either side of the main beam and measures
        the maximum side lobe level outside the main beam region.
        """
        peak_idx = np.argmax(af_linear)
        peak_val = af_linear[peak_idx]

        if peak_val < 1e-10:
            return -np.inf

        # Find first null to the right of peak
        right_null = len(theta_scan) - 1
        for i in range(peak_idx + 1, len(af_linear)):
            if af_linear[i] < 0.01:  # Near-zero threshold for null
                right_null = i
                break

        # Find first null to the left of peak
        left_null = 0
        for i in range(peak_idx - 1, -1, -1):
            if af_linear[i] < 0.01:
                left_null = i
                break

        # Exclude main beam region (between first nulls)
        mask = np.ones(len(theta_scan), dtype=bool)
        mask[left_null:right_null + 1] = False

        if not np.any(mask):
            return -np.inf

        sidelobes = af_linear[mask]
        peak_sll_linear = np.max(sidelobes) / peak_val
        return float(20.0 * np.log10(np.maximum(peak_sll_linear, 1e-10)))

    def _check_grating_lobes(self) -> bool:
        """Check if grating lobes exist (d > λ/2)."""
        return self.config.spacing_lambda > 0.5


class UniformPlanarArray:
    """Uniform Planar Array (UPA) simulator.

    A UPA is an N_x × N_y rectangular grid of elements in the x-y plane.
    The array factor is:

        AF(θ,φ) = Σ_{m=0}^{Nx-1} Σ_{n=0}^{Ny-1} w_{m,n} ·
                   e^(j·k·(m·d_x·sinθ·cosφ + n·d_y·sinθ·sinφ))

    Parameters:
        config: ArrayConfig with UPA-specific parameters.
    """

    def __init__(self, config: ArrayConfig) -> None:
        if config.array_type != ArrayType.UPA:
            raise ValueError("config.array_type must be ArrayType.UPA for UniformPlanarArray")
        self.config = config

    def element_positions(self) -> NDArray[np.float64]:
        """Compute element positions in the x-y plane.

        Returns:
            (Nx*Ny, 3) array of element positions in wavelengths.
            Order: row-major (x varies fastest for given y).
        """
        mx = np.arange(self.config.nx)
        my = np.arange(self.config.ny)
        mx_grid, my_grid = np.meshgrid(mx, my, indexing="xy")

        positions = np.zeros((self.config.nx * self.config.ny, 3), dtype=np.float64)
        positions[:, 0] = mx_grid.ravel() * self.config.spacing_lambda  # x
        positions[:, 1] = my_grid.ravel() * self.config.spacing_lambda  # y
        return positions

    def steering_vector(self, theta_deg: float, phi_deg: float = 0.0) -> NDArray[np.complex128]:
        """Compute steering vector for a given direction.

        Parameters:
            theta_deg: Elevation angle theta in degrees (0 = broadside/z-axis).
            phi_deg: Azimuth angle phi in degrees.

        Returns:
            Complex steering vector of shape (Nx*Ny,).
        """
        positions = self.element_positions()
        theta_rad = np.radians(theta_deg)
        phi_rad = np.radians(phi_deg)

        # Phase: k * (x*sinθ*cosφ + y*sinθ*sinφ)
        k = 2.0 * np.pi
        phase = k * self.config.spacing_lambda * (
            positions[:, 0] * np.sin(theta_rad) * np.cos(phi_rad)
            + positions[:, 1] * np.sin(theta_rad) * np.sin(phi_rad)
        )
        return np.exp(1j * phase)

    def array_factor_2d(
        self,
        theta_scan: NDArray[np.float64],
        phi_scan: NDArray[np.float64],
        weights: NDArray[np.complex128] | None = None,
        steering_theta_deg: float | None = None,
        steering_phi_deg: float | None = None,
    ) -> NDArray[np.complex128]:
        """Compute 2D array factor over theta-phi grid.

        Parameters:
            theta_scan: 1D array of theta angles (degrees).
            phi_scan: 1D array of phi angles (degrees).
            weights: Complex weights of shape (Nx*Ny,). Uniform if None.
            steering_theta_deg: Steering theta override (degrees).
            steering_phi_deg: Steering phi override (degrees).

        Returns:
            2D complex array factor of shape (len(theta_scan), len(phi_scan)).
        """
        nx, ny = self.config.nx, self.config.ny
        n_total = nx * ny
        if weights is None:
            weights = np.ones(n_total, dtype=np.complex128)

        theta_s = steering_theta_deg if steering_theta_deg is not None else self.config.steering_theta_deg
        phi_s = steering_phi_deg if steering_phi_deg is not None else self.config.steering_phi_deg

        theta_rad = np.radians(theta_scan)
        phi_rad = np.radians(phi_scan)
        theta_s_rad = np.radians(theta_s)
        phi_s_rad = np.radians(phi_s)

        # Element grid
        mx = np.arange(nx)
        my = np.arange(ny)
        mx_grid, my_grid = np.meshgrid(mx, my, indexing="xy")
        mx_flat = mx_grid.ravel()
        my_flat = my_grid.ravel()

        k = 2.0 * np.pi
        d = self.config.spacing_lambda

        # Phase for each element: (n_theta, n_phi, n_elements)
        phase_x = k * d * mx_flat[None, None, :] * (
            np.sin(theta_rad)[:, None, None] * np.cos(phi_rad)[None, :, None]
            - np.sin(theta_s_rad) * np.cos(phi_s_rad)
        )
        phase_y = k * d * my_flat[None, None, :] * (
            np.sin(theta_rad)[:, None, None] * np.sin(phi_rad)[None, :, None]
            - np.sin(theta_s_rad) * np.sin(phi_s_rad)
        )

        # Sum over elements with weights
        af = np.sum(np.exp(1j * (phase_x + phase_y)) * np.conj(weights)[None, None, :], axis=2)
        return af

    def array_factor_azimuth_cut(
        self,
        phi_scan: NDArray[np.float64],
        theta_fixed_deg: float = 0.0,
        weights: NDArray[np.complex128] | None = None,
        steering_theta_deg: float | None = None,
        steering_phi_deg: float | None = None,
    ) -> NDArray[np.complex128]:
        """Compute array factor along an azimuth cut at fixed theta.

        Parameters:
            phi_scan: Phi angles (degrees).
            theta_fixed_deg: Fixed theta angle (degrees).
            weights: Complex weights. Uniform if None.
            steering_theta_deg: Steering theta override (degrees).
            steering_phi_deg: Steering phi override (degrees).

        Returns:
            Complex AF values of shape (len(phi_scan),).
        """
        nx, ny = self.config.nx, self.config.ny
        n_total = nx * ny
        if weights is None:
            weights = np.ones(n_total, dtype=np.complex128)

        theta_s = steering_theta_deg if steering_theta_deg is not None else self.config.steering_theta_deg
        phi_s = steering_phi_deg if steering_phi_deg is not None else self.config.steering_phi_deg

        theta_rad = np.radians(theta_fixed_deg)
        phi_rad = np.radians(phi_scan)
        theta_s_rad = np.radians(theta_s)
        phi_s_rad = np.radians(phi_s)

        mx = np.arange(nx)
        my = np.arange(ny)
        mx_grid, my_grid = np.meshgrid(mx, my, indexing="xy")
        mx_flat = mx_grid.ravel()
        my_flat = my_grid.ravel()

        k = 2.0 * np.pi
        d = self.config.spacing_lambda

        phase_x = k * d * mx_flat[None, :] * (
            np.sin(theta_rad) * np.cos(phi_rad)[:, None]
            - np.sin(theta_s_rad) * np.cos(phi_s_rad)
        )
        phase_y = k * d * my_flat[None, :] * (
            np.sin(theta_rad) * np.sin(phi_rad)[:, None]
            - np.sin(theta_s_rad) * np.sin(phi_s_rad)
        )

        af = np.sum(np.exp(1j * (phase_x + phase_y)) * np.conj(weights), axis=1)
        return af

    def compute(
        self,
        theta_scan: NDArray[np.float64] | None = None,
        phi_scan: NDArray[np.float64] | None = None,
        weights: NDArray[np.complex128] | None = None,
    ) -> ArrayResult:
        """Full 2D array factor computation with metrics.

        Parameters:
            theta_scan: Theta angles (degrees). Default: 0 to 90, 1-degree steps.
            phi_scan: Phi angles (degrees). Default: 0 to 360, 1-degree steps.
            weights: Complex element weights. Uniform if None.

        Returns:
            ArrayResult with 2D array factor and metrics.
        """
        if theta_scan is None:
            theta_scan = np.linspace(0.0, 90.0, 61)
        if phi_scan is None:
            phi_scan = np.linspace(0.0, 360.0, 121)

        af_2d = self.array_factor_2d(theta_scan, phi_scan, weights)

        # Normalize
        af_linear_2d = np.abs(af_2d) / np.max(np.abs(af_2d))
        af_db_2d = 20.0 * np.log10(np.maximum(af_linear_2d, 1e-10))

        # Azimuth cut at theta=0 (broadside)
        af_az = self.array_factor_azimuth_cut(phi_scan, theta_fixed_deg=0.0, weights=weights)
        af_az_linear = np.abs(af_az) / np.max(np.abs(af_az))

        # Metrics from azimuth cut
        directivity = self._compute_directivity(af_linear_2d)
        hpbw = self._compute_hpbw(phi_scan, af_az_linear)
        sll = self._compute_sll(af_az_linear, phi_scan)
        grating = self._check_grating_lobes()

        return ArrayResult(
            theta_deg=theta_scan,
            phi_deg=phi_scan,
            array_factor_db=af_db_2d,
            array_factor_linear=af_linear_2d,
            directivity_dbi=directivity,
            hpbw_theta_deg=hpbw,
            peak_sll_db=sll,
            grating_lobe_warning=grating,
            element_positions=self.element_positions(),
        )

    def _compute_directivity(self, af_linear_2d: NDArray[np.float64]) -> float:
        """Estimate directivity from 2D array factor."""
        n_total = self.config.nx * self.config.ny
        d_lambda = self.config.spacing_lambda

        if d_lambda <= 0.5:
            return float(10.0 * np.log10(n_total))
        else:
            return float(10.0 * np.log10(n_total) - 3.0 * np.log10(d_lambda / 0.5))

    def _compute_hpbw(self, phi_scan: NDArray[np.float64], af_linear: NDArray[np.float64]) -> float:
        """Compute half-power beamwidth."""
        peak_idx = np.argmax(af_linear)
        half_power = 1.0 / np.sqrt(2.0)

        right_idx = peak_idx
        for i in range(peak_idx, len(af_linear)):
            if af_linear[i] < half_power:
                right_idx = i
                break

        left_idx = peak_idx
        for i in range(peak_idx, -1, -1):
            if af_linear[i] < half_power:
                left_idx = i
                break

        if right_idx == left_idx:
            n = max(self.config.nx, self.config.ny)
            return float(np.degrees(0.886 * self.config.wavelength / (n * self.config.spacing_m)))

        return float(phi_scan[right_idx] - phi_scan[left_idx])

    def _compute_sll(self, af_linear: NDArray[np.float64], phi_scan: NDArray[np.float64]) -> float:
        """Compute peak side lobe level."""
        peak_idx = np.argmax(af_linear)
        peak_val = af_linear[peak_idx]

        hpbw = self._compute_hpbw(phi_scan, af_linear)
        exclude_half = hpbw / 2.0

        mask = np.abs(phi_scan - phi_scan[peak_idx]) > exclude_half
        if not np.any(mask):
            return -np.inf

        sidelobes = af_linear[mask]
        peak_sll_linear = np.max(sidelobes) / peak_val
        return float(20.0 * np.log10(np.maximum(peak_sll_linear, 1e-10)))

    def _check_grating_lobes(self) -> bool:
        """Check if grating lobes exist."""
        return self.config.spacing_lambda > 0.5


def create_array(config: ArrayConfig) -> UniformLinearArray | UniformPlanarArray:
    """Factory function to create the appropriate array type.

    Parameters:
        config: Array configuration.

    Returns:
        UniformLinearArray or UniformPlanarArray instance.

    Raises:
        ValueError: If array_type is not supported.
    """
    if config.array_type == ArrayType.ULA:
        return UniformLinearArray(config)
    elif config.array_type == ArrayType.UPA:
        return UniformPlanarArray(config)
    else:
        raise ValueError(f"Unsupported array type: {config.array_type}")
