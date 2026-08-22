"""Beamformer module with windowing functions and phase quantization.

Implements digital beamforming with swappable windowing functions
(Strategy Pattern) and phase quantization effects.

Supports:
    - Rectangular, Hamming, Hanning, Blackman, Chebyshev, Taylor windows
    - Phase quantization (ideal, 3-bit, 4-bit, 5-bit)
    - MVDR (Minimum Variance Distortionless Response) beamformer
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sp_signal


class WindowType(Enum):
    """Supported windowing functions."""

    RECTANGULAR = "rectangular"
    HAMMING = "hamming"
    HANNING = "hanning"
    BLACKMAN = "blackman"
    CHEBYSHEV = "chebyshev"
    TAYLOR = "taylor"


@dataclass
class BeamformerConfig:
    """Configuration for the digital beamformer.

    Attributes:
        window_type: Windowing function to apply.
        num_elements: Number of array elements.
        phase_bits: Number of quantization bits (0 = ideal).
        steering_angle_rad: Steering angle in radians.
        spacing_lambda: Element spacing in wavelengths (d/λ).
        chebyshev_sll_db: Desired SLL for Chebyshev window (dB).
        taylor_n_bar: Number of side lobes to control for Taylor window.
        taylor_sll_db: Desired SLL for Taylor window (dB).
    """

    window_type: WindowType = WindowType.RECTANGULAR
    num_elements: int = 8
    phase_bits: int = 0
    steering_angle_rad: float = 0.0
    spacing_lambda: float = 0.5
    chebyshev_sll_db: float = -30.0
    taylor_n_bar: int = 4
    taylor_sll_db: float = -35.0


@dataclass
class BeamformerResult:
    """Result of beamforming computation.

    Attributes:
        weights: Complex beamforming weights.
        quantized_weights: Weights after phase quantization.
        quantization_error_db: Quantization error in dB.
        window_response: Window function response in dB.
    """

    weights: NDArray[np.complex128]
    quantized_weights: NDArray[np.complex128]
    quantization_error_db: float
    window_response: NDArray[np.float64]


class Beamformer:
    """Digital beamformer with swappable windowing functions.

    Implements the Strategy Pattern for windowing functions and provides
    phase quantization effects visualization.

    Parameters:
        config: BeamformerConfig with beamforming parameters.
    """

    def __init__(self, config: BeamformerConfig) -> None:
        self.config = config
        self._window_func = self._get_window_function(config.window_type)

    def _get_window_function(self, window_type: WindowType) -> Callable[[int], NDArray[np.float64]]:
        """Get the window function for the specified type.

        Parameters:
            window_type: Type of windowing function.

        Returns:
            Window function that takes N and returns window coefficients.
        """
        sll_db = self.config.chebyshev_sll_db

        if window_type == WindowType.RECTANGULAR:
            return lambda n: np.ones(n)
        elif window_type == WindowType.HAMMING:
            return sp_signal.windows.hamming
        elif window_type == WindowType.HANNING:
            return sp_signal.windows.hann
        elif window_type == WindowType.BLACKMAN:
            return sp_signal.windows.blackman
        elif window_type == WindowType.CHEBYSHEV:
            return lambda n: sp_signal.windows.chebwin(n, at=-sll_db)
        elif window_type == WindowType.TAYLOR:
            return lambda n: sp_signal.windows.taylor(n, nbar=self.config.taylor_n_bar, sll=-sll_db)
        else:
            raise ValueError(f"Unsupported window type: {window_type}")

    def compute_weights(self) -> BeamformerResult:
        """Compute beamforming weights with windowing and quantization.

        Returns:
            BeamformerResult with weights and metrics.
        """
        n = self.config.num_elements

        # Generate window coefficients
        window = self._window_func(n)

        # Apply steering phase progression
        # Phase: -2*pi*d/lambda * n * sin(theta_s) (conjugate for steering)
        steering_phase = np.exp(
            -1j * 2.0 * np.pi * self.config.spacing_lambda * np.arange(n) * np.sin(self.config.steering_angle_rad)
        )
        ideal_weights = window * steering_phase

        # Apply phase quantization
        if self.config.phase_bits > 0:
            quantized_weights = self._quantize_phase(ideal_weights)
            quant_error = np.max(np.abs(ideal_weights - quantized_weights))
            quant_error_db = float(20.0 * np.log10(np.maximum(quant_error, 1e-10)))
        else:
            quantized_weights = ideal_weights.copy()
            quant_error_db = 0.0

        # Normalize weights
        ideal_weights = ideal_weights / np.max(np.abs(ideal_weights))
        quantized_weights = quantized_weights / np.max(np.abs(quantized_weights))

        return BeamformerResult(
            weights=ideal_weights,
            quantized_weights=quantized_weights,
            quantization_error_db=quant_error_db,
            window_response=20.0 * np.log10(np.maximum(window / np.max(window), 1e-10)),
        )

    def _quantize_phase(self, weights: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """Quantize phase to specified number of bits.

        Phase quantization maps continuous phase to discrete levels:
            θ_q = round(θ · 2^B / (2π)) · 2π / 2^B

        Parameters:
            weights: Complex weights to quantize.

        Returns:
            Phase-quantized weights.
        """
        n_bits = self.config.phase_bits
        n_levels = 2**n_bits

        phases = np.angle(weights)
        magnitudes = np.abs(weights)

        # Quantize phase
        quantized_phases = np.round(phases * n_levels / (2.0 * np.pi)) * (2.0 * np.pi / n_levels)

        return magnitudes * np.exp(1j * quantized_phases)

    def compute_pattern(
        self, theta_scan: NDArray[np.float64], use_quantized: bool = False
    ) -> NDArray[np.complex128]:
        """Compute beamforming pattern for given angles.

        Parameters:
            theta_scan: Theta angles (degrees) to evaluate.
            use_quantized: Whether to use quantized weights.

        Returns:
            Complex beamforming pattern values.
        """
        result = self.compute_weights()
        weights = result.quantized_weights if use_quantized else result.weights

        n = self.config.num_elements
        theta_rad = np.radians(theta_scan)
        elem_idx = np.arange(n)

        # Weights already contain steering phase, so AF(θ) = Σ w_n · e^(j·2π·d·n·sinθ)
        psi = 2.0 * np.pi * self.config.spacing_lambda * np.outer(np.sin(theta_rad), elem_idx)
        af = np.sum(np.exp(1j * psi) * weights, axis=1)

        return af

    def quantization_analysis(
        self, theta_scan: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float64]]:
        """Compare ideal vs quantized beamforming patterns.

        Parameters:
            theta_scan: Theta angles (degrees) to evaluate.

        Returns:
            Dictionary with 'ideal', 'quantized' patterns and 'error_db'.
        """
        ideal = self.compute_pattern(theta_scan, use_quantized=False)
        quantized = self.compute_pattern(theta_scan, use_quantized=True)

        ideal_linear = np.abs(ideal) / np.max(np.abs(ideal))
        quantized_linear = np.abs(quantized) / np.max(np.abs(quantized))

        error = np.abs(ideal_linear - quantized_linear)
        error_db = 20.0 * np.log10(np.maximum(error, 1e-10))

        return {
            "ideal": ideal_linear,
            "quantized": quantized_linear,
            "error_db": error_db,
        }

    def get_window_response(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Get window function frequency response.

        Returns:
            Tuple of (frequencies, magnitude_dB).
        """
        n = self.config.num_elements
        window = self._window_func(n)

        # Compute frequency response using FFT
        nfft = 1024
        w_fft = np.fft.fft(window, nfft)
        w_fft_shifted = np.fft.fftshift(w_fft)
        freqs = np.linspace(-0.5, 0.5, nfft)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(w_fft_shifted) / np.max(np.abs(w_fft_shifted)), 1e-10))

        return freqs, mag_db


def compare_windows(
    num_elements: int, steering_angle_rad: float = 0.0
) -> dict[str, BeamformerResult]:
    """Compare all windowing functions for a given array.

    Parameters:
        num_elements: Number of array elements.
        steering_angle_rad: Steering angle in radians.

    Returns:
        Dictionary mapping window type name to BeamformerResult.
    """
    results = {}
    for window_type in WindowType:
        config = BeamformerConfig(
            window_type=window_type,
            num_elements=num_elements,
            steering_angle_rad=steering_angle_rad,
        )
        beamformer = Beamformer(config)
        results[window_type.value] = beamformer.compute_weights()

    return results
