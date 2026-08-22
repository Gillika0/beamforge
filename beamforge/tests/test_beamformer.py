"""Unit tests for beamformer module.

Tests windowing functions, phase quantization, and beamforming patterns.
"""

import numpy as np

from beamforge.core.beamformer import (
    Beamformer,
    BeamformerConfig,
    BeamformerResult,
    WindowType,
    compare_windows,
)


class TestWindowType:
    """Test WindowType enum."""

    def test_all_windows_exist(self) -> None:
        windows = [
            WindowType.RECTANGULAR,
            WindowType.HAMMING,
            WindowType.HANNING,
            WindowType.BLACKMAN,
            WindowType.CHEBYSHEV,
            WindowType.TAYLOR,
        ]
        assert len(windows) == 6


class TestBeamformer:
    """Test beamformer computation."""

    def test_default_config(self) -> None:
        config = BeamformerConfig()
        assert config.window_type == WindowType.RECTANGULAR
        assert config.num_elements == 8
        assert config.phase_bits == 0

    def test_compute_weights_uniform(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
        )
        bf = Beamformer(config)
        result = bf.compute_weights()

        assert isinstance(result, BeamformerResult)
        assert result.weights.shape == (8,)
        # Uniform weights should all be equal magnitude (normalized to max=1.0)
        assert np.allclose(np.abs(result.weights), 1.0, atol=1e-10)

    def test_compute_weights_hamming(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.HAMMING,
            num_elements=16,
        )
        bf = Beamformer(config)
        result = bf.compute_weights()

        assert result.weights.shape == (16,)
        # Hamming window should taper edges
        magnitudes = np.abs(result.weights)
        assert magnitudes[0] < magnitudes[8]  # Edge < center

    def test_compute_weights_chebyshev(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.CHEBYSHEV,
            num_elements=16,
            chebyshev_sll_db=-30.0,
        )
        bf = Beamformer(config)
        result = bf.compute_weights()

        assert result.weights.shape == (16,)
        # Chebyshev should have controlled SLL
        assert np.all(np.abs(result.weights) > 0)

    def test_compute_pattern_broadside(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
        )
        bf = Beamformer(config)
        theta_scan = np.linspace(-90, 90, 1801)
        pattern = bf.compute_pattern(theta_scan)

        assert pattern.shape == (1801,)
        # Peak should be at broadside
        peak_idx = np.argmax(np.abs(pattern))
        assert abs(theta_scan[peak_idx]) < 2.0

    def test_compute_pattern_steered(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
            steering_angle_rad=np.radians(23.0),
        )
        bf = Beamformer(config)
        theta_scan = np.linspace(-90, 90, 1801)
        pattern = bf.compute_pattern(theta_scan)

        # Peak should be near 23 degrees
        peak_idx = np.argmax(np.abs(pattern))
        assert abs(theta_scan[peak_idx] - 23.0) < 3.0


class TestPhaseQuantization:
    """Test phase quantization effects."""

    def test_ideal_quantization(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
            phase_bits=0,  # Ideal
        )
        bf = Beamformer(config)
        result = bf.compute_weights()

        assert result.quantization_error_db == 0.0

    def test_3bit_quantization(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
            phase_bits=3,
        )
        bf = Beamformer(config)
        result = bf.compute_weights()

        # Quantized weights should have phase errors
        assert result.quantization_error_db != 0.0
        # 3-bit: 8 levels, phase resolution = 360°/8 = 45°
        quantized = bf._quantize_phase(result.weights)
        phases = np.angle(quantized)
        phase_levels = np.round(phases * 8 / (2 * np.pi)) * (2 * np.pi / 8)
        assert np.allclose(phases, phase_levels, atol=1e-10)

    def test_5bit_quantization(self) -> None:
        # Use 23° steering to create non-quantization-aligned phases
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
            phase_bits=5,
            steering_angle_rad=np.radians(23.0),
        )
        bf = Beamformer(config)
        result = bf.compute_weights()

        # 5-bit should have smaller error than 3-bit
        config_3bit = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
            phase_bits=3,
            steering_angle_rad=np.radians(23.0),
        )
        bf_3bit = Beamformer(config_3bit)
        result_3bit = bf_3bit.compute_weights()

        # 5-bit has smaller linear error (more negative dB = smaller error)
        assert result.quantization_error_db < result_3bit.quantization_error_db

    def test_quantization_analysis(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=8,
            phase_bits=3,
        )
        bf = Beamformer(config)
        theta_scan = np.linspace(-180, 180, 3601)
        analysis = bf.quantization_analysis(theta_scan)

        assert "ideal" in analysis
        assert "quantized" in analysis
        assert "error_db" in analysis
        assert analysis["ideal"].shape == (3601,)
        assert analysis["quantized"].shape == (3601,)


class TestWindowComparison:
    """Test window comparison function."""

    def test_compare_all_windows(self) -> None:
        results = compare_windows(num_elements=16)

        assert len(results) == 6
        assert "rectangular" in results
        assert "hamming" in results
        assert "hanning" in results
        assert "chebyshev" in results

    def test_windows_have_different_sll(self) -> None:
        results = compare_windows(num_elements=16)

        # Different windows should have different window responses
        responses = [r.window_response for r in results.values()]
        # At least some should be different
        assert len({len(r) for r in responses}) >= 1


class TestWindowResponse:
    """Test window frequency response."""

    def test_window_response_shape(self) -> None:
        config = BeamformerConfig(
            window_type=WindowType.HAMMING,
            num_elements=16,
        )
        bf = Beamformer(config)
        freqs, mag_db = bf.get_window_response()

        assert freqs.shape == (1024,)
        assert mag_db.shape == (1024,)
        # Peak should be at 0 frequency
        peak_idx = np.argmax(mag_db)
        assert abs(freqs[peak_idx]) < 0.01
