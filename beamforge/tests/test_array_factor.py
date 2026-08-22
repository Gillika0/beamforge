"""Unit tests for array theory module.

Tests ULA and UPA array factor computation, steering vectors,
beamwidth estimation, and grating lobe detection.
"""

import numpy as np
import pytest

from beamforge.core.array_theory import (
    ArrayConfig,
    ArrayType,
    UniformLinearArray,
    UniformPlanarArray,
    create_array,
)


class TestArrayConfig:
    """Test ArrayConfig dataclass."""

    def test_default_config(self) -> None:
        config = ArrayConfig()
        assert config.array_type == ArrayType.UPA
        assert config.frequency_hz == 5.8e9
        assert config.nx == 8
        assert config.ny == 8
        assert config.spacing_lambda == 0.5

    def test_wavelength_computation(self) -> None:
        config = ArrayConfig(frequency_hz=5.8e9)
        expected_wavelength = 299_792_458.0 / 5.8e9
        assert abs(config.wavelength - expected_wavelength) < 1e-6

    def test_spacing_meters(self) -> None:
        config = ArrayConfig(frequency_hz=5.8e9, spacing_lambda=0.5)
        wavelength = 299_792_458.0 / 5.8e9
        assert abs(config.spacing_m - 0.5 * wavelength) < 1e-6

    def test_num_elements_ula(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=16, ny=1)
        assert config.num_elements == 16

    def test_num_elements_upa(self) -> None:
        config = ArrayConfig(array_type=ArrayType.UPA, nx=8, ny=8)
        assert config.num_elements == 64


class TestUniformLinearArray:
    """Test ULA array factor computation."""

    def test_element_positions(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=4, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        positions = ula.element_positions()

        assert positions.shape == (4, 3)
        assert positions[0, 0] == 0.0
        assert positions[1, 0] == 0.5
        assert positions[2, 0] == 1.0
        assert positions[3, 0] == 1.5

    def test_steering_vector_broadside(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=4, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        sv = ula.steering_vector(theta_deg=0.0)

        assert sv.shape == (4,)
        # At broadside, all elements in phase
        assert np.allclose(np.abs(sv), 1.0)
        assert np.allclose(np.angle(sv), 0.0)

    def test_steering_vector_endfire(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=4, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        sv = ula.steering_vector(theta_deg=90.0)

        assert sv.shape == (4,)
        # Endfire (θ=90°): sin(90°) = 1, so phase step = 2π·(d/λ)·1 = π per element
        expected = 2.0 * np.pi * 0.5 * np.arange(4) * np.sin(np.radians(90.0))
        assert np.allclose(np.mod(np.angle(sv) - expected, 2.0 * np.pi), 0.0, atol=1e-9)
        assert np.allclose(np.abs(sv), 1.0)

    def test_array_factor_broadside_peak(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        theta_scan = np.linspace(-90, 90, 1801)
        af = ula.array_factor(theta_scan)

        # Peak should be at broadside (0°)
        peak_idx = np.argmax(np.abs(af))
        assert abs(theta_scan[peak_idx]) < 2.0

    def test_array_factor_normalized(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        result = ula.compute()

        # Normalized pattern should have max of 1.0
        assert np.max(result.array_factor_linear) == pytest.approx(1.0, abs=1e-10)
        # Max dB should be 0
        assert np.max(result.array_factor_db) == pytest.approx(0.0, abs=0.1)

    def test_hpbw_theoretical(self) -> None:
        # For N=8, d=λ/2: HPBW ≈ 0.886 * λ / (N*d) = 0.886 * 2 / 8 = 0.2215 rad ≈ 12.7°
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        result = ula.compute()

        # Should be within reasonable range of theoretical
        assert 5.0 < result.hpbw_theta_deg < 25.0

    def test_grating_lobe_detection(self) -> None:
        # d = λ: should have grating lobes
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=1.0)
        ula = UniformLinearArray(config)
        result = ula.compute()
        assert result.grating_lobe_warning is True

        # d = λ/2: no grating lobes
        config2 = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=0.5)
        ula2 = UniformLinearArray(config2)
        result2 = ula2.compute()
        assert result2.grating_lobe_warning is False

    def test_sll_rectangular_window(self) -> None:
        # For uniform weights, SLL ≈ -13.26 dB
        config = ArrayConfig(array_type=ArrayType.ULA, nx=16, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        result = ula.compute()

        # SLL should be around -13 dB
        assert -15.0 < result.peak_sll_db < -11.0

    def test_directivity(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        result = ula.compute()

        # Directivity should be positive
        assert result.directivity_dbi > 0
        # For N=8, d=λ/2: D ≈ 10*log10(8) ≈ 9 dB
        assert 5.0 < result.directivity_dbi < 15.0


class TestUniformPlanarArray:
    """Test UPA array factor computation."""

    def test_element_positions(self) -> None:
        config = ArrayConfig(array_type=ArrayType.UPA, nx=2, ny=2, spacing_lambda=0.5)
        upa = UniformPlanarArray(config)
        positions = upa.element_positions()

        assert positions.shape == (4, 3)
        # Check x positions
        assert positions[0, 0] == 0.0  # (0,0)
        assert positions[1, 0] == 0.5  # (1,0)
        # Check y positions
        assert positions[0, 1] == 0.0  # (0,0)
        assert positions[2, 1] == 0.5  # (0,1)

    def test_steering_vector_2d(self) -> None:
        config = ArrayConfig(array_type=ArrayType.UPA, nx=4, ny=4, spacing_lambda=0.5)
        upa = UniformPlanarArray(config)
        sv = upa.steering_vector(theta_deg=0.0, phi_deg=0.0)

        assert sv.shape == (16,)
        assert np.allclose(np.abs(sv), 1.0)

    def test_array_factor_2d_shape(self) -> None:
        config = ArrayConfig(array_type=ArrayType.UPA, nx=4, ny=4, spacing_lambda=0.5)
        upa = UniformPlanarArray(config)
        theta = np.linspace(0, 90, 91)
        phi = np.linspace(0, 360, 361)
        af = upa.array_factor_2d(theta, phi)

        assert af.shape == (91, 361)

    def test_array_factor_2d_normalized(self) -> None:
        config = ArrayConfig(array_type=ArrayType.UPA, nx=4, ny=4, spacing_lambda=0.5)
        upa = UniformPlanarArray(config)
        result = upa.compute()

        assert np.max(result.array_factor_linear) == pytest.approx(1.0, abs=1e-10)

    def test_grating_lobe_upa(self) -> None:
        # d = λ: grating lobes
        config = ArrayConfig(array_type=ArrayType.UPA, nx=4, ny=4, spacing_lambda=1.0)
        upa = UniformPlanarArray(config)
        result = upa.compute()
        assert result.grating_lobe_warning is True


class TestFactory:
    """Test array factory function."""

    def test_create_ula(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8)
        arr = create_array(config)
        assert isinstance(arr, UniformLinearArray)

    def test_create_upa(self) -> None:
        config = ArrayConfig(array_type=ArrayType.UPA, nx=8, ny=8)
        arr = create_array(config)
        assert isinstance(arr, UniformPlanarArray)

    def test_invalid_type(self) -> None:
        config = ArrayConfig(array_type="invalid")  # type: ignore
        with pytest.raises(ValueError):
            create_array(config)


class TestSteering:
    """Test beam steering."""

    def test_steering_angle(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=16, spacing_lambda=0.5)
        ula = UniformLinearArray(config)
        theta_scan = np.linspace(-90, 90, 1801)

        # Steer to 30 degrees
        af = ula.array_factor(theta_scan, steering_theta_deg=30.0)
        peak_idx = np.argmax(np.abs(af))

        # Peak should be near 30 degrees
        assert abs(theta_scan[peak_idx] - 30.0) < 2.0

    def test_steering_symmetry(self) -> None:
        config = ArrayConfig(array_type=ArrayType.ULA, nx=8, spacing_lambda=0.5)
        ula = UniformLinearArray(config)

        sv_pos = ula.steering_vector(theta_deg=30.0)
        sv_neg = ula.steering_vector(theta_deg=-30.0)

        # Magnitudes should be equal
        assert np.allclose(np.abs(sv_pos), np.abs(sv_neg))
