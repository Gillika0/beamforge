"""5G Base Station Phased Array Demo.

Pre-configured demo for 5G mmWave base station beamforming.
Demonstrates beam steering, windowing, and array factor visualization.
"""

import sys

from beamforge.core.array_theory import ArrayConfig, ArrayType, UniformPlanarArray
from beamforge.visualization.antenna_plotter import (
    COLORS,
    plot_2d_polar_cut,
    plot_3d_radiation_pattern,
    plot_beam_steering_sweep,
    plot_window_comparison,
)


def _enable_unicode_console() -> None:
    """Reconfigure stdout for UTF-8 so unicode symbols work on Windows."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


_enable_unicode_console()


def run_demo() -> None:
    """Run 5G base station demo."""
    print("=" * 60)
    print("  5G mmWave Base Station Phased Array Demo")
    print("=" * 60)

    # Configuration: 8x8 UPA at 28 GHz (typical 5G mmWave)
    config = ArrayConfig(
        array_type=ArrayType.UPA,
        frequency_hz=28e9,  # 28 GHz mmWave
        nx=8,
        ny=8,
        spacing_lambda=0.5,
        steering_theta_deg=0.0,
        steering_phi_deg=0.0,
    )

    print("\nArray Configuration:")
    print(f"  Type: UPA ({config.nx}x{config.ny})")
    print(f"  Frequency: {config.frequency_hz/1e9:.1f} GHz")
    print(f"  Spacing: {config.spacing_lambda}λ")
    print(f"  Total elements: {config.num_elements}")
    print(f"  Wavelength: {config.wavelength*1000:.2f} mm")

    # Create array
    upa = UniformPlanarArray(config)
    result = upa.compute()

    print("\nComputed Metrics:")
    print(f"  Directivity: {result.directivity_dbi:.1f} dBi")
    print(f"  HPBW: {result.hpbw_theta_deg:.1f}°")
    print(f"  Peak SLL: {result.peak_sll_db:.1f} dB")
    print(f"  Grating lobes: {'YES ⚠' if result.grating_lobe_warning else 'No'}")

    # Plot 3D radiation pattern
    fig_3d = plot_3d_radiation_pattern(
        result,
        title="5G mmWave Base Station - 8x8 UPA @ 28 GHz",
    )
    fig_3d.savefig("5g_3d_pattern.png", dpi=300, facecolor=COLORS["background"])
    print("\nSaved: 5g_3d_pattern.png")

    # Plot 2D polar cut
    fig_2d = plot_2d_polar_cut(
        result,
        title="5G Base Station - Azimuth Cut",
    )
    fig_2d.savefig("5g_2d_polar.png", dpi=300, facecolor=COLORS["background"])
    print("Saved: 5g_2d_polar.png")

    # Window comparison
    fig_windows = plot_window_comparison(num_elements=16)
    fig_windows.savefig("5g_window_comparison.png", dpi=300, facecolor=COLORS["background"])
    print("Saved: 5g_window_comparison.png")

    # Beam steering demonstration
    print("\nBeam Steering Sweep:")
    fig_steer = plot_beam_steering_sweep(num_elements=16)
    fig_steer.savefig("5g_beam_steering.png", dpi=300, facecolor=COLORS["background"])
    print("Saved: 5g_beam_steering.png")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
