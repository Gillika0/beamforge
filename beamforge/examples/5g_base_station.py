"""5G Base Station Phased Array Demo.

Pre-configured demo for 5G mmWave base station beamforming.
Demonstrates beam steering, windowing, and array factor visualization.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from beamforge.core.array_theory import ArrayConfig, ArrayType, UniformPlanarArray
from beamforge.core.beamformer import Beamformer, BeamformerConfig, WindowType
from beamforge.visualization.antenna_plotter import (
    COLORS,
    plot_2d_polar_cut,
    plot_3d_radiation_pattern,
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
    fig_steer, axes = plt.subplots(2, 3, figsize=(15, 10), subplot_kw={"projection": "polar"})
    fig_steer.patch.set_facecolor(COLORS["background"])

    steering_angles = [-45, -30, -15, 0, 15, 30]
    theta_scan = np.linspace(-90, 90, 1801)
    theta_rad = np.radians(theta_scan)

    for idx, (angle, ax) in enumerate(zip(steering_angles, axes.flat)):
        ax.set_facecolor(COLORS["background"])

        bf_config = BeamformerConfig(
            window_type=WindowType.RECTANGULAR,
            num_elements=16,
            steering_angle_rad=np.radians(angle),
        )
        bf = Beamformer(bf_config)
        pattern = bf.compute_pattern(theta_scan)
        pattern_linear = np.abs(pattern) / np.max(np.abs(pattern))

        ax.plot(theta_rad, pattern_linear, color=COLORS["main_beam"], linewidth=1.5)
        ax.fill(theta_rad, pattern_linear, color=COLORS["main_beam"], alpha=0.15)
        ax.axhline(y=1/np.sqrt(2), color=COLORS["side_lobes"], linestyle="--", linewidth=0.8)

        ax.set_title(f"θ₀ = {angle}°", color=COLORS["text"], fontsize=11, pad=10)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.tick_params(colors=COLORS["text"], labelsize=6)
        ax.spines["polar"].set_color(COLORS["grid"])

    fig_steer.suptitle(
        "5G Beam Steering Sweep",
        color=COLORS["text"],
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_steer.savefig("5g_beam_steering.png", dpi=300, facecolor=COLORS["background"])
    print("Saved: 5g_beam_steering.png")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
