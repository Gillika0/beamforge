"""Aircraft Radar Phased Array Demo.

Pre-configured demo for aircraft radar beamforming.
Demonstrates ULA beam steering, grating lobes, and windowing trade-offs.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from beamforge.core.array_theory import ArrayConfig, ArrayType, UniformLinearArray
from beamforge.core.beamformer import Beamformer, BeamformerConfig, WindowType
from beamforge.visualization.antenna_plotter import (
    COLORS,
    plot_2d_polar_cut,
    plot_3d_radiation_pattern,
)


def _enable_unicode_console() -> None:
    """Reconfigure stdout for UTF-8 so unicode symbols work on Windows."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


_enable_unicode_console()


def run_demo() -> None:
    """Run aircraft radar demo."""
    print("=" * 60)
    print("  Aircraft Radar Phased Array Demo")
    print("=" * 60)

    # Configuration: 32-element ULA at 10 GHz (X-band radar)
    config = ArrayConfig(
        array_type=ArrayType.ULA,
        frequency_hz=10e9,  # 10 GHz X-band
        nx=32,
        ny=1,
        spacing_lambda=0.5,
        steering_theta_deg=0.0,
        steering_phi_deg=0.0,
    )

    print("\nRadar Array Configuration:")
    print(f"  Type: ULA ({config.nx} elements)")
    print(f"  Frequency: {config.frequency_hz/1e9:.1f} GHz (X-band)")
    print(f"  Spacing: {config.spacing_lambda}λ")
    print(f"  Wavelength: {config.wavelength*1000:.2f} mm")

    # Create array
    ula = UniformLinearArray(config)
    result = ula.compute()

    print("\nComputed Metrics:")
    print(f"  Directivity: {result.directivity_dbi:.1f} dBi")
    print(f"  HPBW: {result.hpbw_theta_deg:.1f}°")
    print(f"  Peak SLL: {result.peak_sll_db:.1f} dB")
    print(f"  Grating lobes: {'YES ⚠' if result.grating_lobe_warning else 'No'}")

    # Plot radiation pattern
    fig = plot_3d_radiation_pattern(
        result,
        title="Aircraft Radar - 32-element ULA @ 10 GHz",
    )
    fig.savefig("radar_3d_pattern.png", dpi=300, facecolor=COLORS["background"])
    print("\nSaved: radar_3d_pattern.png")

    # 2D polar cut
    fig_2d = plot_2d_polar_cut(
        result,
        title="Radar Array - Azimuth Cut",
    )
    fig_2d.savefig("radar_2d_polar.png", dpi=300, facecolor=COLORS["background"])
    print("Saved: radar_2d_polar.png")

    # Demonstrate grating lobe effect
    print("\n--- Grating Lobe Demonstration ---")
    fig_grating, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={"projection": "polar"})
    fig_grating.patch.set_facecolor(COLORS["background"])

    spacings = [0.5, 0.75, 1.0]
    theta_scan = np.linspace(-180, 180, 3601)
    theta_rad = np.radians(theta_scan)

    for idx, (spacing, ax) in enumerate(zip(spacings, axes)):
        ax.set_facecolor(COLORS["background"])

        cfg = ArrayConfig(
            array_type=ArrayType.ULA,
            nx=16,
            spacing_lambda=spacing,
        )
        ula_test = UniformLinearArray(cfg)
        result_test = ula_test.compute(theta_scan=theta_scan)

        ax.plot(theta_rad, result_test.array_factor_linear, color=COLORS["main_beam"], linewidth=1.5)
        ax.fill(theta_rad, result_test.array_factor_linear, color=COLORS["main_beam"], alpha=0.15)
        ax.axhline(y=1/np.sqrt(2), color=COLORS["side_lobes"], linestyle="--", linewidth=0.8)

        warning = "⚠ GL" if result_test.grating_lobe_warning else ""
        ax.set_title(
            f"d/λ = {spacing} {warning}",
            color=COLORS["text"],
            fontsize=11,
            pad=10,
        )
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.tick_params(colors=COLORS["text"], labelsize=6)
        ax.spines["polar"].set_color(COLORS["grid"])

    fig_grating.suptitle(
        "Grating Lobe Effect with Element Spacing",
        color=COLORS["text"],
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig_grating.savefig("radar_grating_lobes.png", dpi=300, facecolor=COLORS["background"], bbox_inches="tight")
    print("Saved: radar_grating_lobes.png")

    # Windowing trade-offs
    print("\n--- Windowing Trade-offs for Radar ---")
    windows = [
        (WindowType.RECTANGULAR, "Rectangular"),
        (WindowType.CHEBYSHEV, "Chebyshev (-30 dB)"),
        (WindowType.TAYLOR, "Taylor (-35 dB)"),
    ]

    print(f"  {'Window':<25} {'HPBW (°)':>10} {'SLL (dB)':>10}")
    print("  " + "-" * 47)

    for window_type, name in windows:
        bf_config = BeamformerConfig(
            window_type=window_type,
            num_elements=32,
        )
        bf = Beamformer(bf_config)
        beam_weights = bf.compute_weights().weights

        probe = UniformLinearArray(
            ArrayConfig(array_type=ArrayType.ULA, nx=32, ny=1, spacing_lambda=0.5)
        )
        probe_result = probe.compute(weights=beam_weights)

        print(f"  {name:<25} {probe_result.hpbw_theta_deg:>10.1f} {probe_result.peak_sll_db:>10.1f}")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
