"""Antenna pattern visualization module.

Provides 3D radiation pattern plots and 2D polar cuts for antenna arrays.
Uses matplotlib with professional dark theme styling.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from numpy.typing import NDArray

from beamforge.core.array_theory import ArrayResult
from beamforge.core.beamformer import WindowType

# Professional dark theme colors
COLORS = {
    "background": "#0B0C10",
    "panel": "#1F2833",
    "main_beam": "#66FCF1",
    "side_lobes": "#45A29E",
    "grating_lobes": "#FF6B6B",
    "text": "#C5C6C7",
    "grid": "#333333",
    "accent": "#66FCF1",
}


def _mark_peak(
    ax: Axes3D,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    r: NDArray[np.float64],
) -> None:
    """Mark the maximum of a surface with a star marker."""
    flat = np.asarray(r)
    i_flat = int(np.argmax(flat))
    if flat.ndim == 1:
        it, ip = i_flat, 0
    else:
        it, ip = np.unravel_index(i_flat, flat.shape)
    ax.scatter(
        [x[it, ip]], [y[it, ip]], [z[it, ip]],
        color="#FFFFFF",
        s=90,
        marker="*",
        edgecolors="#0B0C10",
        linewidths=1.2,
        zorder=20,
    )


def create_dark_figure(figsize: tuple[int, int] = (10, 7)) -> Figure:
    """Create a figure with dark theme styling.

    Parameters:
        figsize: Figure size (width, height).

    Returns:
        Matplotlib Figure with dark theme.
    """
    fig = plt.figure(figsize=figsize, facecolor=COLORS["background"])
    return fig


def plot_3d_radiation_pattern(
    result: ArrayResult,
    title: str = "3D Radiation Pattern",
    figsize: tuple[int, int] = (10, 8),
    show_grating: bool = True,
    ax: Axes3D | None = None,
) -> Figure:
    """Plot 3D radiation pattern for ULA or UPA.

    Parameters:
        result: ArrayResult from array computation.
        title: Plot title.
        figsize: Figure size.
        show_grating: Whether to show grating lobe warning.
        ax: Optional existing 3D axes to draw into.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig = create_dark_figure(figsize)
        ax = fig.add_subplot(111, projection="3d", facecolor=COLORS["background"])
    else:
        fig = ax.get_figure()

    if result.array_factor_linear.ndim == 1:
        theta_rad = np.radians(result.theta_deg)
        r = result.array_factor_linear

        n_phi = 36
        phi_rad = np.linspace(0, 2 * np.pi, n_phi)
        THETA, PHI = np.meshgrid(theta_rad, phi_rad, indexing="ij")

        R = np.tile(r[:, None], (1, n_phi))

        x = R * np.sin(THETA)
        y = R * np.cos(THETA) * np.cos(PHI)
        z = R * np.cos(THETA) * np.sin(PHI)

        ax.plot_wireframe(x, y, z, color=COLORS["main_beam"], alpha=0.7, linewidth=0.5, rstride=2, cstride=2)
        _mark_peak(ax, x, y, z, r)
    else:
        # UPA: upper-dome 3D surface with peak marker and wireframe
        theta_rad = np.radians(result.theta_deg)
        phi_rad = np.radians(result.phi_deg)

        # Restrict to the upper hemisphere (theta <= 90 deg) for a clean dome.
        dome_idx = theta_rad <= np.pi / 2.0
        theta_dome = theta_rad[dome_idx]
        THETA, PHI = np.meshgrid(theta_dome, phi_rad, indexing="ij")

        r = result.array_factor_linear[dome_idx, :]
        x = r * np.sin(THETA) * np.cos(PHI)
        y = r * np.sin(THETA) * np.sin(PHI)
        z = r * np.cos(THETA)

        norm = plt.Normalize(r.min(), r.max())
        colors_array = plt.cm.viridis(norm(r))
        teal = np.array([0.4, 0.78, 0.93])
        cyan = np.array([0.4, 1.0, 0.95])
        mag = norm(r)[:, :, None]
        colors_rgb = (1 - mag) * teal + mag * cyan
        colors_array[:, :, :3] = colors_rgb

        ax.plot_surface(x, y, z, facecolors=colors_array, alpha=0.85, shade=True, antialiased=True, rstride=1, cstride=1)
        ax.plot_wireframe(x, y, z, color=COLORS["side_lobes"], alpha=0.35, linewidth=0.4, rstride=2, cstride=2)

        # Base ring at the ground plane to anchor the dome.
        peak_r = float(r.max())
        ring_phi = np.linspace(0, 2 * np.pi, 200)
        ax.plot(
            peak_r * np.cos(ring_phi),
            peak_r * np.sin(ring_phi),
            np.zeros_like(ring_phi),
            color=COLORS["side_lobes"],
            alpha=0.5,
            linewidth=0.8,
            linestyle="--",
        )
        _mark_peak(ax, x, y, z, r)

    ax.set_xlabel("X", color=COLORS["text"], fontsize=10)
    ax.set_ylabel("Y", color=COLORS["text"], fontsize=10)
    ax.set_zlabel("Z", color=COLORS["text"], fontsize=10)
    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold")

    # Style axes
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(COLORS["grid"])
    ax.yaxis.pane.set_edgecolor(COLORS["grid"])
    ax.zaxis.pane.set_edgecolor(COLORS["grid"])
    ax.tick_params(colors=COLORS["text"])
    try:
        ax.set_box_aspect((1, 1, 1))
    except (TypeError, NotImplementedError):
        pass

    # Add metrics text
    metrics_text = (
        f"Directivity: {result.directivity_dbi:.1f} dBi\n"
        f"HPBW: {result.hpbw_theta_deg:.1f}°\n"
        f"Peak SLL: {result.peak_sll_db:.1f} dB"
    )
    if result.grating_lobe_warning:
        metrics_text += "\n⚠ GRATING LOBES DETECTED"

    ax.text2D(
        0.02, 0.98, metrics_text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        color=COLORS["accent"],
        bbox={"boxstyle": "round", "facecolor": COLORS["panel"], "alpha": 0.8},
    )

    return fig


def plot_2d_polar_cut(
    result: ArrayResult,
    title: str = "2D Radiation Pattern",
    figsize: tuple[int, int] = (8, 8),
    show_grating: bool = True,
    ax: Axes | None = None,
) -> Figure:
    """Plot 2D polar radiation pattern (azimuth cut).

    Parameters:
        result: ArrayResult from array computation.
        title: Plot title.
        figsize: Figure size.
        show_grating: Whether to show grating lobe warning.
        ax: Optional existing polar axes to draw into.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig = create_dark_figure(figsize)
        ax = fig.add_subplot(111, polar=True, facecolor=COLORS["background"])
    else:
        fig = ax.get_figure()

    theta_rad = np.radians(result.theta_deg)
    r = result.array_factor_linear

    # Main beam
    ax.plot(theta_rad, r, color=COLORS["main_beam"], linewidth=2, label="Main Beam")

    # Fill area
    ax.fill(theta_rad, r, color=COLORS["main_beam"], alpha=0.2)

    # Mark grating lobes if present
    if show_grating and result.grating_lobe_warning:
        grating_mask = r > 0.9
        if np.any(grating_mask):
            ax.scatter(
                theta_rad[grating_mask],
                r[grating_mask],
                color=COLORS["grating_lobes"],
                s=50,
                zorder=5,
                label="Grating Lobes",
            )

    # 3dB reference line
    ax.axhline(
        y=1.0 / np.sqrt(2),
        color=COLORS["side_lobes"],
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="-3 dB",
    )

    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold", pad=20)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # Style
    ax.tick_params(colors=COLORS["text"])
    ax.spines["polar"].set_color(COLORS["grid"])
    ax.grid(color=COLORS["grid"], alpha=0.5)

    # Metrics overlay
    metrics_text = (
        f"HPBW: {result.hpbw_theta_deg:.1f}°\n"
        f"SLL: {result.peak_sll_db:.1f} dB\n"
        f"D: {result.directivity_dbi:.1f} dBi"
    )
    ax.text(
        0.02, 0.98, metrics_text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        color=COLORS["accent"],
        bbox={"boxstyle": "round", "facecolor": COLORS["panel"], "alpha": 0.8},
    )

    ax.legend(
        loc="lower right",
        fontsize=8,
        facecolor=COLORS["panel"],
        edgecolor=COLORS["grid"],
        framealpha=0.95,
        labelcolor="#FFFFFF",
    )

    return fig


def plot_window_comparison(
    num_elements: int = 16,
    steering_deg: float = 0.0,
    figsize: tuple[int, int] = (12, 8),
) -> Figure:
    """Compare all windowing functions side-by-side.

    Parameters:
        num_elements: Number of array elements.
        steering_deg: Steering angle (degrees).
        figsize: Figure size.

    Returns:
        Matplotlib Figure with 4 subplots.
    """
    from beamforge.core.beamformer import Beamformer, BeamformerConfig

    windows = [
        WindowType.RECTANGULAR,
        WindowType.HAMMING,
        WindowType.HANNING,
        WindowType.CHEBYSHEV,
    ]

    fig, axes = plt.subplots(2, 2, figsize=figsize, subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor(COLORS["background"])

    theta_scan = np.linspace(-180, 180, 3601)
    theta_rad = np.radians(theta_scan)

    for idx, (window_type, ax) in enumerate(zip(windows, axes.flat)):
        ax.set_facecolor(COLORS["background"])

        config = BeamformerConfig(
            window_type=window_type,
            num_elements=num_elements,
            steering_angle_rad=np.radians(steering_deg),
        )
        beamformer = Beamformer(config)
        pattern = beamformer.compute_pattern(theta_scan)
        pattern_linear = np.abs(pattern) / np.max(np.abs(pattern))

        ax.plot(theta_rad, pattern_linear, color=COLORS["main_beam"], linewidth=1.5)
        ax.fill(theta_rad, pattern_linear, color=COLORS["main_beam"], alpha=0.15)

        # 3dB line
        ax.axhline(y=1.0 / np.sqrt(2), color=COLORS["side_lobes"], linestyle="--", linewidth=0.8, alpha=0.7)

        ax.set_title(
            window_type.value.upper(),
            color=COLORS["text"],
            fontsize=12,
            fontweight="bold",
            pad=15,
        )
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.tick_params(colors=COLORS["text"], labelsize=7)
        ax.spines["polar"].set_color(COLORS["grid"])
        ax.grid(color=COLORS["grid"], alpha=0.5)

    fig.suptitle(
        f"Windowing Function Comparison (N={num_elements})",
        color=COLORS["text"],
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    return fig


def plot_beam_steering_sweep(
    num_elements: int = 16,
    steering_angles: tuple[float, ...] = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0),
    window_type: WindowType = WindowType.RECTANGULAR,
    figsize: tuple[int, int] = (15, 10),
) -> Figure:
    """Plot a beam steering sweep across multiple steering angles.

    Renders a 2x3 grid of polar patterns, one per steering angle.

    Parameters:
        num_elements: Number of array elements.
        steering_angles: Steering angles (degrees) to sweep.
        window_type: Window function to apply.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    from beamforge.core.beamformer import Beamformer, BeamformerConfig

    fig, axes = plt.subplots(2, 3, figsize=figsize, subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor(COLORS["background"])

    theta_scan = np.linspace(-90, 90, 1801)
    theta_rad = np.radians(theta_scan)

    for idx, (angle, ax) in enumerate(zip(steering_angles, axes.flat)):
        ax.set_facecolor(COLORS["background"])

        bf_config = BeamformerConfig(
            window_type=window_type,
            num_elements=num_elements,
            steering_angle_rad=np.radians(angle),
        )
        bf = Beamformer(bf_config)
        pattern = bf.compute_pattern(theta_scan)
        pattern_linear = np.abs(pattern) / np.max(np.abs(pattern))

        ax.plot(theta_rad, pattern_linear, color=COLORS["main_beam"], linewidth=1.5)
        ax.fill(theta_rad, pattern_linear, color=COLORS["main_beam"], alpha=0.15)
        ax.axhline(y=1.0 / np.sqrt(2), color=COLORS["side_lobes"], linestyle="--", linewidth=0.8)

        ax.set_title(f"\u03b8\u2080 = {angle:+.0f}\u00b0", color=COLORS["text"], fontsize=11, pad=10)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.tick_params(colors=COLORS["text"], labelsize=6)
        ax.spines["polar"].set_color(COLORS["grid"])

    fig.suptitle(
        f"Beam Steering Sweep (N={num_elements})",
        color=COLORS["text"],
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    return fig


def plot_beamforming_comparison(
    theta_scan: NDArray[np.float64],
    ideal_pattern: NDArray[np.float64],
    quantized_pattern: NDArray[np.float64],
    title: str = "Phase Quantization Effect",
    figsize: tuple[int, int] = (10, 6),
) -> Figure:
    """Plot comparison of ideal vs quantized beamforming.

    Parameters:
        theta_scan: Theta angles (degrees).
        ideal_pattern: Ideal pattern (linear).
        quantized_pattern: Quantized pattern (linear).
        title: Plot title.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    fig = create_dark_figure(figsize)
    ax = fig.add_subplot(111, facecolor=COLORS["background"])

    theta_rad = np.radians(theta_scan)

    ax.plot(
        theta_rad, ideal_pattern,
        color=COLORS["main_beam"], linewidth=2, label="Ideal", alpha=0.9,
    )
    ax.plot(
        theta_rad, quantized_pattern,
        color=COLORS["grating_lobes"], linewidth=1.5, linestyle="--", label="Quantized", alpha=0.8,
    )

    # 3dB line
    ax.axhline(
        y=1.0 / np.sqrt(2),
        color=COLORS["side_lobes"],
        linestyle=":",
        linewidth=1,
        alpha=0.5,
    )

    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold")
    ax.set_xlabel("Angle (degrees)", color=COLORS["text"], fontsize=11)
    ax.set_ylabel("Normalized Magnitude", color=COLORS["text"], fontsize=11)
    ax.set_facecolor(COLORS["background"])

    # Style
    ax.tick_params(colors=COLORS["text"])
    ax.spines["bottom"].set_color(COLORS["grid"])
    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, color=COLORS["grid"])

    ax.legend(
        loc="upper right",
        fontsize=10,
        facecolor=COLORS["panel"],
        edgecolor=COLORS["grid"],
        framealpha=0.95,
        labelcolor="#FFFFFF",
    )

    return fig
