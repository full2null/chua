"""
Visualization module for Chua's Circuit.

Provides various plotting functions to visualize the chaotic behavior
and n-scroll attractor structure of Chua's circuit.
"""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from circuit import ChuaCircuit


def plot_attractor_3d(
    trajectory: np.ndarray,
    title: str = "Chua's Circuit Attractor",
    figsize: Tuple[int, int] = (10, 8),
    color: str = "viridis",
    linewidth: float = 0.3,
    alpha: float = 0.8,
    elev: float = 25,
    azim: float = 45,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot 3D attractor of Chua's circuit.

    Args:
        trajectory: Array of shape (n, 3) containing [x, y, z] values
        title: Plot title
        figsize: Figure size
        color: Colormap name or single color
        linewidth: Line width
        alpha: Transparency
        elev: Elevation angle for 3D view
        azim: Azimuth angle for 3D view
        show: Whether to display the plot
        save_path: Path to save the figure

    Returns:
        matplotlib Figure object
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    x, y, z = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

    # Use scatter for fast rendering with color gradient
    t = np.linspace(0, 1, len(x))
    ax.scatter(x, y, z, c=t, cmap=color, s=0.1, alpha=alpha)

    ax.set_xlabel("X (V₁)", fontsize=12)
    ax.set_ylabel("Y (V₂)", fontsize=12)
    ax.set_zlabel("Z (I_L)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.view_init(elev=elev, azim=azim)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=color, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    cbar.set_label("Time progression", fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_attractor_2d_projections(
    trajectory: np.ndarray,
    title: str = "Chua's Circuit - 2D Projections",
    figsize: Tuple[int, int] = (15, 5),
    color: str = "blue",
    linewidth: float = 0.2,
    alpha: float = 0.5,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot 2D projections of the attractor (XY, XZ, YZ planes).

    Args:
        trajectory: Array of shape (n, 3)
        title: Plot title
        figsize: Figure size
        color: Line color
        linewidth: Line width
        alpha: Transparency
        show: Whether to display
        save_path: Path to save

    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    x, y, z = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

    # X-Y projection
    axes[0].plot(x, y, color=color, linewidth=linewidth, alpha=alpha)
    axes[0].set_xlabel("X (V₁)", fontsize=11)
    axes[0].set_ylabel("Y (V₂)", fontsize=11)
    axes[0].set_title("X-Y Projection", fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_aspect("equal", adjustable="datalim")

    # X-Z projection
    axes[1].plot(x, z, color=color, linewidth=linewidth, alpha=alpha)
    axes[1].set_xlabel("X (V₁)", fontsize=11)
    axes[1].set_ylabel("Z (I_L)", fontsize=11)
    axes[1].set_title("X-Z Projection", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    # Y-Z projection
    axes[2].plot(y, z, color=color, linewidth=linewidth, alpha=alpha)
    axes[2].set_xlabel("Y (V₂)", fontsize=11)
    axes[2].set_ylabel("Z (I_L)", fontsize=11)
    axes[2].set_title("Y-Z Projection", fontsize=12)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_time_series(
    trajectory: np.ndarray,
    dt: float = 0.01,
    title: str = "Chua's Circuit - Time Series",
    figsize: Tuple[int, int] = (14, 8),
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot time series of x, y, z variables.

    Args:
        trajectory: Array of shape (n, 3)
        dt: Time step
        title: Plot title
        figsize: Figure size
        show: Whether to display
        save_path: Path to save

    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    t = np.arange(len(trajectory)) * dt
    x, y, z = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

    axes[0].plot(t, x, "b-", linewidth=0.5)
    axes[0].set_ylabel("X (V₁)", fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, y, "g-", linewidth=0.5)
    axes[1].set_ylabel("Y (V₂)", fontsize=11)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, z, "r-", linewidth=0.5)
    axes[2].set_ylabel("Z (I_L)", fontsize=11)
    axes[2].set_xlabel("Time (s)", fontsize=11)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_n_scroll_structure(
    circuit: ChuaCircuit,
    trajectory: np.ndarray,
    figsize: Tuple[int, int] = (12, 10),
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualize n-scroll attractor structure with scroll boundaries.

    Highlights the piecewise regions of f(x) that create each scroll.

    Args:
        circuit: ChuaCircuit instance
        trajectory: Simulation trajectory
        figsize: Figure size
        show: Whether to display
        save_path: Path to save

    Returns:
        matplotlib Figure object
    """
    fig = plt.figure(figsize=figsize)

    # 3D attractor with scroll regions
    ax1 = fig.add_subplot(221, projection="3d")
    x, y, z = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

    # Color points by scroll region
    threshold = 2 * circuit.a * circuit.c
    colors = np.zeros(len(x))

    if circuit.c > 0:
        for i in range(len(x)):
            # Determine which scroll region
            region_idx = (
                int((x[i] + threshold) / (2 * circuit.a)) if threshold > 0 else 0
            )
            colors[i] = region_idx

    scatter = ax1.scatter(x, y, z, c=colors, cmap="tab10", s=0.1, alpha=0.6)
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.set_title(
        f"{circuit.n_scroll}-Scroll Attractor", fontsize=12, fontweight="bold"
    )

    # Add vertical planes at scroll boundaries
    if threshold > 0:
        for i in range(-circuit.c, circuit.c + 1):
            boundary = i * 2 * circuit.a
            if abs(boundary) <= threshold:
                y_range = np.linspace(y.min(), y.max(), 10)
                z_range = np.linspace(z.min(), z.max(), 10)
                Y_plane, Z_plane = np.meshgrid(y_range, z_range)
                X_plane = np.full_like(Y_plane, boundary)
                ax1.plot_surface(X_plane, Y_plane, Z_plane, alpha=0.1, color="gray")

    # X-Y projection with scroll boundaries
    ax2 = fig.add_subplot(222)
    scatter2 = ax2.scatter(x, y, c=colors, cmap="tab10", s=0.5, alpha=0.5)
    ax2.set_xlabel("X (V₁)")
    ax2.set_ylabel("Y (V₂)")
    ax2.set_title("X-Y Projection with Scroll Regions")
    ax2.grid(True, alpha=0.3)

    # Draw scroll boundaries
    if threshold > 0:
        for i in range(-circuit.c, circuit.c + 1):
            boundary = i * 2 * circuit.a
            ax2.axvline(x=boundary, color="red", linestyle="--", alpha=0.5, linewidth=1)
    ax2.axvline(
        x=threshold,
        color="darkred",
        linestyle="-",
        alpha=0.7,
        linewidth=1.5,
        label="±2ac",
    )
    ax2.axvline(x=-threshold, color="darkred", linestyle="-", alpha=0.7, linewidth=1.5)
    ax2.legend()

    # Nonlinear function f(x)
    ax3 = fig.add_subplot(223)
    x_range = (
        np.linspace(-threshold * 1.5, threshold * 1.5, 1000)
        if threshold > 0
        else np.linspace(-5, 5, 1000)
    )
    f_values = np.array([circuit.f(xi) for xi in x_range])

    ax3.plot(x_range, f_values, "b-", linewidth=2)
    ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax3.axvline(x=0, color="black", linestyle="-", linewidth=0.5)

    # Mark boundaries
    if threshold > 0:
        ax3.axvline(
            x=threshold,
            color="red",
            linestyle="--",
            alpha=0.7,
            label=f"x = ±{threshold:.2f} (2ac)",
        )
        ax3.axvline(x=-threshold, color="red", linestyle="--", alpha=0.7)

    ax3.set_xlabel("x")
    ax3.set_ylabel("f(x)")
    ax3.set_title("Nonlinear Function f(x)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # Histogram of x values (shows scroll distribution)
    ax4 = fig.add_subplot(224)
    ax4.hist(x, bins=100, density=True, alpha=0.7, color="steelblue", edgecolor="none")
    ax4.set_xlabel("X value")
    ax4.set_ylabel("Density")
    ax4.set_title("Distribution of X (Scroll Occupancy)")
    ax4.grid(True, alpha=0.3)

    # Mark scroll regions
    if threshold > 0:
        for i in range(-circuit.c, circuit.c + 1):
            boundary = i * 2 * circuit.a
            ax4.axvline(x=boundary, color="red", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_scroll_comparison(
    n_scroll_values: list = [2, 3, 4, 6],
    num_steps: int = 50000,
    figsize: Tuple[int, int] = (16, 12),
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare attractors with different n-scroll values.

    Args:
        n_scroll_values: List of n_scroll values to compare
        num_steps: Number of simulation steps
        figsize: Figure size
        show: Whether to display
        save_path: Path to save

    Returns:
        matplotlib Figure object
    """
    n_plots = len(n_scroll_values)
    fig = plt.figure(figsize=figsize)
    fig.suptitle("Comparison of n-Scroll Attractors", fontsize=16, fontweight="bold")

    for idx, n in enumerate(n_scroll_values):
        # Create circuit and simulate
        circuit = ChuaCircuit(n_scroll=n)
        trajectory = circuit.simulate(
            initial_state=(0.1, 0.0, 0.0),
            dt=0.01,
            num_steps=num_steps,
        )

        # Skip transient
        trajectory = trajectory[5000:]

        x, y, z = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

        # 3D subplot
        ax = fig.add_subplot(2, n_plots, idx + 1, projection="3d")
        ax.plot(x, y, z, linewidth=0.2, alpha=0.7)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"{n}-Scroll (c={circuit.c}, d={'π' if circuit.d != 0 else '0'})")

        # X-Y projection
        ax2 = fig.add_subplot(2, n_plots, n_plots + idx + 1)
        ax2.plot(x, y, linewidth=0.1, alpha=0.5)
        ax2.set_xlabel("X")
        ax2.set_ylabel("Y")
        ax2.set_title(f"{n}-Scroll X-Y")
        ax2.grid(True, alpha=0.3)

        # Draw scroll boundaries
        threshold = 2 * circuit.a * circuit.c
        if threshold > 0:
            ax2.axvline(x=threshold, color="red", linestyle="--", alpha=0.5)
            ax2.axvline(x=-threshold, color="red", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_bit_sequence(
    bits: np.ndarray,
    window_size: int = 1000,
    title: str = "Binary Random Sequence",
    figsize: Tuple[int, int] = (14, 6),
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualize generated binary sequence.

    Args:
        bits: Binary array
        window_size: Number of bits to show in detail view
        title: Plot title
        figsize: Figure size
        show: Whether to display
        save_path: Path to save

    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Bit pattern (first window_size bits)
    ax1 = axes[0, 0]
    show_bits = bits[:window_size]
    ax1.imshow(
        show_bits.reshape(-1, 100).T,
        aspect="auto",
        cmap="binary",
        interpolation="nearest",
    )
    ax1.set_xlabel("Bit position (x100)")
    ax1.set_ylabel("Bit index mod 100")
    ax1.set_title(f"Bit Pattern (first {window_size} bits)")

    # Running proportion of 1s
    ax2 = axes[0, 1]
    cumsum = np.cumsum(bits)
    positions = np.arange(1, len(bits) + 1)
    proportions = cumsum / positions
    ax2.plot(proportions, linewidth=0.5)
    ax2.axhline(y=0.5, color="red", linestyle="--", label="Expected (0.5)")
    ax2.set_xlabel("Number of bits")
    ax2.set_ylabel("Proportion of 1s")
    ax2.set_title("Running Proportion of 1s")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Histogram of run lengths
    ax3 = axes[1, 0]
    runs = []
    current_run = 1
    for i in range(1, len(bits)):
        if bits[i] == bits[i - 1]:
            current_run += 1
        else:
            runs.append(current_run)
            current_run = 1
    runs.append(current_run)

    ax3.hist(
        runs, bins=range(1, max(runs) + 2), density=True, alpha=0.7, edgecolor="black"
    )
    ax3.set_xlabel("Run length")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Distribution of Run Lengths")
    ax3.grid(True, alpha=0.3)

    # Byte value distribution
    ax4 = axes[1, 1]
    num_bytes = len(bits) // 8
    byte_values = []
    for i in range(num_bytes):
        byte_val = 0
        for j in range(8):
            byte_val = (byte_val << 1) | bits[i * 8 + j]
        byte_values.append(byte_val)

    ax4.hist(byte_values, bins=64, density=True, alpha=0.7, edgecolor="none")
    ax4.axhline(y=1 / 256, color="red", linestyle="--", label="Expected (uniform)")
    ax4.set_xlabel("Byte value")
    ax4.set_ylabel("Density")
    ax4.set_title("Distribution of Byte Values")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def create_animation_data(
    circuit: ChuaCircuit,
    num_steps: int = 10000,
    dt: float = 0.01,
) -> np.ndarray:
    """
    Generate trajectory data for animation.

    Args:
        circuit: ChuaCircuit instance
        num_steps: Number of steps
        dt: Time step

    Returns:
        Trajectory array
    """
    return circuit.simulate(
        initial_state=(0.1, 0.0, 0.0),
        dt=dt,
        num_steps=num_steps,
    )


if __name__ == "__main__":
    print("Chua's Circuit Visualization")
    print("=" * 50)

    # Create circuit and simulate
    print("\nSimulating 2-scroll attractor...")
    circuit = ChuaCircuit(n_scroll=2)
    trajectory = circuit.simulate(
        initial_state=(0.1, 0.0, 0.0),
        dt=0.01,
        num_steps=100000,
    )

    # Skip transient phase
    trajectory = trajectory[10000:]
    print(f"Trajectory shape: {trajectory.shape}")
    print(f"X range: [{trajectory[:, 0].min():.4f}, {trajectory[:, 0].max():.4f}]")
    print(f"Y range: [{trajectory[:, 1].min():.4f}, {trajectory[:, 1].max():.4f}]")
    print(f"Z range: [{trajectory[:, 2].min():.4f}, {trajectory[:, 2].max():.4f}]")

    # Plot n-scroll structure
    print("\nPlotting n-scroll structure...")
    plot_n_scroll_structure(circuit, trajectory, show=True)

    # Plot 3D attractor
    print("\nPlotting 3D attractor...")
    plot_attractor_3d(trajectory, title=f"{circuit.n_scroll}-Scroll Chua Attractor")

    # Plot 2D projections
    print("\nPlotting 2D projections...")
    plot_attractor_2d_projections(trajectory)

    # Plot time series
    print("\nPlotting time series...")
    plot_time_series(trajectory[:10000])

    # Compare different n-scroll values
    print("\nComparing different n-scroll attractors...")
    plot_scroll_comparison(n_scroll_values=[2, 3, 4, 6])

    # Visualize bit sequence
    print("\nGenerating and visualizing bit sequence...")
    from generator import ChuaRandomGenerator

    rng = ChuaRandomGenerator.create_with_time_seed()
    bits = rng.generate_bits_xor(10000)
    plot_bit_sequence(bits, title="Chua's Circuit Random Bits")

    print("\nDone!")
