"""
Visualization utilities for molecular optimization.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def plot_optimization_curve(
    histories: Dict[str, List[Tuple[Any, float]]],
    title: str = "Optimization Progress",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot optimization curves for multiple agents.

    Args:
        histories: Dict of {agent_name: [(molecule, score), ...]}
        title: Plot title
        save_path: If provided, save figure to this path
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available for plotting")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    # Left plot: Best score over time
    ax1 = axes[0]
    for (name, history), color in zip(histories.items(), colors):
        scores = [s for _, s in history]
        best_so_far = np.maximum.accumulate(scores)
        ax1.plot(best_so_far, label=name, color=color, linewidth=2)

    ax1.set_xlabel("Queries")
    ax1.set_ylabel("Best Score")
    ax1.set_title("Best Score vs. Queries")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right plot: Score distribution
    ax2 = axes[1]
    for (name, history), color in zip(histories.items(), colors):
        scores = [s for _, s in history]
        ax2.hist(scores, bins=30, alpha=0.5, label=name, color=color)

    ax2.set_xlabel("Score")
    ax2.set_ylabel("Count")
    ax2.set_title("Score Distribution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()

    plt.close()


def plot_chemical_space(
    molecules: List[Any],
    scores: Optional[List[float]] = None,
    method: str = "pca",
    title: str = "Chemical Space",
    save_path: Optional[str] = None,
) -> None:
    """
    Visualize molecules in 2D chemical space.

    Args:
        molecules: List of Molecule objects
        scores: Optional scores for coloring
        method: Dimensionality reduction method ("pca" or "tsne")
        title: Plot title
        save_path: If provided, save figure to this path
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available for plotting")
        return

    # Get fingerprints
    fps = np.vstack([mol.get_fingerprint() for mol in molecules])

    # Dimensionality reduction
    if method == "pca":
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2)
        coords = reducer.fit_transform(fps)
    elif method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, perplexity=min(30, len(molecules) - 1))
        coords = reducer.fit_transform(fps)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    if scores is not None:
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=scores, cmap="viridis", alpha=0.7, s=50
        )
        plt.colorbar(scatter, label="Score")
    else:
        ax.scatter(coords[:, 0], coords[:, 1], alpha=0.7, s=50)

    ax.set_xlabel(f"{method.upper()} Component 1")
    ax.set_ylabel(f"{method.upper()} Component 2")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()

    plt.close()


def plot_regret_curve(
    histories: Dict[str, List[Tuple[Any, float]]],
    optimal_score: float,
    title: str = "Regret Curve",
    save_path: Optional[str] = None,
) -> None:
    """Plot simple regret over optimization."""
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available for plotting")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for (name, history), color in zip(histories.items(), colors):
        scores = [s for _, s in history]
        best_so_far = np.maximum.accumulate(scores)
        regret = optimal_score - best_so_far
        regret = np.maximum(0, regret)

        ax.plot(regret, label=name, color=color, linewidth=2)

    ax.set_xlabel("Queries")
    ax.set_ylabel("Simple Regret")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()

    plt.close()


def plot_acquisition_landscape(
    acquisition_values: Dict[str, float],
    top_k: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Plot acquisition function values for top candidates."""
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available for plotting")
        return

    # Sort by acquisition value
    sorted_items = sorted(
        acquisition_values.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    smiles = [s[:20] + "..." if len(s) > 20 else s for s, _ in sorted_items]
    values = [v for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(range(len(smiles)), values)
    ax.set_yticks(range(len(smiles)))
    ax.set_yticklabels(smiles, fontsize=8)
    ax.set_xlabel("Acquisition Value")
    ax.set_title("Top Candidates by Acquisition Function")
    ax.invert_yaxis()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()

    plt.close()
