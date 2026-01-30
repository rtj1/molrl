"""
Evaluation metrics for molecular optimization.

Comprehensive metrics for benchmarking optimization algorithms,
following best practices from PMO benchmark and GuacaMol.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np

from ..environment.molecule import Molecule, MoleculeLibrary
from ..environment.oracle import OracleBase, OracleResult
from ..agents.base import AgentBase, OptimizationResult


def compute_sample_efficiency(
    history: List[Tuple[Molecule, float]],
    threshold: float,
) -> int:
    """
    Compute number of queries needed to reach threshold.

    Key metric for drug discovery where queries are expensive.

    Args:
        history: List of (molecule, score) pairs
        threshold: Target score threshold

    Returns:
        Number of queries to reach threshold, or len(history) if not reached
    """
    best_so_far = float("-inf")
    for i, (mol, score) in enumerate(history):
        best_so_far = max(best_so_far, score)
        if best_so_far >= threshold:
            return i + 1
    return len(history)


def compute_regret(
    history: List[Tuple[Molecule, float]],
    optimal_score: float,
) -> np.ndarray:
    """
    Compute simple regret over optimization trajectory.

    Regret measures gap between current best and optimal.

    Args:
        history: List of (molecule, score) pairs
        optimal_score: Known or estimated optimal score

    Returns:
        Array of regret values at each step
    """
    best_so_far = float("-inf")
    regrets = []

    for mol, score in history:
        best_so_far = max(best_so_far, score)
        regret = optimal_score - best_so_far
        regrets.append(max(0, regret))

    return np.array(regrets)


def compute_cumulative_regret(
    history: List[Tuple[Molecule, float]],
    optimal_score: float,
) -> float:
    """Compute sum of regrets (area under regret curve)."""
    regrets = compute_regret(history, optimal_score)
    return np.sum(regrets)


def compute_diversity(
    molecules: List[Molecule],
    sample_size: int = 100,
) -> float:
    """
    Compute molecular diversity (average pairwise Tanimoto distance).

    High diversity indicates exploration of chemical space.

    Args:
        molecules: List of molecules to evaluate
        sample_size: Max molecules to sample for efficiency

    Returns:
        Average pairwise Tanimoto distance [0, 1]
    """
    if len(molecules) < 2:
        return 0.0

    # Sample for efficiency
    if len(molecules) > sample_size:
        indices = np.random.choice(len(molecules), size=sample_size, replace=False)
        molecules = [molecules[i] for i in indices]

    fps = np.vstack([mol.get_fingerprint() for mol in molecules])
    n = len(fps)

    total_distance = 0.0
    count = 0

    for i in range(n):
        for j in range(i + 1, n):
            # Tanimoto similarity
            intersection = np.sum(np.minimum(fps[i], fps[j]))
            union = np.sum(np.maximum(fps[i], fps[j]))
            similarity = intersection / (union + 1e-8)
            total_distance += (1 - similarity)
            count += 1

    return total_distance / count if count > 0 else 0.0


def compute_novelty(
    generated: List[Molecule],
    reference: List[Molecule],
) -> float:
    """
    Compute fraction of generated molecules not in reference set.

    Args:
        generated: Newly generated/selected molecules
        reference: Reference set (e.g., training molecules)

    Returns:
        Fraction of novel molecules [0, 1]
    """
    if not generated:
        return 0.0

    reference_smiles = {mol.smiles for mol in reference}
    novel_count = sum(
        1 for mol in generated
        if mol.smiles not in reference_smiles
    )

    return novel_count / len(generated)


def compute_top_k_scores(
    history: List[Tuple[Molecule, float]],
    k: int = 10,
) -> Tuple[float, float, float]:
    """
    Compute statistics of top-k scores found.

    Common metric in molecular optimization benchmarks.

    Returns:
        (mean, median, max) of top-k scores
    """
    scores = sorted([score for _, score in history], reverse=True)[:k]

    if not scores:
        return 0.0, 0.0, 0.0

    return np.mean(scores), np.median(scores), max(scores)


def compute_auc_top_k(
    history: List[Tuple[Molecule, float]],
    k: int = 10,
    normalize: bool = True,
) -> float:
    """
    Compute area under top-k curve.

    Measures how quickly top-k set improves over optimization.

    Args:
        history: Optimization history
        k: Number of top molecules to track
        normalize: Whether to normalize by max possible AUC

    Returns:
        AUC score
    """
    top_k_means = []
    seen_scores = []

    for mol, score in history:
        seen_scores.append(score)
        top_k = sorted(seen_scores, reverse=True)[:k]
        top_k_means.append(np.mean(top_k))

    auc = np.trapz(top_k_means)

    if normalize:
        # Normalize by assuming best score found immediately
        max_auc = top_k_means[-1] * len(history)
        return auc / max_auc if max_auc > 0 else 0

    return auc


@dataclass
class EvaluationMetrics:
    """Container for all evaluation metrics."""

    # Core metrics
    best_score: float = 0.0
    final_best_smiles: str = ""
    n_queries: int = 0

    # Sample efficiency
    queries_to_threshold: Dict[float, int] = field(default_factory=dict)

    # Regret
    simple_regret: float = 0.0
    cumulative_regret: float = 0.0

    # Top-k metrics
    top_1: float = 0.0
    top_10_mean: float = 0.0
    top_10_median: float = 0.0
    auc_top_10: float = 0.0

    # Diversity
    diversity: float = 0.0
    novelty: float = 0.0

    # Timing
    total_time: float = 0.0
    time_per_query: float = 0.0

    @classmethod
    def from_result(
        cls,
        result: OptimizationResult,
        optimal_score: Optional[float] = None,
        thresholds: Optional[List[float]] = None,
        reference_molecules: Optional[List[Molecule]] = None,
    ) -> "EvaluationMetrics":
        """Compute all metrics from optimization result."""
        history = result.history
        molecules = [mol for mol, _ in history]
        scores = [score for _, score in history]

        metrics = cls(
            best_score=result.best_score,
            final_best_smiles=result.best_molecule.smiles if result.best_molecule else "",
            n_queries=result.n_queries,
        )

        # Sample efficiency at thresholds
        if thresholds:
            for threshold in thresholds:
                metrics.queries_to_threshold[threshold] = compute_sample_efficiency(
                    history, threshold
                )

        # Regret
        if optimal_score is not None:
            regrets = compute_regret(history, optimal_score)
            metrics.simple_regret = regrets[-1] if len(regrets) > 0 else 0
            metrics.cumulative_regret = compute_cumulative_regret(history, optimal_score)

        # Top-k
        metrics.top_1 = result.best_score
        mean, median, _ = compute_top_k_scores(history, k=10)
        metrics.top_10_mean = mean
        metrics.top_10_median = median
        metrics.auc_top_10 = compute_auc_top_k(history, k=10)

        # Diversity
        metrics.diversity = compute_diversity(molecules)

        # Novelty
        if reference_molecules:
            metrics.novelty = compute_novelty(molecules, reference_molecules)

        # Timing
        if "total_time" in result.metadata:
            metrics.total_time = result.metadata["total_time"]
            metrics.time_per_query = metrics.total_time / max(1, metrics.n_queries)

        return metrics

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "best_score": self.best_score,
            "final_best_smiles": self.final_best_smiles,
            "n_queries": self.n_queries,
            "queries_to_threshold": self.queries_to_threshold,
            "simple_regret": self.simple_regret,
            "cumulative_regret": self.cumulative_regret,
            "top_1": self.top_1,
            "top_10_mean": self.top_10_mean,
            "top_10_median": self.top_10_median,
            "auc_top_10": self.auc_top_10,
            "diversity": self.diversity,
            "novelty": self.novelty,
            "total_time": self.total_time,
            "time_per_query": self.time_per_query,
        }


class Benchmarker:
    """
    Benchmark optimization algorithms on standard tasks.

    Follows PMO benchmark methodology for fair comparison.
    """

    def __init__(
        self,
        oracle: OracleBase,
        library: MoleculeLibrary,
        optimal_score: Optional[float] = None,
        thresholds: Optional[List[float]] = None,
        n_runs: int = 5,
    ):
        self.oracle = oracle
        self.library = library
        self.optimal_score = optimal_score
        self.thresholds = thresholds or [0.5, 0.7, 0.9]
        self.n_runs = n_runs

        self._results: Dict[str, List[EvaluationMetrics]] = {}

    def run_agent(
        self,
        agent: AgentBase,
        agent_name: str,
        n_iterations: int = 100,
        batch_size: int = 1,
    ) -> List[EvaluationMetrics]:
        """Run agent multiple times and collect metrics."""
        metrics_list = []

        for run in range(self.n_runs):
            # Reset
            agent.reset()
            self.oracle.reset()

            # Run optimization
            result = agent.optimize(
                oracle=self.oracle,
                library=self.library,
                n_iterations=n_iterations,
                batch_size=batch_size,
            )

            # Compute metrics
            metrics = EvaluationMetrics.from_result(
                result,
                optimal_score=self.optimal_score,
                thresholds=self.thresholds,
            )
            metrics_list.append(metrics)

        self._results[agent_name] = metrics_list
        return metrics_list

    def compare_agents(self) -> Dict[str, Dict[str, float]]:
        """Compare all benchmarked agents."""
        comparison = {}

        for agent_name, metrics_list in self._results.items():
            # Aggregate across runs
            comparison[agent_name] = {
                "best_score_mean": np.mean([m.best_score for m in metrics_list]),
                "best_score_std": np.std([m.best_score for m in metrics_list]),
                "top_10_mean": np.mean([m.top_10_mean for m in metrics_list]),
                "auc_mean": np.mean([m.auc_top_10 for m in metrics_list]),
                "diversity_mean": np.mean([m.diversity for m in metrics_list]),
            }

            # Sample efficiency at each threshold
            for threshold in self.thresholds:
                queries = [
                    m.queries_to_threshold.get(threshold, m.n_queries)
                    for m in metrics_list
                ]
                comparison[agent_name][f"queries_to_{threshold}"] = np.mean(queries)

        return comparison

    def get_summary_table(self) -> str:
        """Generate summary table for comparison."""
        comparison = self.compare_agents()

        lines = [
            "=" * 80,
            "Benchmark Results",
            "=" * 80,
            f"{'Agent':<20} {'Best Score':>12} {'Top-10':>10} {'AUC':>10} {'Diversity':>10}",
            "-" * 80,
        ]

        for agent_name, metrics in comparison.items():
            lines.append(
                f"{agent_name:<20} "
                f"{metrics['best_score_mean']:>8.4f}±{metrics['best_score_std']:.2f} "
                f"{metrics['top_10_mean']:>10.4f} "
                f"{metrics['auc_mean']:>10.4f} "
                f"{metrics['diversity_mean']:>10.4f}"
            )

        lines.append("=" * 80)
        return "\n".join(lines)
