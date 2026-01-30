"""
Oracle implementations for molecular property evaluation.

Simulates expensive wet-lab experiments with configurable noise,
latency, and query budgets - key challenges in real drug discovery.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict
import time

from .molecule import Molecule


@dataclass
class OracleResult:
    """Result from an oracle query."""
    molecule: Molecule
    score: float
    raw_score: float  # Before noise
    noise: float
    query_cost: float
    query_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class OracleBase(ABC):
    """
    Abstract base class for molecular property oracles.

    Oracles simulate expensive experimental queries (e.g., binding assays)
    with realistic constraints:
    - Query budget limits
    - Experimental noise
    - Result caching
    """

    def __init__(
        self,
        noise_std: float = 0.1,
        query_cost: float = 1.0,
        max_queries: int = 1000,
        cache_results: bool = True,
        seed: Optional[int] = None,
    ):
        self.noise_std = noise_std
        self.query_cost = query_cost
        self.max_queries = max_queries
        self.cache_results = cache_results

        self.rng = np.random.default_rng(seed)

        # Tracking
        self._cache: Dict[str, OracleResult] = {}
        self._query_count = 0
        self._total_cost = 0.0
        self._query_history: List[OracleResult] = []

    @abstractmethod
    def _compute_score(self, molecule: Molecule) -> float:
        """Compute the true score for a molecule (before noise)."""
        pass

    def query(self, molecule: Molecule) -> OracleResult:
        """
        Query the oracle for a molecule's score.

        Handles caching, noise injection, and budget tracking.
        """
        # Check cache
        if self.cache_results and molecule.smiles in self._cache:
            return self._cache[molecule.smiles]

        # Check budget
        if self._query_count >= self.max_queries:
            raise RuntimeError(
                f"Query budget exhausted ({self.max_queries} queries)"
            )

        # Compute score with timing
        start_time = time.time()
        raw_score = self._compute_score(molecule)

        # Add experimental noise
        noise = self.rng.normal(0, self.noise_std)
        score = raw_score + noise

        query_time = time.time() - start_time

        # Create result
        result = OracleResult(
            molecule=molecule,
            score=score,
            raw_score=raw_score,
            noise=noise,
            query_cost=self.query_cost,
            query_time=query_time,
        )

        # Update tracking
        self._query_count += 1
        self._total_cost += self.query_cost
        self._query_history.append(result)

        if self.cache_results:
            self._cache[molecule.smiles] = result

        return result

    def batch_query(self, molecules: List[Molecule]) -> List[OracleResult]:
        """Query multiple molecules."""
        return [self.query(mol) for mol in molecules]

    @property
    def queries_remaining(self) -> int:
        """Number of queries remaining in budget."""
        return max(0, self.max_queries - self._query_count)

    @property
    def budget_exhausted(self) -> bool:
        """Check if query budget is exhausted."""
        return self._query_count >= self.max_queries

    def get_best_result(self) -> Optional[OracleResult]:
        """Get the best result found so far."""
        if not self._query_history:
            return None
        return max(self._query_history, key=lambda r: r.score)

    def get_statistics(self) -> Dict[str, Any]:
        """Get oracle usage statistics."""
        if not self._query_history:
            return {
                "query_count": 0,
                "total_cost": 0.0,
                "cache_hits": 0,
            }

        scores = [r.score for r in self._query_history]
        return {
            "query_count": self._query_count,
            "total_cost": self._total_cost,
            "queries_remaining": self.queries_remaining,
            "best_score": max(scores),
            "mean_score": np.mean(scores),
            "std_score": np.std(scores),
            "cache_size": len(self._cache),
        }

    def reset(self):
        """Reset oracle state (keeps cache if enabled)."""
        self._query_count = 0
        self._total_cost = 0.0
        self._query_history = []


class SurrogateOracle(OracleBase):
    """
    Surrogate oracle using pre-trained models or simple functions.

    Useful for:
    - Benchmarking optimization algorithms
    - Development without expensive experiments
    - Understanding algorithm behavior under controlled conditions
    """

    def __init__(
        self,
        objective: str = "qed",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.objective = objective

        # Define objective functions
        self._objectives = {
            "qed": self._qed_objective,
            "logp": self._logp_objective,
            "penalized_logp": self._penalized_logp_objective,
            "binding_affinity": self._binding_affinity_objective,
            "multi_objective": self._multi_objective,
        }

        if objective not in self._objectives:
            raise ValueError(f"Unknown objective: {objective}")

    def _compute_score(self, molecule: Molecule) -> float:
        """Compute objective score for molecule."""
        return self._objectives[self.objective](molecule)

    def _qed_objective(self, molecule: Molecule) -> float:
        """QED (Quantitative Estimate of Drug-likeness) score."""
        props = molecule.compute_properties()
        return props.get("qed", 0.5)

    def _logp_objective(self, molecule: Molecule) -> float:
        """LogP (partition coefficient) score."""
        props = molecule.compute_properties()
        return props.get("logp", 0.0)

    def _penalized_logp_objective(self, molecule: Molecule) -> float:
        """
        Penalized LogP - common benchmark from GuacaMol.

        LogP penalized by synthetic accessibility and ring size.
        """
        props = molecule.compute_properties()
        logp = props.get("logp", 0.0)

        # Penalize very high/low logP
        if logp > 5 or logp < -1:
            penalty = abs(logp - 2) * 0.5
        else:
            penalty = 0

        return logp - penalty

    def _binding_affinity_objective(self, molecule: Molecule) -> float:
        """
        Simulated binding affinity score.

        Uses fingerprint-based surrogate to simulate protein-ligand binding.
        This is a synthetic benchmark - real binding would use docking or ML models.
        """
        fp = molecule.get_fingerprint()

        # Create a "target" pattern that represents favorable binding features
        # In reality, this would be learned from experimental data
        target_pattern = self._get_target_pattern(len(fp))

        # Compute similarity to target
        similarity = np.dot(fp, target_pattern) / (
            np.linalg.norm(fp) * np.linalg.norm(target_pattern) + 1e-8
        )

        # Transform to affinity-like score (higher is better)
        # Add nonlinearity to make optimization interesting
        affinity = 10 * (similarity ** 2) - 5

        # Penalize drug-likeness violations
        props = molecule.compute_properties()
        qed = props.get("qed", 0.5)

        return affinity + qed

    def _get_target_pattern(self, size: int) -> np.ndarray:
        """Get target fingerprint pattern (deterministic)."""
        # Use fixed seed for reproducibility
        rng = np.random.default_rng(42)
        pattern = rng.random(size).astype(np.float32)
        return pattern

    def _multi_objective(self, molecule: Molecule) -> float:
        """
        Multi-objective score combining multiple properties.

        Demonstrates handling of Pareto-optimal solutions.
        """
        props = molecule.compute_properties()

        # Objectives (all normalized to [0, 1] approximately)
        qed = props.get("qed", 0.5)

        logp = props.get("logp", 2.5)
        logp_score = 1.0 - abs(logp - 2.5) / 5.0  # Optimal around 2.5
        logp_score = max(0, logp_score)

        mw = props.get("mw", 350)
        mw_score = 1.0 - abs(mw - 350) / 200.0  # Optimal around 350
        mw_score = max(0, mw_score)

        # Weighted combination
        return 0.5 * qed + 0.3 * logp_score + 0.2 * mw_score


class DockingOracle(OracleBase):
    """
    Molecular docking oracle (placeholder for real docking integration).

    Would integrate with:
    - AutoDock Vina
    - Glide
    - GNINA (ML-based)
    """

    def __init__(
        self,
        receptor_path: Optional[str] = None,
        center: Tuple[float, float, float] = (0, 0, 0),
        box_size: Tuple[float, float, float] = (20, 20, 20),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.receptor_path = receptor_path
        self.center = center
        self.box_size = box_size

        # In production, would initialize docking engine here
        self._docking_engine = None

    def _compute_score(self, molecule: Molecule) -> float:
        """
        Compute docking score.

        Placeholder - returns surrogate score.
        Real implementation would call docking software.
        """
        # Placeholder: use fingerprint-based surrogate
        fp = molecule.get_fingerprint()

        # Simulate docking score (negative is better in real docking)
        # We negate so higher is better for optimization
        simulated_docking = -np.mean(fp) * 10 + self.rng.normal(0, 0.5)

        return -simulated_docking  # Higher is better


class EnsembleOracle(OracleBase):
    """
    Ensemble of oracles for uncertainty quantification.

    Useful for:
    - Estimating prediction uncertainty
    - Active learning acquisition functions
    - Robust optimization
    """

    def __init__(
        self,
        oracles: List[OracleBase],
        aggregation: str = "mean",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.oracles = oracles
        self.aggregation = aggregation

    def _compute_score(self, molecule: Molecule) -> float:
        """Compute aggregated score from ensemble."""
        scores = []
        for oracle in self.oracles:
            # Temporarily disable noise for individual oracles
            original_noise = oracle.noise_std
            oracle.noise_std = 0.0
            result = oracle.query(molecule)
            oracle.noise_std = original_noise
            scores.append(result.raw_score)

        if self.aggregation == "mean":
            return np.mean(scores)
        elif self.aggregation == "median":
            return np.median(scores)
        elif self.aggregation == "min":
            return np.min(scores)  # Conservative
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

    def get_uncertainty(self, molecule: Molecule) -> float:
        """Get prediction uncertainty (std across ensemble)."""
        scores = []
        for oracle in self.oracles:
            original_noise = oracle.noise_std
            oracle.noise_std = 0.0
            result = oracle.query(molecule)
            oracle.noise_std = original_noise
            scores.append(result.raw_score)

        return np.std(scores)
