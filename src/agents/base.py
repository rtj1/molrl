"""
Base agent interface for molecular optimization.

All optimization agents (BO, RL, etc.) inherit from AgentBase.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from ..environment.molecule import Molecule, MoleculeLibrary
from ..environment.oracle import OracleBase, OracleResult


@dataclass
class AgentConfig:
    """Configuration for optimization agents."""
    seed: int = 42
    verbose: bool = True
    device: str = "cpu"
    checkpoint_dir: Optional[str] = None


@dataclass
class OptimizationResult:
    """Result of an optimization run."""
    best_molecule: Molecule
    best_score: float
    history: List[Tuple[Molecule, float]]
    n_queries: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentBase(ABC):
    """
    Abstract base class for molecular optimization agents.

    Agents must implement:
    - suggest(): Propose molecules to evaluate
    - update(): Learn from oracle results
    - optimize(): Full optimization loop
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self.rng = np.random.default_rng(self.config.seed)

        # Tracking
        self._history: List[Tuple[Molecule, float]] = []
        self._best_molecule: Optional[Molecule] = None
        self._best_score: float = float("-inf")
        self._iteration: int = 0

    @abstractmethod
    def suggest(
        self,
        n_suggestions: int = 1,
        library: Optional[MoleculeLibrary] = None,
    ) -> List[Molecule]:
        """
        Suggest molecules to evaluate next.

        Args:
            n_suggestions: Number of molecules to suggest
            library: Optional library to select from

        Returns:
            List of molecules to evaluate
        """
        pass

    @abstractmethod
    def update(self, results: List[OracleResult]) -> None:
        """
        Update agent based on oracle results.

        Args:
            results: List of oracle results from suggested molecules
        """
        pass

    def optimize(
        self,
        oracle: OracleBase,
        library: MoleculeLibrary,
        n_iterations: int = 100,
        batch_size: int = 1,
        callback: Optional[callable] = None,
    ) -> OptimizationResult:
        """
        Run full optimization loop.

        Design-Make-Test-Analyze cycle:
        1. DESIGN: Agent suggests molecules
        2. MAKE: (Implicit - molecules already exist in library)
        3. TEST: Oracle evaluates molecules
        4. ANALYZE: Agent learns from results

        Args:
            oracle: Oracle to evaluate molecules
            library: Library of candidate molecules
            n_iterations: Number of optimization iterations
            batch_size: Molecules to evaluate per iteration
            callback: Optional callback(iteration, results) called each iteration

        Returns:
            OptimizationResult with best molecule and history
        """
        self._history = []
        self._best_molecule = None
        self._best_score = float("-inf")

        for iteration in range(n_iterations):
            self._iteration = iteration

            # Check budget
            if oracle.budget_exhausted:
                if self.config.verbose:
                    print(f"Budget exhausted at iteration {iteration}")
                break

            # DESIGN: Suggest molecules
            suggestions = self.suggest(
                n_suggestions=min(batch_size, oracle.queries_remaining),
                library=library,
            )

            if not suggestions:
                if self.config.verbose:
                    print(f"No valid suggestions at iteration {iteration}")
                break

            # TEST: Evaluate via oracle
            results = []
            for mol in suggestions:
                try:
                    result = oracle.query(mol)
                    results.append(result)

                    # Track best
                    if result.score > self._best_score:
                        self._best_score = result.score
                        self._best_molecule = mol

                    self._history.append((mol, result.score))

                except RuntimeError:  # Budget exhausted
                    break

            if not results:
                break

            # ANALYZE: Update agent
            self.update(results)

            # Callback
            if callback:
                callback(iteration, results)

            # Logging
            if self.config.verbose and iteration % 10 == 0:
                print(
                    f"Iter {iteration}: best={self._best_score:.4f}, "
                    f"queries={oracle._query_count}/{oracle.max_queries}"
                )

        return OptimizationResult(
            best_molecule=self._best_molecule,
            best_score=self._best_score,
            history=self._history,
            n_queries=oracle._query_count,
            metadata={
                "n_iterations": self._iteration + 1,
                "oracle_stats": oracle.get_statistics(),
            }
        )

    def get_history(self) -> List[Tuple[str, float]]:
        """Get optimization history as (SMILES, score) pairs."""
        return [(mol.smiles, score) for mol, score in self._history]

    def reset(self) -> None:
        """Reset agent state."""
        self._history = []
        self._best_molecule = None
        self._best_score = float("-inf")
        self._iteration = 0
