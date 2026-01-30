"""
Design-Make-Test-Analyze (DMTA) cycle orchestrator.

Implements the closed-loop autonomous discovery workflow that is
central to Terray's approach to drug discovery.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
import numpy as np
import time
import json
from pathlib import Path

from ..environment.molecule import Molecule, MoleculeLibrary
from ..environment.oracle import OracleBase, OracleResult
from ..agents.base import AgentBase, OptimizationResult
from ..rewards.reward_model import RewardModel, LearnedRewardModel


class CyclePhase(Enum):
    """Phases of DMTA cycle."""
    DESIGN = "design"
    MAKE = "make"
    TEST = "test"
    ANALYZE = "analyze"


@dataclass
class CycleResult:
    """Result of a single DMTA cycle."""
    cycle_number: int
    phase_times: Dict[str, float]
    molecules_designed: List[Molecule]
    molecules_tested: List[Molecule]
    test_results: List[OracleResult]
    best_score: float
    best_molecule: Optional[Molecule]
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DMTAConfig:
    """Configuration for DMTA orchestrator."""
    max_cycles: int = 100
    molecules_per_cycle: int = 10
    early_stopping_patience: int = 20
    min_improvement: float = 0.01
    checkpoint_frequency: int = 10
    checkpoint_dir: Optional[str] = None
    log_frequency: int = 5
    verbose: bool = True


class DMTAOrchestrator:
    """
    Orchestrates Design-Make-Test-Analyze cycles.

    The DMTA cycle is the core workflow in drug discovery:

    1. DESIGN: Agent proposes candidate molecules based on learned patterns
    2. MAKE: Molecules are synthesized (or selected from library)
    3. TEST: Experimental evaluation via oracle (wet-lab or simulation)
    4. ANALYZE: Update models and strategy based on results

    This orchestrator:
    - Coordinates the flow between components
    - Tracks optimization progress
    - Implements early stopping
    - Handles checkpointing
    - Logs metrics for analysis
    """

    def __init__(
        self,
        agent: AgentBase,
        oracle: OracleBase,
        library: MoleculeLibrary,
        reward_model: Optional[RewardModel] = None,
        config: Optional[DMTAConfig] = None,
    ):
        self.agent = agent
        self.oracle = oracle
        self.library = library
        self.reward_model = reward_model
        self.config = config or DMTAConfig()

        # State tracking
        self._cycle_number = 0
        self._best_score = float("-inf")
        self._best_molecule: Optional[Molecule] = None
        self._cycles_without_improvement = 0
        self._cycle_results: List[CycleResult] = []

        # Callbacks
        self._callbacks: List[Callable[[CycleResult], None]] = []

    def add_callback(self, callback: Callable[[CycleResult], None]) -> None:
        """Add callback to be called after each cycle."""
        self._callbacks.append(callback)

    def run(self) -> OptimizationResult:
        """
        Run the full DMTA optimization loop.

        Returns:
            OptimizationResult with best molecule and full history
        """
        if self.config.verbose:
            print(f"Starting DMTA optimization")
            print(f"  Max cycles: {self.config.max_cycles}")
            print(f"  Molecules per cycle: {self.config.molecules_per_cycle}")
            print(f"  Oracle budget: {self.oracle.max_queries}")
            print()

        start_time = time.time()

        for cycle in range(self.config.max_cycles):
            self._cycle_number = cycle

            # Check termination conditions
            if self.oracle.budget_exhausted:
                if self.config.verbose:
                    print(f"\nOracle budget exhausted at cycle {cycle}")
                break

            if self._check_early_stopping():
                if self.config.verbose:
                    print(f"\nEarly stopping at cycle {cycle}")
                break

            # Run single cycle
            cycle_result = self._run_cycle()
            self._cycle_results.append(cycle_result)

            # Callbacks
            for callback in self._callbacks:
                callback(cycle_result)

            # Logging
            if self.config.verbose and cycle % self.config.log_frequency == 0:
                self._log_progress(cycle_result)

            # Checkpointing
            if (self.config.checkpoint_dir and
                cycle % self.config.checkpoint_frequency == 0):
                self._save_checkpoint()

        total_time = time.time() - start_time

        if self.config.verbose:
            print(f"\n{'='*50}")
            print(f"Optimization complete!")
            print(f"  Total cycles: {self._cycle_number + 1}")
            print(f"  Total time: {total_time:.1f}s")
            print(f"  Best score: {self._best_score:.4f}")
            print(f"  Best molecule: {self._best_molecule.smiles if self._best_molecule else 'None'}")
            print(f"  Oracle queries: {self.oracle._query_count}")

        return OptimizationResult(
            best_molecule=self._best_molecule,
            best_score=self._best_score,
            history=[(mol, score) for mol, score in self.agent._history],
            n_queries=self.oracle._query_count,
            metadata={
                "n_cycles": self._cycle_number + 1,
                "total_time": total_time,
                "cycle_results": self._cycle_results,
                "oracle_stats": self.oracle.get_statistics(),
            }
        )

    def _run_cycle(self) -> CycleResult:
        """Run a single DMTA cycle."""
        phase_times = {}
        cycle_start = time.time()

        # ═══════════════════════════════════════════════════════════════
        # PHASE 1: DESIGN
        # Agent proposes molecules based on learned patterns
        # ═══════════════════════════════════════════════════════════════
        design_start = time.time()

        n_to_suggest = min(
            self.config.molecules_per_cycle,
            self.oracle.queries_remaining
        )
        designed_molecules = self.agent.suggest(
            n_suggestions=n_to_suggest,
            library=self.library
        )

        phase_times["design"] = time.time() - design_start

        # ═══════════════════════════════════════════════════════════════
        # PHASE 2: MAKE
        # In real drug discovery, this is synthesis
        # Here, molecules come from library (pre-made)
        # Could extend to generative models
        # ═══════════════════════════════════════════════════════════════
        make_start = time.time()

        # Filter valid molecules (synthesis feasibility check)
        made_molecules = [mol for mol in designed_molecules if mol.is_valid]

        phase_times["make"] = time.time() - make_start

        # ═══════════════════════════════════════════════════════════════
        # PHASE 3: TEST
        # Experimental evaluation via oracle
        # This is the expensive step in real discovery
        # ═══════════════════════════════════════════════════════════════
        test_start = time.time()

        test_results = []
        for mol in made_molecules:
            try:
                result = self.oracle.query(mol)
                test_results.append(result)

                # Update best
                if result.score > self._best_score:
                    self._best_score = result.score
                    self._best_molecule = mol
                    self._cycles_without_improvement = 0
                else:
                    self._cycles_without_improvement += 1

            except RuntimeError:  # Budget exhausted
                break

        phase_times["test"] = time.time() - test_start

        # ═══════════════════════════════════════════════════════════════
        # PHASE 4: ANALYZE
        # Update models and strategy based on results
        # ═══════════════════════════════════════════════════════════════
        analyze_start = time.time()

        # Update agent
        self.agent.update(test_results)

        # Update reward model if available
        if self.reward_model is not None and isinstance(self.reward_model, LearnedRewardModel):
            for result in test_results:
                self.reward_model.add_training_data(result.molecule, result.score)

            # Periodic retraining
            if self._cycle_number % 5 == 0:
                self.reward_model.train()

        phase_times["analyze"] = time.time() - analyze_start

        # Compute cycle metrics
        scores = [r.score for r in test_results]
        metrics = {
            "cycle_time": time.time() - cycle_start,
            "n_tested": len(test_results),
            "mean_score": np.mean(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
            "score_std": np.std(scores) if len(scores) > 1 else 0,
            "improvement": max(scores) - self._best_score if scores else 0,
        }

        return CycleResult(
            cycle_number=self._cycle_number,
            phase_times=phase_times,
            molecules_designed=designed_molecules,
            molecules_tested=made_molecules,
            test_results=test_results,
            best_score=self._best_score,
            best_molecule=self._best_molecule,
            metrics=metrics,
        )

    def _check_early_stopping(self) -> bool:
        """Check if optimization should stop early."""
        if self._cycles_without_improvement >= self.config.early_stopping_patience:
            return True
        return False

    def _log_progress(self, cycle_result: CycleResult) -> None:
        """Log optimization progress."""
        print(
            f"Cycle {cycle_result.cycle_number:4d} | "
            f"Best: {self._best_score:8.4f} | "
            f"Cycle max: {cycle_result.metrics.get('max_score', 0):8.4f} | "
            f"Queries: {self.oracle._query_count:5d}/{self.oracle.max_queries} | "
            f"Time: {cycle_result.metrics.get('cycle_time', 0):.2f}s"
        )

    def _save_checkpoint(self) -> None:
        """Save optimization checkpoint."""
        if not self.config.checkpoint_dir:
            return

        checkpoint_path = Path(self.config.checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "cycle_number": self._cycle_number,
            "best_score": self._best_score,
            "best_smiles": self._best_molecule.smiles if self._best_molecule else None,
            "oracle_queries": self.oracle._query_count,
            "history": [
                {"smiles": mol.smiles, "score": score}
                for mol, score in self.agent._history
            ]
        }

        checkpoint_file = checkpoint_path / f"checkpoint_{self._cycle_number:04d}.json"
        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint, f, indent=2)

    def get_optimization_trajectory(self) -> Dict[str, List[float]]:
        """Get optimization trajectory for visualization."""
        if not self._cycle_results:
            return {}

        return {
            "cycle": [r.cycle_number for r in self._cycle_results],
            "best_score": [r.best_score for r in self._cycle_results],
            "cycle_max": [r.metrics.get("max_score", 0) for r in self._cycle_results],
            "cycle_mean": [r.metrics.get("mean_score", 0) for r in self._cycle_results],
        }


class DMTACycle:
    """
    Single DMTA cycle for fine-grained control.

    Use this for:
    - Custom cycle logic
    - Integration with external systems
    - Asynchronous operation
    """

    def __init__(
        self,
        agent: AgentBase,
        oracle: OracleBase,
        library: MoleculeLibrary,
    ):
        self.agent = agent
        self.oracle = oracle
        self.library = library

    def design(self, n_molecules: int) -> List[Molecule]:
        """Design phase: propose molecules."""
        return self.agent.suggest(n_suggestions=n_molecules, library=self.library)

    def make(self, molecules: List[Molecule]) -> List[Molecule]:
        """Make phase: filter/prepare molecules."""
        return [mol for mol in molecules if mol.is_valid]

    def test(self, molecules: List[Molecule]) -> List[OracleResult]:
        """Test phase: evaluate molecules."""
        results = []
        for mol in molecules:
            try:
                result = self.oracle.query(mol)
                results.append(result)
            except RuntimeError:
                break
        return results

    def analyze(self, results: List[OracleResult]) -> Dict[str, Any]:
        """Analyze phase: update and return metrics."""
        self.agent.update(results)

        scores = [r.score for r in results]
        return {
            "n_evaluated": len(results),
            "mean_score": np.mean(scores) if scores else 0,
            "best_score": max(scores) if scores else 0,
        }
