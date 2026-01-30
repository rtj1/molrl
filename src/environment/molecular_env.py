"""
Gymnasium-compatible molecular optimization environment.

Implements the Design-Make-Test-Analyze cycle as an RL environment,
enabling training of RL agents for molecular discovery.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False

from .molecule import Molecule, MoleculeLibrary
from .oracle import OracleBase, SurrogateOracle


class MolecularEnvironment:
    """
    RL Environment for molecular optimization.

    Gymnasium-compatible environment where:
    - State: Current molecule representation + optimization history
    - Action: Select next molecule to evaluate OR modify current molecule
    - Reward: Improvement in objective function

    Supports two modes:
    1. Selection mode: Choose from a library of candidates
    2. Generation mode: Modify molecules through actions (SELFIES edits)
    """

    def __init__(
        self,
        oracle: Optional[OracleBase] = None,
        molecule_library: Optional[MoleculeLibrary] = None,
        mode: str = "selection",  # "selection" or "generation"
        fingerprint_size: int = 2048,
        history_length: int = 10,
        max_steps: int = 100,
        seed: Optional[int] = None,
    ):
        self.oracle = oracle or SurrogateOracle()
        self.molecule_library = molecule_library
        self.mode = mode
        self.fingerprint_size = fingerprint_size
        self.history_length = history_length
        self.max_steps = max_steps

        self.rng = np.random.default_rng(seed)

        # State tracking
        self._step_count = 0
        self._best_score = float("-inf")
        self._best_molecule: Optional[Molecule] = None
        self._current_molecule: Optional[Molecule] = None
        self._history: List[Tuple[Molecule, float]] = []

        # For selection mode, we need a library
        if mode == "selection" and molecule_library is None:
            raise ValueError("Selection mode requires a molecule library")

        # Define spaces if gymnasium available
        if GYM_AVAILABLE:
            self._setup_spaces()

    def _setup_spaces(self):
        """Set up observation and action spaces."""
        # Observation: current molecule FP + history statistics
        obs_dim = self.fingerprint_size + 4  # FP + [best_score, mean_score, std_score, steps_remaining]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        if self.mode == "selection":
            # Action: select molecule index from library
            self.action_space = spaces.Discrete(len(self.molecule_library))
        else:
            # Action: modification type + position + value
            # Simplified: discrete action space for molecule modifications
            self.action_space = spaces.Discrete(100)  # Placeholder

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._step_count = 0
        self._best_score = float("-inf")
        self._best_molecule = None
        self._history = []

        # Reset oracle
        self.oracle.reset()

        # Start with random molecule
        if self.mode == "selection":
            self._current_molecule = self.rng.choice(self.molecule_library.molecules)
        else:
            # For generation mode, start with simple molecule
            self._current_molecule = Molecule("C")

        obs = self._get_observation()
        info = {"step": 0, "best_score": self._best_score}

        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Take a step in the environment.

        Returns:
            observation, reward, terminated, truncated, info
        """
        self._step_count += 1

        # Execute action
        if self.mode == "selection":
            molecule = self.molecule_library.molecules[action]
        else:
            molecule = self._apply_modification(action)

        # Query oracle
        try:
            result = self.oracle.query(molecule)
            score = result.score
        except RuntimeError:  # Budget exhausted
            return self._get_observation(), 0.0, True, False, {
                "reason": "budget_exhausted"
            }

        # Compute reward (improvement over best)
        reward = max(0, score - self._best_score)

        # Update tracking
        if score > self._best_score:
            self._best_score = score
            self._best_molecule = molecule

        self._current_molecule = molecule
        self._history.append((molecule, score))

        # Check termination
        terminated = self.oracle.budget_exhausted
        truncated = self._step_count >= self.max_steps

        obs = self._get_observation()
        info = {
            "step": self._step_count,
            "score": score,
            "best_score": self._best_score,
            "best_smiles": self._best_molecule.smiles if self._best_molecule else None,
            "queries_remaining": self.oracle.queries_remaining,
        }

        return obs, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Construct observation vector."""
        # Current molecule fingerprint
        if self._current_molecule:
            fp = self._current_molecule.get_fingerprint(n_bits=self.fingerprint_size)
        else:
            fp = np.zeros(self.fingerprint_size, dtype=np.float32)

        # History statistics
        if self._history:
            scores = [s for _, s in self._history[-self.history_length:]]
            stats = np.array([
                self._best_score,
                np.mean(scores),
                np.std(scores) if len(scores) > 1 else 0.0,
                (self.max_steps - self._step_count) / self.max_steps,
            ], dtype=np.float32)
        else:
            stats = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        return np.concatenate([fp, stats])

    def _apply_modification(self, action: int) -> Molecule:
        """Apply modification action to current molecule."""
        # Placeholder for generation mode
        # Real implementation would use SELFIES for valid modifications
        return self._current_molecule

    def get_history(self) -> List[Tuple[str, float]]:
        """Get optimization history as (SMILES, score) pairs."""
        return [(mol.smiles, score) for mol, score in self._history]

    def render(self) -> str:
        """Render current state as string."""
        lines = [
            f"Step: {self._step_count}/{self.max_steps}",
            f"Best Score: {self._best_score:.4f}",
            f"Best Molecule: {self._best_molecule.smiles if self._best_molecule else 'None'}",
            f"Queries Remaining: {self.oracle.queries_remaining}",
        ]
        return "\n".join(lines)


class BatchMolecularEnvironment:
    """
    Batched environment for parallel molecule evaluation.

    Useful for:
    - Bayesian optimization with batch acquisition
    - Parallel RL training
    - High-throughput virtual screening
    """

    def __init__(
        self,
        oracle: OracleBase,
        batch_size: int = 10,
        **kwargs
    ):
        self.oracle = oracle
        self.batch_size = batch_size
        self.kwargs = kwargs

        self._best_score = float("-inf")
        self._best_molecule: Optional[Molecule] = None
        self._all_results: List[Tuple[Molecule, float]] = []

    def evaluate_batch(
        self,
        molecules: List[Molecule]
    ) -> List[Tuple[Molecule, float]]:
        """
        Evaluate a batch of molecules.

        Returns list of (molecule, score) pairs.
        """
        results = []
        for mol in molecules:
            try:
                result = self.oracle.query(mol)
                score = result.score

                if score > self._best_score:
                    self._best_score = score
                    self._best_molecule = mol

                results.append((mol, score))
                self._all_results.append((mol, score))

            except RuntimeError:  # Budget exhausted
                break

        return results

    @property
    def best_result(self) -> Tuple[Optional[Molecule], float]:
        """Get best molecule and score found."""
        return self._best_molecule, self._best_score

    def get_statistics(self) -> Dict[str, Any]:
        """Get optimization statistics."""
        if not self._all_results:
            return {"n_evaluated": 0}

        scores = [s for _, s in self._all_results]
        return {
            "n_evaluated": len(self._all_results),
            "best_score": self._best_score,
            "best_smiles": self._best_molecule.smiles if self._best_molecule else None,
            "mean_score": np.mean(scores),
            "std_score": np.std(scores),
            "oracle_stats": self.oracle.get_statistics(),
        }
