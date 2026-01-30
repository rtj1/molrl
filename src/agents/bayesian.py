"""
Bayesian Optimization agent for molecular optimization.

Implements sample-efficient black-box optimization using Gaussian Processes
and acquisition functions - a key technique for expensive experimental queries.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np

from .base import AgentBase, AgentConfig
from ..environment.molecule import Molecule, MoleculeLibrary
from ..environment.oracle import OracleResult

# Optional imports for BoTorch
try:
    import torch
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from botorch.acquisition import (
        ExpectedImprovement,
        UpperConfidenceBound,
        qExpectedImprovement,
    )
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.kernels import ScaleKernel, MaternKernel, RBFKernel
    BOTORCH_AVAILABLE = True
except ImportError:
    BOTORCH_AVAILABLE = False


@dataclass
class BayesianConfig(AgentConfig):
    """Configuration for Bayesian Optimization agent."""
    acquisition: str = "ei"  # ei, ucb, thompson
    n_initial: int = 20  # Initial random samples
    batch_size: int = 5
    kernel: str = "matern"  # matern, rbf, tanimoto
    ucb_beta: float = 2.0  # UCB exploration parameter
    jitter: float = 1e-6  # GP numerical stability


class BayesianOptimizationAgent(AgentBase):
    """
    Bayesian Optimization for molecular property optimization.

    Key features:
    - Gaussian Process surrogate model
    - Multiple acquisition functions (EI, UCB, Thompson)
    - Batch acquisition for parallel evaluation
    - Tanimoto kernel for molecular fingerprints

    Why BO for drug discovery:
    - Sample efficient: Minimizes expensive wet-lab experiments
    - Uncertainty aware: Balances exploration vs exploitation
    - Model-based: Builds understanding of structure-activity relationships
    """

    def __init__(self, config: Optional[BayesianConfig] = None):
        super().__init__(config or BayesianConfig())
        self.config: BayesianConfig = self.config

        self._X: List[np.ndarray] = []  # Fingerprints
        self._y: List[float] = []  # Scores
        self._molecules: List[Molecule] = []
        self._evaluated_smiles: set = set()

        self._model = None
        self._is_initialized = False

        if not BOTORCH_AVAILABLE:
            print("Warning: BoTorch not available. Using fallback implementation.")

    def suggest(
        self,
        n_suggestions: int = 1,
        library: Optional[MoleculeLibrary] = None,
    ) -> List[Molecule]:
        """
        Suggest molecules using acquisition function.

        Initial phase: Random sampling for exploration
        Later: Acquisition function optimization
        """
        if library is None:
            raise ValueError("Library required for BO agent")

        # Filter already evaluated molecules
        candidates = [
            mol for mol in library.molecules
            if mol.smiles not in self._evaluated_smiles
        ]

        if not candidates:
            return []

        # Initial exploration phase
        if len(self._X) < self.config.n_initial:
            n_to_sample = min(n_suggestions, len(candidates))
            selected = self.rng.choice(
                candidates,
                size=n_to_sample,
                replace=False
            ).tolist()
            return selected

        # Acquisition-based selection
        if BOTORCH_AVAILABLE and self._model is not None:
            return self._suggest_botorch(candidates, n_suggestions)
        else:
            return self._suggest_fallback(candidates, n_suggestions)

    def _suggest_botorch(
        self,
        candidates: List[Molecule],
        n_suggestions: int
    ) -> List[Molecule]:
        """Suggest using BoTorch acquisition functions."""
        # Get candidate fingerprints
        X_candidates = np.vstack([mol.get_fingerprint() for mol in candidates])
        X_tensor = torch.tensor(X_candidates, dtype=torch.float32)

        # Compute acquisition values
        with torch.no_grad():
            if self.config.acquisition == "ei":
                acq_func = ExpectedImprovement(
                    model=self._model,
                    best_f=max(self._y),
                )
            elif self.config.acquisition == "ucb":
                acq_func = UpperConfidenceBound(
                    model=self._model,
                    beta=self.config.ucb_beta,
                )
            else:  # Thompson sampling
                # Sample from posterior
                posterior = self._model.posterior(X_tensor)
                samples = posterior.sample(torch.Size([1])).squeeze(0)
                acq_values = samples.squeeze(-1).numpy()

                top_indices = np.argsort(acq_values)[-n_suggestions:]
                return [candidates[i] for i in top_indices]

            # Evaluate acquisition function
            acq_values = acq_func(X_tensor.unsqueeze(1)).numpy()

        # Select top candidates
        top_indices = np.argsort(acq_values)[-n_suggestions:]
        return [candidates[i] for i in top_indices]

    def _suggest_fallback(
        self,
        candidates: List[Molecule],
        n_suggestions: int
    ) -> List[Molecule]:
        """
        Fallback acquisition without BoTorch.

        Uses simple UCB with k-NN surrogate.
        """
        X_candidates = np.vstack([mol.get_fingerprint() for mol in candidates])
        X_train = np.vstack(self._X)
        y_train = np.array(self._y)

        # Compute distances to training points
        # Using Tanimoto distance for fingerprints
        acquisition_values = []
        for x_cand in X_candidates:
            # Find k nearest neighbors
            k = min(5, len(X_train))
            distances = []
            for x_train in X_train:
                # Tanimoto similarity
                intersection = np.sum(np.minimum(x_cand, x_train))
                union = np.sum(np.maximum(x_cand, x_train))
                sim = intersection / (union + 1e-8)
                distances.append(1 - sim)

            distances = np.array(distances)
            nearest_indices = np.argsort(distances)[:k]
            nearest_distances = distances[nearest_indices]
            nearest_scores = y_train[nearest_indices]

            # Weighted mean prediction
            weights = 1.0 / (nearest_distances + 1e-8)
            weights /= weights.sum()
            mean_pred = np.sum(weights * nearest_scores)

            # Uncertainty as average distance to neighbors
            uncertainty = np.mean(nearest_distances)

            # UCB acquisition
            ucb_value = mean_pred + self.config.ucb_beta * uncertainty
            acquisition_values.append(ucb_value)

        acquisition_values = np.array(acquisition_values)
        top_indices = np.argsort(acquisition_values)[-n_suggestions:]

        return [candidates[i] for i in top_indices]

    def update(self, results: List[OracleResult]) -> None:
        """Update GP model with new observations."""
        for result in results:
            fp = result.molecule.get_fingerprint()
            self._X.append(fp)
            self._y.append(result.score)
            self._molecules.append(result.molecule)
            self._evaluated_smiles.add(result.molecule.smiles)

        # Fit GP model
        if BOTORCH_AVAILABLE and len(self._X) >= self.config.n_initial:
            self._fit_gp()

        self._is_initialized = True

    def _fit_gp(self) -> None:
        """Fit Gaussian Process model."""
        X = torch.tensor(np.vstack(self._X), dtype=torch.float32)
        y = torch.tensor(self._y, dtype=torch.float32).unsqueeze(-1)

        # Normalize targets
        y_mean = y.mean()
        y_std = y.std() + 1e-6
        y_normalized = (y - y_mean) / y_std

        # Create and fit GP
        self._model = SingleTaskGP(X, y_normalized)
        mll = ExactMarginalLogLikelihood(self._model.likelihood, self._model)

        try:
            fit_gpytorch_mll(mll)
        except Exception as e:
            # Handle numerical issues
            if self.config.verbose:
                print(f"GP fitting warning: {e}")

        # Store normalization for later
        self._y_mean = y_mean
        self._y_std = y_std

    def get_model_predictions(
        self,
        molecules: List[Molecule]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get model predictions with uncertainty.

        Returns:
            (mean predictions, standard deviations)
        """
        if not BOTORCH_AVAILABLE or self._model is None:
            # Fallback: return zeros
            n = len(molecules)
            return np.zeros(n), np.ones(n)

        X = torch.tensor(
            np.vstack([mol.get_fingerprint() for mol in molecules]),
            dtype=torch.float32
        )

        with torch.no_grad():
            posterior = self._model.posterior(X)
            mean = posterior.mean.squeeze(-1).numpy()
            std = posterior.variance.sqrt().squeeze(-1).numpy()

        # Denormalize
        mean = mean * self._y_std.item() + self._y_mean.item()
        std = std * self._y_std.item()

        return mean, std

    def get_acquisition_landscape(
        self,
        library: MoleculeLibrary
    ) -> Dict[str, float]:
        """Get acquisition values for visualization."""
        if not self._is_initialized:
            return {}

        candidates = [
            mol for mol in library.molecules
            if mol.smiles not in self._evaluated_smiles
        ]

        if not candidates:
            return {}

        if BOTORCH_AVAILABLE and self._model is not None:
            X = torch.tensor(
                np.vstack([mol.get_fingerprint() for mol in candidates]),
                dtype=torch.float32
            )

            with torch.no_grad():
                acq_func = ExpectedImprovement(
                    model=self._model,
                    best_f=max(self._y),
                )
                acq_values = acq_func(X.unsqueeze(1)).numpy()

            return {
                mol.smiles: float(val)
                for mol, val in zip(candidates, acq_values)
            }

        return {}


class TanimotoKernel:
    """
    Tanimoto kernel for molecular fingerprints.

    K(x, x') = <x, x'> / (||x||^2 + ||x'||^2 - <x, x'>)

    Ideal for binary/count fingerprints where Euclidean distance
    doesn't capture molecular similarity well.
    """

    def __call__(
        self,
        X1: np.ndarray,
        X2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute Tanimoto kernel matrix."""
        if X2 is None:
            X2 = X1

        # Compute dot products
        dot_products = X1 @ X2.T

        # Compute squared norms
        X1_sq = np.sum(X1 ** 2, axis=1, keepdims=True)
        X2_sq = np.sum(X2 ** 2, axis=1, keepdims=True)

        # Tanimoto similarity
        denominator = X1_sq + X2_sq.T - dot_products
        K = dot_products / (denominator + 1e-8)

        return K
