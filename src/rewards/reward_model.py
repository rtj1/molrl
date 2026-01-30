"""
Reward models for molecular optimization.

Maps molecular structures to scalar rewards, enabling RL training
without expensive wet-lab queries for every evaluation.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..environment.molecule import Molecule

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class RewardModel(ABC):
    """Base class for reward models."""

    @abstractmethod
    def __call__(self, molecule: Molecule) -> float:
        """Compute reward for a molecule."""
        pass

    def batch_reward(self, molecules: List[Molecule]) -> np.ndarray:
        """Compute rewards for batch of molecules."""
        return np.array([self(mol) for mol in molecules])


class QEDReward(RewardModel):
    """
    Reward based on QED (Quantitative Estimate of Drug-likeness).

    QED combines multiple molecular properties into a single [0,1] score
    representing how "drug-like" a molecule is.
    """

    def __init__(self, target_range: Tuple[float, float] = (0.5, 1.0)):
        self.target_range = target_range

    def __call__(self, molecule: Molecule) -> float:
        props = molecule.compute_properties()
        qed = props.get("qed", 0.5)

        # Reward being in target range
        if self.target_range[0] <= qed <= self.target_range[1]:
            return qed
        else:
            # Penalty for being outside range
            distance = min(
                abs(qed - self.target_range[0]),
                abs(qed - self.target_range[1])
            )
            return max(0, qed - distance)


class BindingAffinityReward(RewardModel):
    """
    Surrogate reward for binding affinity.

    Uses learned or heuristic model to predict protein-ligand binding
    without expensive docking calculations.
    """

    def __init__(
        self,
        target_fingerprint: Optional[np.ndarray] = None,
        seed: int = 42
    ):
        # Create synthetic "target" for binding
        rng = np.random.default_rng(seed)
        self.target_fingerprint = target_fingerprint or rng.random(2048)

        # Pharmacophore-like features (simplified)
        self.hbd_weight = 0.2
        self.hba_weight = 0.2
        self.logp_optimal = 2.5
        self.mw_optimal = 400

    def __call__(self, molecule: Molecule) -> float:
        fp = molecule.get_fingerprint()
        props = molecule.compute_properties()

        # Fingerprint similarity (structure-based)
        similarity = np.dot(fp, self.target_fingerprint) / (
            np.linalg.norm(fp) * np.linalg.norm(self.target_fingerprint) + 1e-8
        )

        # Property-based components
        hbd_score = 1.0 / (1.0 + abs(props.get("hbd", 2) - 2))
        hba_score = 1.0 / (1.0 + abs(props.get("hba", 4) - 4))
        logp_score = 1.0 / (1.0 + abs(props.get("logp", 2.5) - self.logp_optimal))
        mw_score = 1.0 / (1.0 + abs(props.get("mw", 400) - self.mw_optimal) / 100)

        # Combine (higher is better)
        affinity = (
            0.5 * similarity +
            0.15 * hbd_score +
            0.15 * hba_score +
            0.1 * logp_score +
            0.1 * mw_score
        )

        # Scale to pIC50-like range (higher is better)
        return 5 + 5 * affinity


class MultiObjectiveReward(RewardModel):
    """
    Multi-objective reward combining multiple criteria.

    Supports:
    - Scalarization (weighted sum)
    - Pareto-based ranking
    - Constrained optimization
    """

    def __init__(
        self,
        objectives: Dict[str, Tuple[RewardModel, float]],
        constraints: Optional[Dict[str, callable]] = None,
        aggregation: str = "weighted_sum"
    ):
        """
        Args:
            objectives: Dict of {name: (reward_model, weight)}
            constraints: Dict of {name: constraint_fn(molecule) -> bool}
            aggregation: "weighted_sum" or "tchebycheff"
        """
        self.objectives = objectives
        self.constraints = constraints or {}
        self.aggregation = aggregation

        # Normalize weights
        total_weight = sum(w for _, w in objectives.values())
        self.weights = {
            name: w / total_weight
            for name, (_, w) in objectives.items()
        }

    def __call__(self, molecule: Molecule) -> float:
        # Check constraints
        for name, constraint_fn in self.constraints.items():
            if not constraint_fn(molecule):
                return -1.0  # Penalty for constraint violation

        # Compute individual objectives
        obj_values = {}
        for name, (reward_model, _) in self.objectives.items():
            obj_values[name] = reward_model(molecule)

        # Aggregate
        if self.aggregation == "weighted_sum":
            return sum(
                self.weights[name] * value
                for name, value in obj_values.items()
            )
        elif self.aggregation == "tchebycheff":
            # Minimax formulation
            # Assumes reference point at 0
            return min(
                self.weights[name] * value
                for name, value in obj_values.items()
            )
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

    def get_pareto_front(
        self,
        molecules: List[Molecule]
    ) -> List[Molecule]:
        """Get Pareto-optimal molecules."""
        # Compute all objectives
        all_values = []
        for mol in molecules:
            values = []
            for name, (reward_model, _) in self.objectives.items():
                values.append(reward_model(mol))
            all_values.append(values)

        all_values = np.array(all_values)

        # Find Pareto front
        pareto_mask = np.ones(len(molecules), dtype=bool)
        for i, values_i in enumerate(all_values):
            if not pareto_mask[i]:
                continue
            # Check if dominated by any other
            for j, values_j in enumerate(all_values):
                if i == j or not pareto_mask[j]:
                    continue
                # j dominates i if j >= i in all and j > i in at least one
                if np.all(values_j >= values_i) and np.any(values_j > values_i):
                    pareto_mask[i] = False
                    break

        return [mol for mol, on_front in zip(molecules, pareto_mask) if on_front]


class LearnedRewardModel(RewardModel):
    """
    Neural network reward model trained on experimental data.

    Key component for:
    - Reducing oracle queries
    - Guiding exploration
    - Transfer learning across targets
    """

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 256,
        pretrained_path: Optional[str] = None,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for learned reward model")

        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

        if pretrained_path:
            self.load(pretrained_path)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        self._training_data: List[Tuple[np.ndarray, float]] = []

    def __call__(self, molecule: Molecule) -> float:
        fp = molecule.get_fingerprint()
        fp_tensor = torch.tensor(fp, dtype=torch.float32).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            reward = self.model(fp_tensor).item()

        return reward

    def batch_reward(self, molecules: List[Molecule]) -> np.ndarray:
        fps = np.vstack([mol.get_fingerprint() for mol in molecules])
        fps_tensor = torch.tensor(fps, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            rewards = self.model(fps_tensor).squeeze(-1).numpy()

        return rewards

    def add_training_data(self, molecule: Molecule, reward: float) -> None:
        """Add (molecule, reward) pair for training."""
        fp = molecule.get_fingerprint()
        self._training_data.append((fp, reward))

    def train(
        self,
        n_epochs: int = 10,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Train model on collected data."""
        if len(self._training_data) < batch_size:
            return {"loss": 0.0}

        fps = np.vstack([fp for fp, _ in self._training_data])
        rewards = np.array([r for _, r in self._training_data])

        # Normalize rewards
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        fps_tensor = torch.tensor(fps, dtype=torch.float32)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)

        self.model.train()
        losses = []

        for _ in range(n_epochs):
            indices = torch.randperm(len(fps_tensor))

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start:start + batch_size]

                pred = self.model(fps_tensor[batch_idx]).squeeze(-1)
                loss = F.mse_loss(pred, rewards_tensor[batch_idx])

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                losses.append(loss.item())

        return {"loss": np.mean(losses)}

    def save(self, path: str) -> None:
        """Save model weights."""
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        """Load model weights."""
        self.model.load_state_dict(torch.load(path))

    def get_uncertainty(self, molecule: Molecule) -> float:
        """
        Estimate prediction uncertainty using MC dropout.

        Useful for exploration bonuses in RL.
        """
        fp = molecule.get_fingerprint()
        fp_tensor = torch.tensor(fp, dtype=torch.float32).unsqueeze(0)

        # Enable dropout for MC sampling
        self.model.train()
        predictions = []
        with torch.no_grad():
            for _ in range(10):
                pred = self.model(fp_tensor).item()
                predictions.append(pred)

        return np.std(predictions)

    def test_time_adapt(
        self,
        molecule: Molecule,
        observed_score: float,
        n_steps: int = 5,
        learning_rate: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Test-Time Training: Adapt model on single observation at inference.

        This technique fine-tunes the model on new data points as they arrive,
        allowing rapid adaptation to distribution shifts or new chemical series.

        Key for drug discovery where:
        - New assay data arrives incrementally
        - Chemical series have local structure-activity relationships
        - Quick adaptation beats full retraining

        Args:
            molecule: New molecule with observed score
            observed_score: Experimental result for this molecule
            n_steps: Number of gradient steps for adaptation
            learning_rate: Learning rate for TTT (default: 10x base LR)

        Returns:
            Dict with adaptation metrics
        """
        if not TORCH_AVAILABLE:
            return {"adapted": False}

        # Store original LR
        original_lr = self.optimizer.param_groups[0]['lr']
        ttt_lr = learning_rate or (original_lr * 10)  # Higher LR for fast adaptation

        # Temporarily increase learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = ttt_lr

        # Prepare single-sample batch
        fp = molecule.get_fingerprint()
        fp_tensor = torch.tensor(fp, dtype=torch.float32).unsqueeze(0)
        target_tensor = torch.tensor([observed_score], dtype=torch.float32)

        # Quick adaptation steps
        self.model.train()
        losses = []
        for _ in range(n_steps):
            pred = self.model(fp_tensor).squeeze()
            loss = F.mse_loss(pred, target_tensor)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())

        # Restore original learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = original_lr

        # Also add to training data for future batch training
        self.add_training_data(molecule, observed_score)

        return {
            "adapted": True,
            "initial_loss": losses[0] if losses else 0,
            "final_loss": losses[-1] if losses else 0,
            "n_steps": n_steps,
        }

    def test_time_batch_adapt(
        self,
        molecules: List[Molecule],
        observed_scores: List[float],
        n_steps: int = 10,
    ) -> Dict[str, float]:
        """
        Batch test-time training on multiple new observations.

        Useful when a batch of experimental results arrives together.
        """
        if not TORCH_AVAILABLE or len(molecules) == 0:
            return {"adapted": False}

        fps = np.vstack([mol.get_fingerprint() for mol in molecules])
        fps_tensor = torch.tensor(fps, dtype=torch.float32)
        targets_tensor = torch.tensor(observed_scores, dtype=torch.float32)

        self.model.train()
        losses = []

        for _ in range(n_steps):
            pred = self.model(fps_tensor).squeeze()
            loss = F.mse_loss(pred, targets_tensor)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())

        # Add to training data
        for mol, score in zip(molecules, observed_scores):
            self.add_training_data(mol, score)

        return {
            "adapted": True,
            "initial_loss": losses[0] if losses else 0,
            "final_loss": losses[-1] if losses else 0,
            "improvement": (losses[0] - losses[-1]) / (losses[0] + 1e-8) if losses else 0,
        }
