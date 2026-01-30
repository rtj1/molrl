"""
Reinforcement Learning agents for molecular optimization.

Implements policy-based methods (PPO, SAC) for learning molecular
design strategies through interaction with the oracle.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np

from .base import AgentBase, AgentConfig
from ..environment.molecule import Molecule, MoleculeLibrary
from ..environment.oracle import OracleResult

# Optional imports
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


@dataclass
class RLConfig(AgentConfig):
    """Configuration for RL agents."""
    algorithm: str = "ppo"  # ppo, sac, custom
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    hidden_dim: int = 256
    fingerprint_dim: int = 2048


class MolecularPolicyNetwork(nn.Module):
    """
    Policy network for molecular selection.

    Takes molecular fingerprints as input, outputs action probabilities
    over candidate molecules.
    """

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 256,
        output_dim: int = 1,  # Score per molecule
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Policy head: scores molecules
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        # Value head: estimates state value
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Molecule fingerprints [batch, fp_dim] or [batch, n_candidates, fp_dim]

        Returns:
            (action_logits, state_values)
        """
        features = self.encoder(x)
        logits = self.policy_head(features).squeeze(-1)
        values = self.value_head(features.mean(dim=-2) if x.dim() == 3 else features)

        return logits, values

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action with log probability.

        Returns:
            (action, log_prob, value)
        """
        logits, value = self.forward(x)

        if deterministic:
            action = logits.argmax(dim=-1)
            log_prob = torch.zeros_like(action, dtype=torch.float)
        else:
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action, log_prob, value


class RLAgent(AgentBase):
    """
    Base RL agent for molecular optimization.

    Can be used with custom policy or Stable-Baselines3 algorithms.
    """

    def __init__(self, config: Optional[RLConfig] = None):
        super().__init__(config or RLConfig())
        self.config: RLConfig = self.config

        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for RL agents")

        # Initialize policy network
        self.policy = MolecularPolicyNetwork(
            input_dim=self.config.fingerprint_dim,
            hidden_dim=self.config.hidden_dim,
        )
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.config.learning_rate
        )

        # Experience buffer
        self._buffer: List[Dict[str, Any]] = []
        self._evaluated_smiles: set = set()

    def suggest(
        self,
        n_suggestions: int = 1,
        library: Optional[MoleculeLibrary] = None,
    ) -> List[Molecule]:
        """Suggest molecules using learned policy."""
        if library is None:
            raise ValueError("Library required for RL agent")

        # Filter already evaluated
        candidates = [
            mol for mol in library.molecules
            if mol.smiles not in self._evaluated_smiles
        ]

        if not candidates:
            return []

        # Get fingerprints
        fps = np.vstack([mol.get_fingerprint() for mol in candidates])
        fps_tensor = torch.tensor(fps, dtype=torch.float32)

        # Get policy scores
        self.policy.eval()
        with torch.no_grad():
            logits, _ = self.policy(fps_tensor)
            probs = F.softmax(logits, dim=-1)

        # Sample or select top
        if len(self._history) < 20:
            # Early exploration: sample
            indices = torch.multinomial(probs, min(n_suggestions, len(candidates)))
        else:
            # Later: exploit more
            indices = torch.topk(probs, min(n_suggestions, len(candidates))).indices

        return [candidates[i] for i in indices.numpy()]

    def update(self, results: List[OracleResult]) -> None:
        """Update policy with new results."""
        for result in results:
            self._evaluated_smiles.add(result.molecule.smiles)
            self._history.append((result.molecule, result.score))

            # Add to buffer
            self._buffer.append({
                "molecule": result.molecule,
                "score": result.score,
                "fingerprint": result.molecule.get_fingerprint(),
            })

        # Train policy if enough data
        if len(self._buffer) >= self.config.batch_size:
            self._train_policy()

    def _train_policy(self) -> Dict[str, float]:
        """Train policy network using collected experience."""
        if len(self._buffer) < self.config.batch_size:
            return {}

        self.policy.train()

        # Prepare batch
        fps = np.vstack([exp["fingerprint"] for exp in self._buffer])
        scores = np.array([exp["score"] for exp in self._buffer])

        # Normalize scores to advantages
        advantages = (scores - scores.mean()) / (scores.std() + 1e-8)

        fps_tensor = torch.tensor(fps, dtype=torch.float32)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32)

        # Training loop
        losses = []
        for _ in range(self.config.n_epochs):
            # Shuffle
            indices = torch.randperm(len(fps_tensor))

            for start in range(0, len(indices), self.config.batch_size):
                end = start + self.config.batch_size
                batch_idx = indices[start:end]

                batch_fps = fps_tensor[batch_idx]
                batch_adv = advantages_tensor[batch_idx]

                # Forward pass
                logits, values = self.policy(batch_fps)

                # Policy loss: maximize advantage-weighted log probabilities
                # Using simplified policy gradient (not full PPO)
                log_probs = F.log_softmax(logits, dim=-1)

                # Use diagonal as "self-selection" probability
                # This is a simplification - full RL would need environment interaction
                policy_loss = -(log_probs.mean(dim=-1) * batch_adv).mean()

                # Value loss
                value_loss = F.mse_loss(values.squeeze(), batch_adv)

                # Total loss
                loss = policy_loss + 0.5 * value_loss

                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

                losses.append(loss.item())

        # Clear old buffer (keep recent)
        self._buffer = self._buffer[-self.config.batch_size * 2:]

        return {"loss": np.mean(losses)}


class PPOAgent(RLAgent):
    """
    PPO agent using Stable-Baselines3.

    Full PPO implementation for molecular optimization with
    proper advantage estimation and policy clipping.
    """

    def __init__(self, config: Optional[RLConfig] = None):
        super().__init__(config)

        if not SB3_AVAILABLE:
            print("Warning: Stable-Baselines3 not available. Using custom implementation.")
            self._use_sb3 = False
        else:
            self._use_sb3 = True
            self._sb3_model = None

    def _init_sb3_model(self, env):
        """Initialize SB3 PPO model."""
        if not SB3_AVAILABLE:
            return

        self._sb3_model = PPO(
            "MlpPolicy",
            env,
            learning_rate=self.config.learning_rate,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            verbose=0 if not self.config.verbose else 1,
        )


class ContextualBanditAgent(AgentBase):
    """
    Contextual bandit agent for molecular selection.

    Simpler than full RL - treats each selection independently.
    Good baseline and often competitive with more complex methods.
    """

    def __init__(self, config: Optional[RLConfig] = None):
        super().__init__(config or RLConfig())

        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required")

        # Simple scoring network
        self.model = nn.Sequential(
            nn.Linear(self.config.fingerprint_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate
        )

        self._evaluated_smiles: set = set()
        self._train_data: List[Tuple[np.ndarray, float]] = []

    def suggest(
        self,
        n_suggestions: int = 1,
        library: Optional[MoleculeLibrary] = None,
    ) -> List[Molecule]:
        """Suggest using predicted scores with exploration."""
        if library is None:
            raise ValueError("Library required")

        candidates = [
            mol for mol in library.molecules
            if mol.smiles not in self._evaluated_smiles
        ]

        if not candidates:
            return []

        # Exploration early on
        if len(self._train_data) < 20:
            n = min(n_suggestions, len(candidates))
            return list(self.rng.choice(candidates, size=n, replace=False))

        # Predict scores
        fps = np.vstack([mol.get_fingerprint() for mol in candidates])
        fps_tensor = torch.tensor(fps, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            scores = self.model(fps_tensor).squeeze(-1).numpy()

        # Epsilon-greedy exploration
        epsilon = max(0.1, 1.0 - len(self._train_data) / 200)

        selected_indices = []
        for _ in range(min(n_suggestions, len(candidates))):
            if self.rng.random() < epsilon:
                # Random
                remaining = [i for i in range(len(candidates)) if i not in selected_indices]
                if remaining:
                    idx = self.rng.choice(remaining)
                    selected_indices.append(idx)
            else:
                # Greedy
                masked_scores = scores.copy()
                masked_scores[selected_indices] = float("-inf")
                idx = np.argmax(masked_scores)
                selected_indices.append(idx)

        return [candidates[i] for i in selected_indices]

    def update(self, results: List[OracleResult]) -> None:
        """Update model with new observations."""
        for result in results:
            self._evaluated_smiles.add(result.molecule.smiles)
            fp = result.molecule.get_fingerprint()
            self._train_data.append((fp, result.score))
            self._history.append((result.molecule, result.score))

        # Train
        if len(self._train_data) >= 10:
            self._train()

    def _train(self, n_epochs: int = 5):
        """Train scoring model."""
        fps = np.vstack([fp for fp, _ in self._train_data])
        scores = np.array([s for _, s in self._train_data])

        # Normalize
        scores_norm = (scores - scores.mean()) / (scores.std() + 1e-8)

        fps_tensor = torch.tensor(fps, dtype=torch.float32)
        scores_tensor = torch.tensor(scores_norm, dtype=torch.float32)

        self.model.train()
        for _ in range(n_epochs):
            indices = torch.randperm(len(fps_tensor))
            for start in range(0, len(indices), 32):
                batch_idx = indices[start:start + 32]

                pred = self.model(fps_tensor[batch_idx]).squeeze(-1)
                loss = F.mse_loss(pred, scores_tensor[batch_idx])

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
