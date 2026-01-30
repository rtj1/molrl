"""
Random baseline agent for comparison.

Essential for demonstrating that learned methods actually improve over random search.
"""

from typing import List, Optional

from .base import AgentBase, AgentConfig
from ..environment.molecule import Molecule, MoleculeLibrary
from ..environment.oracle import OracleResult


class RandomAgent(AgentBase):
    """
    Random selection baseline.

    Important for:
    - Establishing baseline performance
    - Sanity checking optimization methods
    - Understanding the difficulty of the search space
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        super().__init__(config)
        self._evaluated_smiles: set = set()

    def suggest(
        self,
        n_suggestions: int = 1,
        library: Optional[MoleculeLibrary] = None,
    ) -> List[Molecule]:
        """Randomly select molecules."""
        if library is None:
            raise ValueError("Library required for random agent")

        # Filter already evaluated
        candidates = [
            mol for mol in library.molecules
            if mol.smiles not in self._evaluated_smiles
        ]

        if not candidates:
            return []

        n_to_select = min(n_suggestions, len(candidates))
        selected = self.rng.choice(
            candidates,
            size=n_to_select,
            replace=False
        ).tolist()

        return selected

    def update(self, results: List[OracleResult]) -> None:
        """Track evaluated molecules."""
        for result in results:
            self._evaluated_smiles.add(result.molecule.smiles)
            self._history.append((result.molecule, result.score))

            if result.score > self._best_score:
                self._best_score = result.score
                self._best_molecule = result.molecule
