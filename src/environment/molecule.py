"""
Molecular representation and manipulation utilities.

Handles SMILES parsing, fingerprint generation, and molecular property calculation.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, QED
    from rdkit import DataStructs
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


@dataclass
class Molecule:
    """Represents a molecule with its properties and representations."""

    smiles: str
    fingerprint: Optional[np.ndarray] = None
    properties: Dict[str, float] = field(default_factory=dict)
    _mol: Any = field(default=None, repr=False)

    def __post_init__(self):
        if RDKIT_AVAILABLE and self._mol is None:
            self._mol = Chem.MolFromSmiles(self.smiles)
            if self._mol is None:
                raise ValueError(f"Invalid SMILES: {self.smiles}")

    @property
    def is_valid(self) -> bool:
        """Check if molecule is valid."""
        if not RDKIT_AVAILABLE:
            return True  # Assume valid if RDKit not available
        return self._mol is not None

    def get_fingerprint(
        self,
        radius: int = 2,
        n_bits: int = 2048
    ) -> np.ndarray:
        """Generate Morgan fingerprint."""
        if self.fingerprint is not None:
            return self.fingerprint

        if not RDKIT_AVAILABLE:
            # Return random fingerprint for testing without RDKit
            self.fingerprint = np.random.randint(0, 2, n_bits).astype(np.float32)
            return self.fingerprint

        fp = AllChem.GetMorganFingerprintAsBitVect(
            self._mol, radius, nBits=n_bits
        )
        arr = np.zeros(n_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        self.fingerprint = arr
        return self.fingerprint

    def compute_properties(self) -> Dict[str, float]:
        """Compute common molecular properties."""
        if not RDKIT_AVAILABLE:
            # Return dummy properties for testing
            self.properties = {
                "mw": np.random.uniform(200, 500),
                "logp": np.random.uniform(-1, 5),
                "qed": np.random.uniform(0, 1),
                "hbd": np.random.randint(0, 5),
                "hba": np.random.randint(0, 10),
                "tpsa": np.random.uniform(20, 140),
                "rotatable_bonds": np.random.randint(0, 10),
            }
            return self.properties

        self.properties = {
            "mw": Descriptors.MolWt(self._mol),
            "logp": Descriptors.MolLogP(self._mol),
            "qed": QED.qed(self._mol),
            "hbd": Descriptors.NumHDonors(self._mol),
            "hba": Descriptors.NumHAcceptors(self._mol),
            "tpsa": Descriptors.TPSA(self._mol),
            "rotatable_bonds": Descriptors.NumRotatableBonds(self._mol),
            "num_atoms": self._mol.GetNumAtoms(),
            "num_rings": Descriptors.RingCount(self._mol),
        }
        return self.properties

    @staticmethod
    def tanimoto_similarity(mol1: "Molecule", mol2: "Molecule") -> float:
        """Compute Tanimoto similarity between two molecules."""
        fp1 = mol1.get_fingerprint()
        fp2 = mol2.get_fingerprint()

        intersection = np.sum(np.minimum(fp1, fp2))
        union = np.sum(np.maximum(fp1, fp2))

        if union == 0:
            return 0.0
        return intersection / union

    def __hash__(self):
        return hash(self.smiles)

    def __eq__(self, other):
        if not isinstance(other, Molecule):
            return False
        return self.smiles == other.smiles


class MoleculeLibrary:
    """Collection of molecules with efficient lookup and sampling."""

    def __init__(self, molecules: Optional[List[Molecule]] = None):
        self.molecules: List[Molecule] = molecules or []
        self._smiles_to_idx: Dict[str, int] = {}
        self._rebuild_index()

    def _rebuild_index(self):
        """Rebuild SMILES to index mapping."""
        self._smiles_to_idx = {
            mol.smiles: idx for idx, mol in enumerate(self.molecules)
        }

    def add(self, molecule: Molecule) -> bool:
        """Add molecule if not already present. Returns True if added."""
        if molecule.smiles in self._smiles_to_idx:
            return False
        self._smiles_to_idx[molecule.smiles] = len(self.molecules)
        self.molecules.append(molecule)
        return True

    def get(self, smiles: str) -> Optional[Molecule]:
        """Get molecule by SMILES."""
        idx = self._smiles_to_idx.get(smiles)
        if idx is not None:
            return self.molecules[idx]
        return None

    def sample(self, n: int, replace: bool = False) -> List[Molecule]:
        """Sample n molecules from library."""
        if replace or n <= len(self.molecules):
            indices = np.random.choice(
                len(self.molecules), size=n, replace=replace
            )
            return [self.molecules[i] for i in indices]
        return self.molecules.copy()

    def get_fingerprint_matrix(self) -> np.ndarray:
        """Get fingerprints as matrix for batch operations."""
        return np.vstack([mol.get_fingerprint() for mol in self.molecules])

    def compute_diversity(self) -> float:
        """Compute average pairwise Tanimoto distance (diversity)."""
        if len(self.molecules) < 2:
            return 0.0

        fps = self.get_fingerprint_matrix()
        n = len(fps)

        # Sample for efficiency if library is large
        if n > 100:
            indices = np.random.choice(n, size=100, replace=False)
            fps = fps[indices]
            n = 100

        # Compute pairwise Tanimoto distances
        total_distance = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                intersection = np.sum(np.minimum(fps[i], fps[j]))
                union = np.sum(np.maximum(fps[i], fps[j]))
                if union > 0:
                    similarity = intersection / union
                    total_distance += (1 - similarity)
                    count += 1

        return total_distance / count if count > 0 else 0.0

    def __len__(self):
        return len(self.molecules)

    def __iter__(self):
        return iter(self.molecules)

    def __contains__(self, smiles: str):
        return smiles in self._smiles_to_idx


# Common drug-like molecule filters (Lipinski's Rule of Five)
def passes_lipinski(mol: Molecule) -> bool:
    """Check if molecule passes Lipinski's Rule of Five."""
    props = mol.compute_properties()
    violations = 0

    if props.get("mw", 0) > 500:
        violations += 1
    if props.get("logp", 0) > 5:
        violations += 1
    if props.get("hbd", 0) > 5:
        violations += 1
    if props.get("hba", 0) > 10:
        violations += 1

    return violations <= 1  # Allow one violation


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """Convert SMILES to canonical form."""
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)
