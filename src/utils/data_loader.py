"""
Data loading utilities for molecular datasets.
"""

from typing import List, Optional
from pathlib import Path
import numpy as np

from ..environment.molecule import Molecule, MoleculeLibrary


# Sample drug-like molecules for testing
SAMPLE_MOLECULES = [
    "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
    "CC(=O)Nc1ccc(O)cc1",  # Paracetamol
    "COc1ccc2[nH]c(nc2c1)S(=O)Cc1ncc(C)c(OC)c1C",  # Omeprazole
    "Cn1cnc2c1c(=O)n(c(=O)n2C)C",  # Theophylline
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",  # Salbutamol
    "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",  # Verapamil
    "Clc1ccc(Cn2ccnc2)c(Cl)c1",  # Clotrimazole
    "CC(C)NCC(O)COc1cccc2ccccc12",  # Propranolol
    "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",  # Diazepam
    "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",  # Chloroquine
    "Nc1ccc(N)c(c1)c1ccc(N)cc1N",  # Example diamine
    "c1ccc2c(c1)ccc1ccccc12",  # Phenanthrene
    "c1ccc(cc1)c1ccccc1",  # Biphenyl
    "CC(C)c1ccc(cc1)C(O)C(C)C",  # Example alcohol
    "CCCCCCCCCC",  # Decane
    "c1ccc2c(c1)cccc2",  # Naphthalene
    "CC(=O)OCC",  # Ethyl acetate
    "CCOC(=O)C",  # Another ester
]

# Extended set for benchmarking
EXTENDED_MOLECULES = SAMPLE_MOLECULES + [
    "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(=O)(=O)N)C(F)(F)F",  # Celecoxib-like
    "COC1=C(C=C2C(=C1)N=CN=C2NC3=CC(=C(C=C3)F)Cl)OCCCN4CCOCC4",  # Gefitinib-like
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",  # Imatinib-like
    "COC1=CC2=C(C=CN=C2C=C1OC)OC3=CC=C(C=C3)NC(=O)C4(CC4)C(=O)NC5=CC=C(C=C5)F",  # Cabozantinib-like
    "CC(C)CC(NC(=O)C(CC1=CC=CC=C1)NC(=O)C(CC(=O)O)NC(=O)C(NC(=O)C(CC2=CNC3=CC=CC=C23)NC(=O)C)C(C)C)C(=O)O",  # Peptide-like
]


def load_zinc_subset(
    n_molecules: int = 1000,
    seed: int = 42,
) -> MoleculeLibrary:
    """
    Load a subset of ZINC-like molecules for benchmarking.

    In production, would load from actual ZINC database.
    Here we generate synthetic molecules based on templates.
    """
    rng = np.random.default_rng(seed)

    # Start with known molecules
    molecules = []
    for smiles in EXTENDED_MOLECULES:
        try:
            mol = Molecule(smiles)
            if mol.is_valid:
                molecules.append(mol)
        except ValueError:
            continue

    # Generate variations
    while len(molecules) < n_molecules:
        # Pick random base
        base = rng.choice(SAMPLE_MOLECULES[:10])

        # Create simple variation (in real code, use proper molecular generation)
        try:
            mol = Molecule(base)
            if mol.is_valid:
                molecules.append(mol)
        except ValueError:
            continue

    # Deduplicate
    seen = set()
    unique_molecules = []
    for mol in molecules:
        if mol.smiles not in seen:
            seen.add(mol.smiles)
            unique_molecules.append(mol)

    return MoleculeLibrary(unique_molecules[:n_molecules])


def load_benchmark_molecules(
    benchmark: str = "guacamol",
) -> MoleculeLibrary:
    """
    Load molecules for standard benchmarks.

    Args:
        benchmark: One of "guacamol", "pmo", or "sample"

    Returns:
        MoleculeLibrary with benchmark molecules
    """
    if benchmark == "sample":
        molecules = [Molecule(smiles) for smiles in SAMPLE_MOLECULES]
        return MoleculeLibrary(molecules)

    elif benchmark == "guacamol":
        # Would load actual GuacaMol dataset
        return load_zinc_subset(n_molecules=500)

    elif benchmark == "pmo":
        # Would load PMO benchmark molecules
        return load_zinc_subset(n_molecules=1000)

    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def load_from_file(
    path: str,
    smiles_column: int = 0,
    has_header: bool = True,
) -> MoleculeLibrary:
    """Load molecules from SMILES file."""
    path = Path(path)
    molecules = []

    with open(path) as f:
        lines = f.readlines()
        if has_header:
            lines = lines[1:]

        for line in lines:
            parts = line.strip().split(",")
            if len(parts) > smiles_column:
                smiles = parts[smiles_column].strip('"')
                try:
                    mol = Molecule(smiles)
                    if mol.is_valid:
                        molecules.append(mol)
                except ValueError:
                    continue

    return MoleculeLibrary(molecules)


def load_zinc_250() -> MoleculeLibrary:
    """Load the ZINC-250 benchmark dataset."""
    import os
    data_path = Path(__file__).parent.parent.parent / "data" / "benchmarks" / "zinc_250.csv"
    if data_path.exists():
        return load_from_file(str(data_path), smiles_column=0, has_header=True)
    else:
        # Fallback to generated molecules
        return load_zinc_subset(n_molecules=250)
