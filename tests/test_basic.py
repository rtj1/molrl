"""
Basic tests for MolRL components.
"""

import pytest
import numpy as np


class TestMolecule:
    """Tests for Molecule class."""

    def test_molecule_creation(self):
        from src.environment.molecule import Molecule

        mol = Molecule("CCO")  # Ethanol
        assert mol.is_valid
        assert mol.smiles == "CCO"

    def test_fingerprint_generation(self):
        from src.environment.molecule import Molecule

        mol = Molecule("CCO")
        fp = mol.get_fingerprint()

        assert fp.shape == (2048,)
        assert fp.dtype == np.float32

    def test_property_computation(self):
        from src.environment.molecule import Molecule

        mol = Molecule("CCO")
        props = mol.compute_properties()

        assert "mw" in props
        assert "logp" in props
        assert "qed" in props

    def test_tanimoto_similarity(self):
        from src.environment.molecule import Molecule

        mol1 = Molecule("CCO")
        mol2 = Molecule("CCCO")  # Propanol

        sim = Molecule.tanimoto_similarity(mol1, mol2)
        assert 0 <= sim <= 1


class TestMoleculeLibrary:
    """Tests for MoleculeLibrary class."""

    def test_library_creation(self):
        from src.environment.molecule import Molecule, MoleculeLibrary

        mols = [Molecule("CCO"), Molecule("CCCO")]
        library = MoleculeLibrary(mols)

        assert len(library) == 2

    def test_library_deduplication(self):
        from src.environment.molecule import Molecule, MoleculeLibrary

        mols = [Molecule("CCO"), Molecule("CCO")]
        library = MoleculeLibrary()
        for mol in mols:
            library.add(mol)

        assert len(library) == 1


class TestOracle:
    """Tests for Oracle classes."""

    def test_surrogate_oracle(self):
        from src.environment.molecule import Molecule
        from src.environment.oracle import SurrogateOracle

        oracle = SurrogateOracle(
            objective="qed",
            noise_std=0.0,
            max_queries=10,
        )

        mol = Molecule("CCO")
        result = oracle.query(mol)

        assert result.score is not None
        assert result.molecule == mol

    def test_query_budget(self):
        from src.environment.molecule import Molecule
        from src.environment.oracle import SurrogateOracle

        oracle = SurrogateOracle(max_queries=2)
        mol = Molecule("CCO")

        oracle.query(mol)
        oracle.query(Molecule("CCCO"))

        with pytest.raises(RuntimeError):
            oracle.query(Molecule("CCCCO"))

    def test_caching(self):
        from src.environment.molecule import Molecule
        from src.environment.oracle import SurrogateOracle

        oracle = SurrogateOracle(
            max_queries=10,
            cache_results=True,
        )

        mol = Molecule("CCO")
        result1 = oracle.query(mol)
        result2 = oracle.query(mol)

        # Same result from cache
        assert result1.score == result2.score
        assert oracle._query_count == 1  # Only counted once


class TestAgents:
    """Tests for optimization agents."""

    def test_random_agent(self):
        from src.environment.molecule import Molecule, MoleculeLibrary
        from src.agents.random_agent import RandomAgent

        library = MoleculeLibrary([
            Molecule("CCO"),
            Molecule("CCCO"),
            Molecule("CCCCO"),
        ])

        agent = RandomAgent()
        suggestions = agent.suggest(n_suggestions=2, library=library)

        assert len(suggestions) == 2
        assert all(mol in library.molecules for mol in suggestions)

    def test_bayesian_agent_initialization(self):
        from src.agents.bayesian import BayesianOptimizationAgent, BayesianConfig

        config = BayesianConfig(n_initial=5)
        agent = BayesianOptimizationAgent(config)

        assert agent.config.n_initial == 5


class TestDMTA:
    """Tests for DMTA orchestration."""

    def test_single_cycle(self):
        from src.environment.molecule import Molecule, MoleculeLibrary
        from src.environment.oracle import SurrogateOracle
        from src.agents.random_agent import RandomAgent
        from src.dmta.orchestrator import DMTACycle

        library = MoleculeLibrary([
            Molecule("CCO"),
            Molecule("CCCO"),
        ])
        oracle = SurrogateOracle(max_queries=10)
        agent = RandomAgent()

        cycle = DMTACycle(agent, oracle, library)

        # Run single cycle
        designed = cycle.design(n_molecules=1)
        made = cycle.make(designed)
        results = cycle.test(made)
        metrics = cycle.analyze(results)

        assert len(designed) == 1
        assert "mean_score" in metrics


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_sample_efficiency(self):
        from src.environment.molecule import Molecule
        from src.evaluation.metrics import compute_sample_efficiency

        history = [
            (Molecule("CCO"), 0.3),
            (Molecule("CCCO"), 0.5),
            (Molecule("CCCCO"), 0.8),
            (Molecule("CCCCCO"), 0.7),
        ]

        # Threshold 0.5 reached at query 2
        efficiency = compute_sample_efficiency(history, threshold=0.5)
        assert efficiency == 2

        # Threshold 0.9 never reached
        efficiency = compute_sample_efficiency(history, threshold=0.9)
        assert efficiency == 4

    def test_diversity(self):
        from src.environment.molecule import Molecule
        from src.evaluation.metrics import compute_diversity

        # Similar molecules should have low diversity
        mols = [Molecule("CCO"), Molecule("CCCO"), Molecule("CCCCO")]
        diversity = compute_diversity(mols)

        assert 0 <= diversity <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
