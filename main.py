#!/usr/bin/env python3
"""
MolRL: Autonomous Molecular Property Optimization

A closed-loop system for molecular discovery using reinforcement learning
and Bayesian optimization, demonstrating Design-Make-Test-Analyze (DMTA) cycles.

Usage:
    python main.py demo                 # Run quick demo
    python main.py benchmark            # Run full benchmark
    python main.py optimize --agent bo  # Run with specific agent

Author: Tharun Jagarlamudi
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def run_demo():
    """Run a quick demonstration of the DMTA cycle."""
    print("=" * 60)
    print("MolRL Demo: Autonomous Molecular Property Optimization")
    print("=" * 60)
    print()

    from src.environment.molecule import Molecule, MoleculeLibrary
    from src.environment.oracle import SurrogateOracle
    from src.agents.bayesian import BayesianOptimizationAgent, BayesianConfig
    from src.agents.random_agent import RandomAgent
    from src.dmta.orchestrator import DMTAOrchestrator, DMTAConfig
    from src.utils.data_loader import load_benchmark_molecules

    # Load molecules
    print("Loading molecular library...")
    library = load_benchmark_molecules("sample")
    print(f"  Loaded {len(library)} molecules")
    print()

    # Create oracle
    oracle = SurrogateOracle(
        objective="qed",
        noise_std=0.05,
        max_queries=100,
        seed=42,
    )

    # Create agent
    config = BayesianConfig(
        n_initial=10,
        batch_size=1,
        acquisition="ei",
        verbose=False,
    )
    agent = BayesianOptimizationAgent(config)

    # Run DMTA optimization
    print("Running DMTA optimization...")
    print("-" * 60)

    dmta_config = DMTAConfig(
        max_cycles=50,
        molecules_per_cycle=1,
        early_stopping_patience=15,
        verbose=True,
        log_frequency=10,
    )

    orchestrator = DMTAOrchestrator(
        agent=agent,
        oracle=oracle,
        library=library,
        config=dmta_config,
    )

    result = orchestrator.run()

    print()
    print("=" * 60)
    print("Demo Complete!")
    print(f"  Best Score: {result.best_score:.4f}")
    print(f"  Best Molecule: {result.best_molecule.smiles}")
    print(f"  Total Queries: {result.n_queries}")
    print("=" * 60)

    return result


def run_benchmark():
    """Run full benchmark comparing agents."""
    print("=" * 60)
    print("MolRL Benchmark: Agent Comparison")
    print("=" * 60)
    print()

    from src.environment.oracle import SurrogateOracle
    from src.agents.bayesian import BayesianOptimizationAgent, BayesianConfig
    from src.agents.rl_agent import RLAgent, RLConfig, ContextualBanditAgent
    from src.agents.random_agent import RandomAgent, AgentConfig
    from src.evaluation.metrics import Benchmarker
    from src.utils.data_loader import load_zinc_subset

    # Load larger library
    print("Loading molecular library...")
    library = load_zinc_subset(n_molecules=100)
    print(f"  Loaded {len(library)} molecules")
    print()

    # Create oracle
    oracle = SurrogateOracle(
        objective="binding_affinity",
        noise_std=0.1,
        max_queries=200,
        seed=42,
    )

    # Create benchmarker
    benchmarker = Benchmarker(
        oracle=oracle,
        library=library,
        optimal_score=10.0,  # Estimated optimal
        thresholds=[5.0, 7.0, 8.0],
        n_runs=3,
    )

    # Benchmark agents
    agents = {
        "Random": RandomAgent(AgentConfig(verbose=False)),
        "Bayesian (EI)": BayesianOptimizationAgent(
            BayesianConfig(acquisition="ei", n_initial=10, verbose=False)
        ),
        "Bayesian (UCB)": BayesianOptimizationAgent(
            BayesianConfig(acquisition="ucb", n_initial=10, verbose=False)
        ),
        "Contextual Bandit": ContextualBanditAgent(
            RLConfig(verbose=False)
        ),
    }

    for name, agent in agents.items():
        print(f"Benchmarking {name}...")
        benchmarker.run_agent(agent, name, n_iterations=100, batch_size=1)

    # Print results
    print()
    print(benchmarker.get_summary_table())

    return benchmarker


def run_optimization(args):
    """Run optimization with specified configuration."""
    from src.environment.oracle import SurrogateOracle
    from src.agents.bayesian import BayesianOptimizationAgent, BayesianConfig
    from src.agents.rl_agent import RLAgent, RLConfig
    from src.agents.random_agent import RandomAgent, AgentConfig
    from src.dmta.orchestrator import DMTAOrchestrator, DMTAConfig
    from src.utils.data_loader import load_zinc_subset

    # Load library
    library = load_zinc_subset(n_molecules=args.n_molecules)

    # Create oracle
    oracle = SurrogateOracle(
        objective=args.objective,
        noise_std=args.noise,
        max_queries=args.budget,
        seed=args.seed,
    )

    # Create agent
    if args.agent == "bo":
        agent = BayesianOptimizationAgent(
            BayesianConfig(
                acquisition=args.acquisition,
                n_initial=20,
                verbose=True,
            )
        )
    elif args.agent == "rl":
        agent = RLAgent(RLConfig(verbose=True))
    elif args.agent == "random":
        agent = RandomAgent(AgentConfig(verbose=True))
    else:
        raise ValueError(f"Unknown agent: {args.agent}")

    # Run optimization
    dmta_config = DMTAConfig(
        max_cycles=args.cycles,
        molecules_per_cycle=args.batch_size,
        early_stopping_patience=args.patience,
        verbose=True,
    )

    orchestrator = DMTAOrchestrator(
        agent=agent,
        oracle=oracle,
        library=library,
        config=dmta_config,
    )

    result = orchestrator.run()
    return result


def main():
    parser = argparse.ArgumentParser(
        description="MolRL: Autonomous Molecular Property Optimization"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run quick demo")

    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run agent benchmark")

    # Optimize command
    opt_parser = subparsers.add_parser("optimize", help="Run optimization")
    opt_parser.add_argument(
        "--agent", type=str, default="bo",
        choices=["bo", "rl", "random"],
        help="Agent type"
    )
    opt_parser.add_argument(
        "--objective", type=str, default="qed",
        choices=["qed", "logp", "binding_affinity", "multi_objective"],
        help="Optimization objective"
    )
    opt_parser.add_argument(
        "--acquisition", type=str, default="ei",
        choices=["ei", "ucb", "thompson"],
        help="Acquisition function for BO"
    )
    opt_parser.add_argument(
        "--budget", type=int, default=200,
        help="Query budget"
    )
    opt_parser.add_argument(
        "--cycles", type=int, default=100,
        help="Max DMTA cycles"
    )
    opt_parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Molecules per cycle"
    )
    opt_parser.add_argument(
        "--n-molecules", type=int, default=500,
        help="Library size"
    )
    opt_parser.add_argument(
        "--noise", type=float, default=0.1,
        help="Oracle noise level"
    )
    opt_parser.add_argument(
        "--patience", type=int, default=20,
        help="Early stopping patience"
    )
    opt_parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    if args.command == "demo":
        run_demo()
    elif args.command == "benchmark":
        run_benchmark()
    elif args.command == "optimize":
        run_optimization(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
