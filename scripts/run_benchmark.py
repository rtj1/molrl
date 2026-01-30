#!/usr/bin/env python3
"""
Run benchmark comparing optimization agents and generate visualization.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.environment.oracle import SurrogateOracle
from src.environment.molecule import MoleculeLibrary
from src.agents.bayesian import BayesianOptimizationAgent, BayesianConfig
from src.agents.rl_agent import ContextualBanditAgent, RLConfig
from src.agents.random_agent import RandomAgent, AgentConfig
from src.utils.data_loader import load_zinc_250


def run_single_experiment(agent, oracle, library, n_iterations=100):
    """Run a single optimization experiment."""
    agent.reset()
    oracle.reset()

    result = agent.optimize(
        oracle=oracle,
        library=library,
        n_iterations=n_iterations,
        batch_size=1,
    )

    # Extract best-so-far trajectory
    scores = [s for _, s in result.history]
    best_so_far = np.maximum.accumulate(scores)

    return {
        "best_score": result.best_score,
        "trajectory": best_so_far,
        "n_queries": len(scores),
        "history": result.history,
    }


def run_benchmark(n_runs=3, query_budget=150, seed=42):
    """Run full benchmark with multiple agents."""
    print("=" * 60)
    print("MolRL Benchmark: Agent Comparison")
    print("=" * 60)

    # Load real molecular dataset
    print("\nLoading ZINC-250 dataset...")
    library = load_zinc_250()
    print(f"  Loaded {len(library)} molecules")

    # Define agents
    agents = {
        "Random": lambda: RandomAgent(AgentConfig(seed=seed, verbose=False)),
        "Bayesian Opt (EI)": lambda: BayesianOptimizationAgent(
            BayesianConfig(acquisition="ei", n_initial=15, verbose=False, seed=seed)
        ),
        "Bayesian Opt (UCB)": lambda: BayesianOptimizationAgent(
            BayesianConfig(acquisition="ucb", n_initial=15, ucb_beta=2.0, verbose=False, seed=seed)
        ),
        "Contextual Bandit": lambda: ContextualBanditAgent(
            RLConfig(verbose=False, seed=seed)
        ),
    }

    results = {name: [] for name in agents}

    for name, agent_fn in agents.items():
        print(f"\nBenchmarking {name}...")

        for run in range(n_runs):
            run_seed = seed + run * 100

            # Create fresh oracle and agent for each run
            oracle = SurrogateOracle(
                objective="qed",
                noise_std=0.05,
                max_queries=query_budget,
                seed=run_seed,
            )

            agent = agent_fn()
            agent.rng = np.random.default_rng(run_seed)

            result = run_single_experiment(agent, oracle, library, n_iterations=query_budget)
            results[name].append(result)

            print(f"  Run {run + 1}/{n_runs}: Best = {result['best_score']:.4f}")

    return results, library


def compute_statistics(results):
    """Compute summary statistics."""
    stats = {}

    for name, runs in results.items():
        best_scores = [r["best_score"] for r in runs]

        # Compute queries to reach thresholds
        thresholds = [0.5, 0.6, 0.7, 0.8]
        queries_to_threshold = {}

        for thresh in thresholds:
            queries = []
            for r in runs:
                traj = r["trajectory"]
                reached = np.where(traj >= thresh)[0]
                if len(reached) > 0:
                    queries.append(reached[0] + 1)
                else:
                    queries.append(len(traj))
            queries_to_threshold[thresh] = np.mean(queries)

        stats[name] = {
            "best_mean": np.mean(best_scores),
            "best_std": np.std(best_scores),
            "queries_to_threshold": queries_to_threshold,
        }

    return stats


def plot_results(results, save_path="docs/benchmark_results.png"):
    """Generate benchmark visualization."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {
        "Random": "#808080",
        "Bayesian Opt (EI)": "#2ecc71",
        "Bayesian Opt (UCB)": "#3498db",
        "Contextual Bandit": "#e74c3c",
    }

    # Left plot: Best score over queries
    ax1 = axes[0]

    for name, runs in results.items():
        # Aggregate trajectories
        max_len = max(len(r["trajectory"]) for r in runs)
        trajectories = []

        for r in runs:
            traj = r["trajectory"]
            # Pad to max length
            padded = np.pad(traj, (0, max_len - len(traj)), mode='edge')
            trajectories.append(padded)

        trajectories = np.array(trajectories)
        mean_traj = np.mean(trajectories, axis=0)
        std_traj = np.std(trajectories, axis=0)

        x = np.arange(1, len(mean_traj) + 1)
        ax1.plot(x, mean_traj, label=name, color=colors.get(name, "black"), linewidth=2)
        ax1.fill_between(x, mean_traj - std_traj, mean_traj + std_traj,
                         alpha=0.2, color=colors.get(name, "black"))

    ax1.set_xlabel("Oracle Queries", fontsize=12)
    ax1.set_ylabel("Best QED Score", fontsize=12)
    ax1.set_title("Optimization Progress", fontsize=14)
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, 150)
    ax1.axhline(y=0.7, color='gray', linestyle='--', alpha=0.5, label='Target')

    # Right plot: Sample efficiency (queries to reach threshold)
    ax2 = axes[1]

    stats = compute_statistics(results)
    thresholds = [0.5, 0.6, 0.7, 0.8]
    x = np.arange(len(thresholds))
    width = 0.2

    for i, (name, stat) in enumerate(stats.items()):
        queries = [stat["queries_to_threshold"].get(t, 150) for t in thresholds]
        ax2.bar(x + i * width, queries, width, label=name, color=colors.get(name, "black"))

    ax2.set_xlabel("Target QED Score", fontsize=12)
    ax2.set_ylabel("Queries Required", fontsize=12)
    ax2.set_title("Sample Efficiency", fontsize=14)
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels([str(t) for t in thresholds])
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save
    save_path = Path(save_path)
    save_path.parent.mkdir(exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")

    plt.close()


def print_summary_table(results):
    """Print summary table."""
    stats = compute_statistics(results)

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)
    print(f"{'Agent':<25} {'Best Score':>12} {'Queries→0.7':>15} {'Queries→0.8':>15}")
    print("-" * 70)

    for name, stat in stats.items():
        q_07 = stat["queries_to_threshold"].get(0.7, 150)
        q_08 = stat["queries_to_threshold"].get(0.8, 150)
        print(f"{name:<25} {stat['best_mean']:>8.4f}±{stat['best_std']:.2f} {q_07:>15.1f} {q_08:>15.1f}")

    print("=" * 70)

    # Calculate speedup
    random_q7 = stats["Random"]["queries_to_threshold"].get(0.7, 150)
    bo_q7 = stats["Bayesian Opt (EI)"]["queries_to_threshold"].get(0.7, 150)
    speedup = random_q7 / bo_q7 if bo_q7 > 0 else 0

    print(f"\nBO achieves {speedup:.1f}x sample efficiency vs Random (queries to 0.7)")

    return stats


if __name__ == "__main__":
    # Run benchmark
    results, library = run_benchmark(n_runs=3, query_budget=150, seed=42)

    # Print results
    stats = print_summary_table(results)

    # Generate plot
    plot_results(results, save_path="docs/benchmark_results.png")

    print("\nBenchmark complete!")
