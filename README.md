# MolRL: Autonomous Molecular Property Optimization

A closed-loop system for molecular discovery using **reinforcement learning** and **Bayesian optimization**, demonstrating **Design-Make-Test-Analyze (DMTA)** cycles.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Overview

MolRL implements the core workflow used in modern drug discovery platforms: iterative cycles of molecular design, synthesis, testing, and analysis. This project demonstrates:

- **Bayesian Optimization** for sample-efficient molecular optimization
- **Reinforcement Learning** for learning design policies
- **DMTA Cycle Orchestration** mimicking real drug discovery workflows
- **Surrogate Oracles** simulating expensive wet-lab experiments
- **Comprehensive Evaluation** with standard benchmarking metrics

```
┌─────────────────────────────────────────────────────────────┐
│                    DMTA Cycle                               │
│                                                             │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────┐ │
│   │  DESIGN  │───▶│   MAKE   │───▶│   TEST   │───▶│ANALYZE│
│   │ (Policy) │    │(Validate)│    │ (Oracle) │    │(Learn)│ │
│   └──────────┘    └──────────┘    └──────────┘    └──────┘ │
│        ▲                                              │     │
│        └──────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

### 🧪 Molecular Environment
- **Surrogate Oracles**: Simulate binding affinity, QED, and multi-objective optimization
- **Configurable Noise**: Model experimental uncertainty in real assays
- **Query Budgets**: Enforce resource constraints like in real discovery
- **Molecular Representations**: Fingerprints, properties, validity checking

### 🤖 Optimization Agents
- **Bayesian Optimization**: GP-based with EI, UCB, Thompson sampling
- **RL Agents**: PPO-style policy learning for molecular selection
- **Contextual Bandits**: Simple but effective baseline
- **Random Baseline**: For fair comparisons

### 📊 Evaluation Framework
- **Sample Efficiency**: Queries to reach score thresholds
- **Regret Curves**: Simple and cumulative regret
- **Top-k Metrics**: Mean/median of best molecules found
- **Diversity**: Chemical space coverage
- **AUC-Top-k**: Area under optimization curve

---

## Installation

```bash
# Clone the repository
git clone https://github.com/rtj1/molrl.git
cd molrl

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- **Core**: PyTorch, NumPy, SciPy
- **Chemistry**: RDKit (optional but recommended)
- **Bayesian Optimization**: BoTorch, GPyTorch
- **Reinforcement Learning**: Gymnasium, Stable-Baselines3
- **Experiment Tracking**: Weights & Biases

---

## Quick Start

### Run Demo
```bash
python main.py demo
```

### Run Benchmark
```bash
python main.py benchmark
```

### Custom Optimization
```bash
python main.py optimize \
    --agent bo \
    --objective binding_affinity \
    --acquisition ei \
    --budget 500 \
    --cycles 100
```

---

## Architecture

```
molrl/
├── src/
│   ├── agents/           # Optimization agents
│   │   ├── base.py       # Agent interface
│   │   ├── bayesian.py   # Bayesian Optimization
│   │   ├── rl_agent.py   # RL-based agents
│   │   └── random_agent.py
│   │
│   ├── environment/      # Molecular environment
│   │   ├── molecule.py   # Molecule representation
│   │   ├── oracle.py     # Property oracles
│   │   └── molecular_env.py  # Gym environment
│   │
│   ├── rewards/          # Reward models
│   │   └── reward_model.py   # QED, binding, multi-objective
│   │
│   ├── dmta/             # DMTA orchestration
│   │   └── orchestrator.py   # Cycle management
│   │
│   ├── evaluation/       # Benchmarking
│   │   └── metrics.py    # Sample efficiency, regret, etc.
│   │
│   └── utils/            # Utilities
│       ├── data_loader.py
│       └── visualization.py
│
├── configs/              # YAML configurations
├── tests/                # Unit tests
└── main.py              # CLI entry point
```

---

## Example: Bayesian Optimization for Drug Discovery

```python
from src.environment.oracle import SurrogateOracle
from src.agents.bayesian import BayesianOptimizationAgent, BayesianConfig
from src.dmta.orchestrator import DMTAOrchestrator, DMTAConfig
from src.utils.data_loader import load_zinc_subset

# Load molecular library
library = load_zinc_subset(n_molecules=1000)

# Create oracle simulating binding affinity assay
oracle = SurrogateOracle(
    objective="binding_affinity",
    noise_std=0.1,      # Experimental noise
    max_queries=500,    # Query budget
)

# Create Bayesian Optimization agent
agent = BayesianOptimizationAgent(
    BayesianConfig(
        acquisition="ei",       # Expected Improvement
        n_initial=20,           # Initial random samples
        kernel="tanimoto",      # Molecular fingerprint kernel
    )
)

# Run DMTA optimization
orchestrator = DMTAOrchestrator(
    agent=agent,
    oracle=oracle,
    library=library,
    config=DMTAConfig(
        max_cycles=100,
        molecules_per_cycle=5,
        early_stopping_patience=20,
    )
)

result = orchestrator.run()
print(f"Best molecule: {result.best_molecule.smiles}")
print(f"Best score: {result.best_score:.4f}")
```

---

## Why This Matters for Drug Discovery

### The Challenge
- Wet-lab experiments are **expensive** ($1000s per compound)
- Synthesis takes **weeks to months**
- Chemical space is **vast** (10^60 drug-like molecules)
- We need **sample-efficient** optimization

### The Solution: Autonomous DMTA
1. **Surrogate Models**: Learn structure-activity relationships from data
2. **Active Learning**: Intelligently select which molecules to test
3. **Closed-Loop**: Continuously improve with each experimental cycle
4. **Uncertainty Quantification**: Know when to explore vs. exploit

This is exactly the approach used by modern AI-driven drug discovery companies.

---

## Benchmarking Results

Benchmark on ZINC-250 dataset (234 molecules), QED optimization with 5% noise:

| Agent | Best Score | Queries→0.7 | Queries→0.8 | Efficiency |
|-------|------------|-------------|-------------|------------|
| Random | 1.07±0.03 | 9.0 | 12.3 | 1.0x |
| BO (EI) | 1.07±0.02 | **3.7** | **3.7** | **2.5x** |
| BO (UCB) | 1.05±0.01 | 5.0 | 7.0 | 1.8x |
| Contextual Bandit | 1.04±0.00 | 6.3 | 7.7 | 1.4x |

Bayesian Optimization achieves **2.5x sample efficiency** over random search.

---

## Configuration

See `configs/default.yaml` for full configuration options:

```yaml
oracle:
  type: surrogate
  noise_std: 0.1
  max_queries: 1000

agent:
  type: bayesian
  bayesian:
    acquisition: ei
    n_initial: 20
    batch_size: 5

dmta:
  max_cycles: 100
  molecules_per_cycle: 10
  early_stopping:
    patience: 20
```

---

## Extending MolRL

### Adding a New Agent
```python
from src.agents.base import AgentBase

class MyAgent(AgentBase):
    def suggest(self, n_suggestions, library):
        # Implement molecule selection logic
        pass

    def update(self, results):
        # Learn from oracle results
        pass
```

### Adding a New Oracle
```python
from src.environment.oracle import OracleBase

class DockingOracle(OracleBase):
    def _compute_score(self, molecule):
        # Run docking simulation
        return docking_score
```

---

## References

- [Practical Molecular Optimization (PMO) Benchmark](https://arxiv.org/abs/2206.12411)
- [GuacaMol: Benchmarking Models for de Novo Molecular Design](https://arxiv.org/abs/1811.09621)
- [Bayesian Optimization for Drug Discovery](https://arxiv.org/abs/1904.08841)
- [Reinforcement Learning for Molecular Design](https://arxiv.org/abs/1711.10907)

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Author

**Tharun Jagarlamudi**
- GitHub: [@rtj1](https://github.com/rtj1)
