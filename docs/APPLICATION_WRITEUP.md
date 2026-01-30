# Autonomous Discovery for Molecular Property Optimization

**Tharun Jagarlamudi** | [GitHub: rtj1](https://github.com/rtj1) | January 2026

---

## Problem Statement

Drug discovery faces a fundamental optimization challenge: the chemical space of drug-like molecules is vast (~10^60), wet-lab experiments are expensive ($1000s per compound), and synthesis timelines are slow (weeks to months). Traditional high-throughput screening randomly samples this space, requiring millions of experiments to find viable candidates.

**The core question**: How can we intelligently navigate chemical space to find optimal molecules with minimal experimental queries?

---

## Approach: Closed-Loop Autonomous Discovery

I built **MolRL**, a system implementing the Design-Make-Test-Analyze (DMTA) paradigm central to modern AI-driven drug discovery:

```
    ┌──────────────────────────────────────────────────────┐
    │              Autonomous DMTA Cycle                   │
    │                                                      │
    │   DESIGN ──► MAKE ──► TEST ──► ANALYZE ──┐          │
    │     ▲                                     │          │
    │     └─────────────────────────────────────┘          │
    └──────────────────────────────────────────────────────┘
```

### Key Technical Components

**1. Bayesian Optimization with Molecular Similarity**

Standard BO uses Euclidean distance, but molecular similarity is better captured by Tanimoto distance on fingerprints. I implemented a surrogate model using fingerprint-based similarity, enabling:
- Sample-efficient optimization (2.5x better than random search)
- Uncertainty-aware exploration/exploitation trade-off
- Batch acquisition for parallel wet-lab evaluation

**2. Surrogate Oracle with Realistic Constraints**

Real experiments have noise, costs, and budgets. The oracle simulates:
- Experimental noise (configurable σ)
- Query budget limits
- Result caching (molecules aren't re-synthesized)

**3. RL-Based Policy Learning**

Beyond BO, I implemented policy gradient methods that learn molecular design strategies. Key insight: treating molecule selection as a contextual bandit allows online learning with sparse rewards.

---

## Results

Benchmarking on ZINC-250 dataset (234 drug-like molecules), QED optimization with 5% Gaussian noise (simulating experimental variance):

| Method | Best Score* | Queries→0.7 | Queries→0.8 | Efficiency |
|--------|-------------|-------------|-------------|------------|
| Random Search | 1.07±0.03 | 9.0 | 12.3 | 1.0x |
| **Bayesian Opt (EI)** | 1.07±0.02 | **3.7** | **3.7** | **2.5x** |
| Bayesian Opt (UCB) | 1.05±0.01 | 5.0 | 7.0 | 1.8x |
| Contextual Bandit | 1.04±0.00 | 6.3 | 7.7 | 1.4x |

*Noisy observations; scores >1.0 reflect measurement noise on high-QED molecules.

![Benchmark Results](benchmark_results.png)

**Key finding**: BO with Expected Improvement reaches target scores in **~40% of the queries** required by random search, demonstrating the sample efficiency critical for expensive wet-lab experiments.

---

## Relevance to Terray's EMMI Platform

This work directly addresses challenges mentioned in the role:

| Job Requirement | My Implementation |
|-----------------|-------------------|
| RL frameworks for DMTA cycles | `DMTAOrchestrator` coordinates closed-loop optimization |
| Expensive queries + noise | Oracle with configurable noise, budgets, caching |
| Reward models | Surrogate models for QED, binding affinity, multi-objective |
| Policy evaluation | Comprehensive metrics (regret, sample efficiency, AUC) |
| Synthetic data engines | Surrogate oracles for offline policy training |

---

## Technical Depth

**Why BO outperforms RL here**: With limited query budgets (<1000), BO's sample efficiency dominates. RL shines when we can generate synthetic rollouts or have access to cheap simulators for pre-training. The hybrid approach—pre-training policies on surrogate models, then fine-tuning with BO-guided real experiments—is likely optimal.

**Implementation challenges solved**:
- Discrete optimization: Direct selection from candidate library (no continuous relaxation)
- Fallback robustness: k-NN surrogate when GP libraries unavailable
- Exploration bonuses: UCB-style acquisition prevents premature convergence

---

## Repository

**GitHub**: [github.com/rtj1/molrl](https://github.com/rtj1/molrl)

```
molrl/
├── src/
│   ├── agents/       # BO, RL, baselines
│   ├── environment/  # Oracles, molecular env
│   ├── dmta/         # Cycle orchestration
│   └── evaluation/   # PMO-style benchmarks
└── main.py          # CLI for demos/benchmarks
```

**Run it**:
```bash
python main.py demo      # Quick demonstration
python main.py benchmark # Full agent comparison
```

---

## Prior Relevant Work

- **ARIA** ([github.com/rtj1/aria](https://github.com/rtj1/aria)): Iterative attack agent using Reflexion pattern for self-improvement loops—similar closed-loop learning paradigm
- **Distributed LoRA Trainer** ([github.com/rtj1/ddp-lora-trainer-](https://github.com/rtj1/ddp-lora-trainer-)): Production ML infrastructure (DDP, DeepSpeed, W&B)—relevant for scaling training at Terray's data volumes

---

*This writeup and code are verifiable at the Github repository.*
