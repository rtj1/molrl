# Autonomous Discovery for Molecular Property Optimization

**Tharun Jagarlamudi** | [github.com/rtj1](https://github.com/rtj1) | January 2026

## Problem

Drug discovery requires navigating vast chemical space (~10^60 molecules) with expensive experiments ($1000s/compound). How can we find optimal molecules with minimal queries?

## Approach: MolRL

I built **MolRL**, implementing the Design-Make-Test-Analyze (DMTA) closed-loop paradigm:

```
DESIGN ──► MAKE ──► TEST ──► ANALYZE ──┐
  ▲                                     │
  └─────────────────────────────────────┘
```

**Key components:**
- **Bayesian Optimization**: Fingerprint-based surrogate model with Expected Improvement acquisition for sample-efficient search
- **Surrogate Oracle**: Simulates wet-lab experiments with configurable noise, query budgets, and result caching
- **RL Agents**: Contextual bandit for online policy learning with sparse rewards

## Results

Benchmark on ZINC-250 (234 molecules), QED optimization, 5% noise:

| Method | Queries→0.7 | Queries→0.8 | Efficiency |
|--------|-------------|-------------|------------|
| Random | 9.0 | 12.3 | 1.0x |
| **BO (EI)** | **3.7** | **3.7** | **2.5x** |
| BO (UCB) | 5.0 | 7.0 | 1.8x |
| Contextual Bandit | 6.3 | 7.7 | 1.4x |

**BO achieves 2.5x sample efficiency**—reaching targets in 40% of the queries vs random search.

## Relevance to Terray

| Job Requirement | Implementation |
|-----------------|----------------|
| RL for DMTA cycles | `DMTAOrchestrator` closed-loop coordination |
| Expensive queries + noise | Oracle with budgets, noise, caching |
| Reward models | Surrogate models (QED, binding, multi-objective) |
| Policy evaluation | Regret, sample efficiency, AUC metrics |

## Repository

**GitHub**: [github.com/rtj1/molrl](https://github.com/rtj1/molrl)

```bash
python main.py demo      # Quick demo
python main.py benchmark # Full comparison
```

**Prior work**: [ARIA](https://github.com/rtj1/aria) (iterative agent with Reflexion), [DDP-LoRA-Trainer](https://github.com/rtj1/ddp-lora-trainer-) (distributed ML infrastructure)

---
*Code and results verifiable at the repository.*
