"""
Synthetic Network Diffusion Model (toy NDM) for the closed-loop demo.

This is a deliberately simplified stand-in for the real eNDM. The real eNDM:
  - Uses the marmoset connectome (~50-100 ROIs)
  - Integrates 237 Allen Brain Atlas genes as regional vulnerability priors
  - Has 47 free parameters after gene-based reduction
  - Produces R²=0.839 against held-out month-12 PET data

The toy NDM here:
  - Uses a synthetic connectome (small-world graph, configurable size)
  - Generates synthetic "gene expression" as random regional vulnerabilities
  - Has parameters analogous to the real model: diffusion rate, gene-weighting,
    seeding pattern, time horizon
  - Produces noisy "PET-like" trajectories that the closed loop can score

The point is NOT scientific accuracy. The point is to demonstrate that the
five-agent architecture closes the loop end-to-end on a parameterizable
simulation engine that ACCEPTS the same kind of configuration the real eNDM
would accept. Swapping the toy for the real eNDM is then a matter of replacing
this single file.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, Any
import json


@dataclass
class NDMConfig:
    """Configuration for one NDM simulation run.

    These fields mirror what the real eNDM accepts: a diffusion rate, a
    gene-weighting scheme, a seeding pattern, and a time horizon. The
    Hypothesis Agent generates instances of this config; the Experiment
    Agent runs them; the Evaluation Agent scores the outputs.
    """
    # Core diffusion parameters
    diffusion_rate: float = 0.05         # rate of pathology spread along edges
    gene_weight: float = 1.0             # how strongly gene priors shape vulnerability
    seed_region: int = 0                 # which ROI gets the initial pathology
    seed_amplitude: float = 1.0          # initial pathology load at seed
    decay_rate: float = 0.001            # baseline clearance/decay

    # Regularization (analog to the real eNDM's 47-parameter regime)
    l2_penalty: float = 0.01

    # Run-time
    n_timesteps: int = 12                # months of simulated progression
    random_seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def signature(self) -> str:
        """Short string ID for this config — used for provenance."""
        return (f"d{self.diffusion_rate:.3f}_g{self.gene_weight:.2f}_"
                f"s{self.seed_region}_a{self.seed_amplitude:.2f}_"
                f"dec{self.decay_rate:.4f}_l2{self.l2_penalty:.3f}")


def make_synthetic_brain(n_regions: int = 30, seed: int = 0) -> Dict[str, np.ndarray]:
    """Generate a synthetic small-world brain graph with mock 'gene expression'.

    Returns:
        connectome: (n_regions, n_regions) symmetric weighted adjacency matrix
        gene_priors: (n_regions,) regional vulnerability scores in [0, 1]
    """
    rng = np.random.RandomState(seed)

    # Small-world-ish connectome: ring backbone + random long-range edges
    A = np.zeros((n_regions, n_regions))
    for i in range(n_regions):
        # ring backbone
        for offset in (1, 2):
            j = (i + offset) % n_regions
            A[i, j] = A[j, i] = rng.uniform(0.3, 0.8)
        # ~3 long-range edges per node
        for _ in range(3):
            j = rng.randint(0, n_regions)
            if j != i and A[i, j] == 0:
                A[i, j] = A[j, i] = rng.uniform(0.05, 0.3)

    # Gene priors: regional vulnerability scores (mock 237-gene aggregate)
    gene_priors = rng.beta(2.0, 5.0, size=n_regions)  # skewed toward low vulnerability

    return {"connectome": A, "gene_priors": gene_priors}


def simulate_ndm(config: NDMConfig, brain: Dict[str, np.ndarray]) -> np.ndarray:
    """Run one NDM simulation under the given config.

    Returns a (n_timesteps, n_regions) array of regional pathology trajectories.
    This is the toy analog of the real eNDM output that gets compared to PET.
    """
    A = brain["connectome"]
    g = brain["gene_priors"]
    n = A.shape[0]
    rng = np.random.RandomState(config.random_seed)

    # Initialize pathology
    x = np.zeros(n)
    x[config.seed_region] = config.seed_amplitude

    # Effective diffusion: weighted by gene priors
    vulnerability = 1.0 + config.gene_weight * g
    L = np.diag(A.sum(axis=1)) - A  # graph Laplacian

    trajectories = np.zeros((config.n_timesteps, n))
    trajectories[0] = x

    for t in range(1, config.n_timesteps):
        # Pathology spreads along edges, modulated by regional vulnerability
        spread = -config.diffusion_rate * (L @ x) * vulnerability
        decay = -config.decay_rate * x
        x = x + spread + decay
        x = np.clip(x, 0, None)  # pathology can't go negative
        # Small observation noise (analog to PET measurement noise)
        x = x + rng.normal(0, 0.005, size=n)
        x = np.clip(x, 0, None)
        trajectories[t] = x

    return trajectories


def make_ground_truth(brain: Dict[str, np.ndarray], seed: int = 999) -> np.ndarray:
    """Generate the 'true' trajectory the closed loop is trying to recover.

    In the real project, this is the held-out marmoset PET data. Here, we
    simulate it from a known 'true' config — the closed loop's job is to find
    a config that reproduces these trajectories without seeing the true config.
    """
    true_config = NDMConfig(
        diffusion_rate=0.04,
        gene_weight=1.5,
        seed_region=0,
        seed_amplitude=1.0,
        decay_rate=0.002,
        l2_penalty=0.01,
        n_timesteps=12,
        random_seed=seed,
    )
    return simulate_ndm(true_config, brain)


if __name__ == "__main__":
    brain = make_synthetic_brain(n_regions=30, seed=0)
    truth = make_ground_truth(brain)
    print(f"Synthetic brain: {brain['connectome'].shape[0]} regions, "
          f"{int((brain['connectome'] > 0).sum() / 2)} edges")
    print(f"Ground-truth trajectory shape: {truth.shape}")
    print(f"Pathology at t=0: {truth[0].sum():.3f}")
    print(f"Pathology at t=11: {truth[-1].sum():.3f}")
