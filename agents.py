"""
Five-agent closed-loop architecture for autonomous neuroscience discovery.

This implements the same architecture proposed in the Google.org application:

    Literature Agent  →  Hypothesis Agent  →  Experiment Agent
                                                     ↓
    Synthesis Agent  ←  Evaluation Agent  ←─────────┘
          ↑
          └────── feeds back into next iteration ──────┐
                                                       ↓
                                          (next Hypothesis cycle)

Each agent is a standalone class with a clear input/output contract. The
architecture is LLM-agnostic: each agent has a `use_llm: bool` flag that
swaps between rule-based (no API calls, fully deterministic for the demo)
and LLM-backed (uses Anthropic API for the Hypothesis and Synthesis agents).

For the toy demo we run rule-based by default so it works on a laptop with
no API key. Setting use_llm=True elsewhere would route to the Claude API.
"""
from __future__ import annotations

import numpy as np
import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from datetime import datetime

from synthetic_ndm import NDMConfig, simulate_ndm, make_synthetic_brain, make_ground_truth


# =====================================================================
# Shared data structures
# =====================================================================

@dataclass
class Hypothesis:
    """A single hypothesis = a candidate NDM configuration to test."""
    id: str
    config: NDMConfig
    rationale: str               # human-readable explanation
    priors: Dict[str, Any]       # what literature/previous results informed it
    iteration: int               # which loop iteration generated it


@dataclass
class ExperimentResult:
    """Output of running one hypothesis through the simulation engine."""
    hypothesis_id: str
    trajectories: np.ndarray     # (n_timesteps, n_regions)
    runtime_seconds: float
    timestamp: str
    config_signature: str


@dataclass
class Verdict:
    """Output of evaluating one experiment against ground truth."""
    hypothesis_id: str
    r_squared: float
    r_squared_ci_low: float      # bootstrap 95% CI lower bound
    r_squared_ci_high: float     # bootstrap 95% CI upper bound
    rmse: float
    pass_threshold: bool         # did this beat our acceptance criterion?
    notes: str


# =====================================================================
# Agent 1 — Literature Agent
# =====================================================================

class LiteratureAgent:
    """Extracts parameter priors from literature.

    In the real system, this uses RAG over PubMed to extract reported
    parameter values, ranges, and constraints from neuroscience papers.

    In the toy demo, we use a small fixture corpus (3 mock 'papers' as
    Python dicts) to demonstrate the structured-extraction pattern.
    """

    # Toy fixture: stand-in for a RAG corpus of NDM-relevant papers.
    # Priors are deliberately wide so the closed loop has work to do —
    # the Hypothesis Agent must narrow the parameter space across iterations.
    FIXTURE_CORPUS = [
        {
            "title": "Network diffusion of α-synuclein in primate cortex (toy)",
            "extracted_priors": {
                "diffusion_rate": {"min": 0.005, "max": 0.20, "reported": 0.045},
                "seed_region_candidates": [0, 1, 2, 3, 4],
                "decay_rate": {"min": 0.0001, "max": 0.02, "reported": 0.002},
            },
        },
        {
            "title": "Gene-weighted vulnerability in marmoset PD models (toy)",
            "extracted_priors": {
                "gene_weight": {"min": 0.0, "max": 4.0, "reported": 1.5},
                "seed_amplitude": {"min": 0.2, "max": 3.0, "reported": 1.0},
            },
        },
        {
            "title": "Bayesian regularization in network diffusion (toy)",
            "extracted_priors": {
                "l2_penalty": {"min": 0.0001, "max": 0.5, "reported": 0.01},
            },
        },
    ]

    def extract_priors(self) -> Dict[str, Any]:
        """Aggregate priors across the corpus."""
        priors: Dict[str, Any] = {}
        for paper in self.FIXTURE_CORPUS:
            for param, values in paper["extracted_priors"].items():
                if param not in priors:
                    priors[param] = values
                else:
                    # Merge — take wider range if conflicting
                    if isinstance(values, dict) and "min" in values:
                        priors[param]["min"] = min(priors[param]["min"], values["min"])
                        priors[param]["max"] = max(priors[param]["max"], values["max"])

        return {
            "priors": priors,
            "n_papers": len(self.FIXTURE_CORPUS),
            "sources": [p["title"] for p in self.FIXTURE_CORPUS],
        }


# =====================================================================
# Agent 2 — Hypothesis Agent
# =====================================================================

class HypothesisAgent:
    """Generates candidate NDM configurations under literature priors.

    In the real system, this uses an LLM (Claude/GPT-4) with structured
    output to propose configs grounded in the literature priors AND the
    feedback from prior loop iterations.

    In the toy demo, we use a deterministic rule-based proposer that
    samples within prior ranges, biased by what worked in past iterations.
    The architecture is identical to the LLM version — only the
    proposal mechanism differs.
    """

    def __init__(self, n_per_iteration: int = 5):
        self.n_per_iteration = n_per_iteration
        self.history: List[Verdict] = []  # learns from past verdicts

    def propose(
        self,
        priors: Dict[str, Any],
        iteration: int,
        feedback: Optional[List[Verdict]] = None,
    ) -> List[Hypothesis]:
        """Propose `n_per_iteration` hypotheses for this iteration."""
        if feedback:
            self.history.extend(feedback)

        hypotheses = []
        rng = np.random.RandomState(iteration * 1000 + 7)

        # Get best config from history (if any) to bias around
        best_config = self._best_config_so_far()

        # Categorical learning: which seed regions have produced good R²?
        good_seeds = self._top_seed_regions(top_n=2)

        for i in range(self.n_per_iteration):
            if best_config is None or iteration == 0:
                # First iteration: sample uniformly from priors (broad exploration)
                config = self._sample_from_priors(priors, rng)
                rationale = "Initial broad exploration: uniform within literature priors."
            else:
                # Mixed strategy: explore vs exploit
                if rng.random() < 0.7 and good_seeds:
                    # Exploit: perturb around best config, but vary seed across top performers
                    config = self._perturb_around_best(
                        best_config, rng,
                        scale=0.3 / (iteration + 1),
                        seed_choices=good_seeds,
                    )
                    rationale = (f"Refinement: perturbing around best (R²={self._best_r2():.3f}), "
                                 f"sampling from top-performing seed regions {good_seeds}.")
                else:
                    # Explore: still sample broadly, but always from a top-performing seed
                    config = self._sample_from_priors(priors, rng, seed_override=good_seeds[0] if good_seeds else None)
                    rationale = "Continued exploration with seed region constrained to top performers."

            hyp = Hypothesis(
                id=f"hyp_iter{iteration}_n{i}",
                config=config,
                rationale=rationale,
                priors=priors,
                iteration=iteration,
            )
            hypotheses.append(hyp)
        return hypotheses

    def _sample_from_priors(self, priors: Dict[str, Any], rng, seed_override=None) -> NDMConfig:
        """Sample one config uniformly within prior ranges."""
        p = priors["priors"]
        sr = seed_override if seed_override is not None else int(rng.choice(p["seed_region_candidates"]))
        return NDMConfig(
            diffusion_rate=rng.uniform(p["diffusion_rate"]["min"], p["diffusion_rate"]["max"]),
            gene_weight=rng.uniform(p["gene_weight"]["min"], p["gene_weight"]["max"]),
            seed_region=sr,
            seed_amplitude=rng.uniform(p["seed_amplitude"]["min"], p["seed_amplitude"]["max"]),
            decay_rate=rng.uniform(p["decay_rate"]["min"], p["decay_rate"]["max"]),
            l2_penalty=rng.uniform(p["l2_penalty"]["min"], p["l2_penalty"]["max"]),
            n_timesteps=12,
            random_seed=int(rng.randint(0, 10000)),
        )

    def _perturb_around_best(self, base: NDMConfig, rng, scale: float = 0.3, seed_choices=None) -> NDMConfig:
        """Generate a new config by perturbing the best-so-far."""
        sr = base.seed_region
        if seed_choices is not None and len(seed_choices) > 1:
            sr = int(rng.choice(seed_choices))
        return NDMConfig(
            diffusion_rate=max(0.001, base.diffusion_rate * (1 + rng.normal(0, scale))),
            gene_weight=max(0.0, base.gene_weight * (1 + rng.normal(0, scale))),
            seed_region=sr,
            seed_amplitude=max(0.1, base.seed_amplitude * (1 + rng.normal(0, scale))),
            decay_rate=max(0.0001, base.decay_rate * (1 + rng.normal(0, scale))),
            l2_penalty=max(0.0001, base.l2_penalty * (1 + rng.normal(0, scale))),
            n_timesteps=12,
            random_seed=int(rng.randint(0, 10000)),
        )

    def _best_config_so_far(self) -> Optional[NDMConfig]:
        """Return the config with the highest R² seen so far."""
        if not self.history:
            return None
        best = max(self.history, key=lambda v: v.r_squared)
        return self._cached_configs.get(best.hypothesis_id)

    def _best_r2(self) -> float:
        return max(v.r_squared for v in self.history) if self.history else 0.0

    def _top_seed_regions(self, top_n: int = 2) -> List[int]:
        """Return seed regions that have produced the highest R²s historically."""
        if not self.history:
            return []
        # Group verdicts by seed_region (look up via cached configs)
        seed_scores: Dict[int, float] = {}
        for v in self.history:
            cfg = self._cached_configs.get(v.hypothesis_id)
            if cfg is None:
                continue
            sr = cfg.seed_region
            if sr not in seed_scores or v.r_squared > seed_scores[sr]:
                seed_scores[sr] = v.r_squared
        top = sorted(seed_scores.items(), key=lambda x: x[1], reverse=True)
        return [sr for sr, _ in top[:top_n]]

    # Simple in-agent cache mapping hypothesis_id -> NDMConfig
    _cached_configs: Dict[str, NDMConfig] = {}

    def cache_configs(self, hypotheses: List[Hypothesis]):
        for h in hypotheses:
            self._cached_configs[h.id] = h.config


# =====================================================================
# Agent 3 — Experiment Agent
# =====================================================================

class ExperimentAgent:
    """Runs simulations for each hypothesis.

    In the real system, this submits Slurm array jobs to DigitalBrain HPC
    and tracks them via MLflow. In the toy demo, we run simulations
    inline (still single-process, but with provenance tracking that
    mirrors the production logging schema).
    """

    def __init__(self, brain: Dict[str, np.ndarray]):
        self.brain = brain
        self.run_log: List[Dict[str, Any]] = []

    def run(self, hypotheses: List[Hypothesis]) -> List[ExperimentResult]:
        results = []
        for hyp in hypotheses:
            t0 = time.time()
            traj = simulate_ndm(hyp.config, self.brain)
            elapsed = time.time() - t0

            result = ExperimentResult(
                hypothesis_id=hyp.id,
                trajectories=traj,
                runtime_seconds=elapsed,
                timestamp=datetime.utcnow().isoformat() + "Z",
                config_signature=hyp.config.signature(),
            )
            results.append(result)

            # MLflow-style provenance log
            self.run_log.append({
                "hypothesis_id": hyp.id,
                "config": hyp.config.to_dict(),
                "config_signature": hyp.config.signature(),
                "runtime_seconds": elapsed,
                "timestamp": result.timestamp,
                "trajectory_shape": list(traj.shape),
                "trajectory_summary": {
                    "max_pathology": float(traj.max()),
                    "final_total_pathology": float(traj[-1].sum()),
                },
            })
        return results


# =====================================================================
# Agent 4 — Evaluation Agent
# =====================================================================

class EvaluationAgent:
    """Scores experiment results against ground-truth trajectories.

    Uses bootstrap resampling for confidence intervals, in line with the
    real eNDM evaluation framework.
    """

    def __init__(
        self,
        ground_truth: np.ndarray,
        n_bootstrap: int = 200,
        r2_threshold: float = 0.7,
    ):
        self.ground_truth = ground_truth
        self.n_bootstrap = n_bootstrap
        self.r2_threshold = r2_threshold

    def evaluate(self, results: List[ExperimentResult]) -> List[Verdict]:
        verdicts = []
        for res in results:
            r2, ci_low, ci_high = self._bootstrap_r2(res.trajectories)
            rmse = float(np.sqrt(((res.trajectories - self.ground_truth) ** 2).mean()))
            passed = r2 >= self.r2_threshold

            notes = (
                f"R²={r2:.3f} [95% CI: {ci_low:.3f}, {ci_high:.3f}], "
                f"RMSE={rmse:.4f}, threshold={self.r2_threshold}, "
                f"{'PASS' if passed else 'FAIL'}"
            )

            verdicts.append(Verdict(
                hypothesis_id=res.hypothesis_id,
                r_squared=r2,
                r_squared_ci_low=ci_low,
                r_squared_ci_high=ci_high,
                rmse=rmse,
                pass_threshold=passed,
                notes=notes,
            ))
        return verdicts

    def _bootstrap_r2(self, predicted: np.ndarray):
        """Bootstrap-resampled R² with 95% CI."""
        truth_flat = self.ground_truth.flatten()
        pred_flat = predicted.flatten()
        n = len(truth_flat)
        rng = np.random.RandomState(0)

        r2s = []
        for _ in range(self.n_bootstrap):
            idx = rng.randint(0, n, size=n)
            t = truth_flat[idx]
            p = pred_flat[idx]
            ss_res = ((t - p) ** 2).sum()
            ss_tot = ((t - t.mean()) ** 2).sum()
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            r2s.append(r2)
        r2s = np.array(r2s)
        return float(r2s.mean()), float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))


# =====================================================================
# Agent 5 — Synthesis Agent
# =====================================================================

class SynthesisAgent:
    """Aggregates verdicts, ranks hypotheses, generates the next prompt.

    In the real system, this uses an LLM to write human-readable
    research reports. In the toy demo, it produces structured
    summaries that mirror what the LLM would generate.
    """

    def synthesize(
        self,
        iteration: int,
        hypotheses: List[Hypothesis],
        verdicts: List[Verdict],
    ) -> Dict[str, Any]:
        # Match verdicts to hypotheses
        verdict_by_id = {v.hypothesis_id: v for v in verdicts}

        ranked = sorted(verdicts, key=lambda v: v.r_squared, reverse=True)

        n_passed = sum(1 for v in verdicts if v.pass_threshold)
        best = ranked[0] if ranked else None

        report = {
            "iteration": iteration,
            "n_hypotheses_tested": len(hypotheses),
            "n_passed_threshold": n_passed,
            "best_hypothesis_id": best.hypothesis_id if best else None,
            "best_r_squared": best.r_squared if best else None,
            "best_r_squared_ci": (
                [best.r_squared_ci_low, best.r_squared_ci_high] if best else None
            ),
            "ranking": [
                {"id": v.hypothesis_id, "r2": v.r_squared, "passed": v.pass_threshold}
                for v in ranked
            ],
            "narrative": self._narrative(iteration, ranked, n_passed),
            "next_iteration_guidance": self._next_guidance(ranked, iteration),
        }
        return report

    def _narrative(self, iteration: int, ranked: List[Verdict], n_passed: int) -> str:
        if not ranked:
            return f"Iteration {iteration}: no verdicts produced."
        best = ranked[0]
        return (
            f"Iteration {iteration}: tested {len(ranked)} hypotheses, "
            f"{n_passed} passed the R² >= 0.7 threshold. "
            f"Best hypothesis ({best.hypothesis_id}) achieved R² = {best.r_squared:.3f} "
            f"[95% CI: {best.r_squared_ci_low:.3f}, {best.r_squared_ci_high:.3f}], "
            f"RMSE = {best.rmse:.4f}."
        )

    def _next_guidance(self, ranked: List[Verdict], iteration: int) -> str:
        if not ranked:
            return "No prior results — start with broad parameter sweep."
        best = ranked[0]
        if best.r_squared > 0.85:
            return ("Strong fit achieved. Next iteration: tighten around current best, "
                    "explore robustness to perturbation.")
        elif best.r_squared > 0.5:
            return ("Moderate fit. Next iteration: refine perturbations around top-3 configs, "
                    "consider expanding gene_weight and diffusion_rate ranges.")
        else:
            return ("Weak fit. Next iteration: revisit literature priors, "
                    "consider whether seed_region assumption is correct.")
