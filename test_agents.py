"""
Minimal test suite for the five-agent closed loop.

Run with: python test_agents.py
(Tests use plain assert statements — no pytest dependency required.)

Tests each agent in isolation, plus one end-to-end smoke test.
"""
import numpy as np

from synthetic_ndm import NDMConfig, simulate_ndm, make_synthetic_brain, make_ground_truth
from agents import (
    LiteratureAgent, HypothesisAgent, ExperimentAgent,
    EvaluationAgent, SynthesisAgent,
    Hypothesis, ExperimentResult, Verdict,
)


# --------------------------------------------------------------------------
# Synthetic NDM tests
# --------------------------------------------------------------------------

def test_brain_construction():
    brain = make_synthetic_brain(n_regions=20, seed=0)
    assert brain["connectome"].shape == (20, 20)
    assert brain["gene_priors"].shape == (20,)
    # Connectome is symmetric
    assert np.allclose(brain["connectome"], brain["connectome"].T)
    # Gene priors are bounded
    assert (brain["gene_priors"] >= 0).all()
    assert (brain["gene_priors"] <= 1).all()


def test_ndm_simulation_shape():
    brain = make_synthetic_brain(n_regions=15)
    cfg = NDMConfig(n_timesteps=10)
    traj = simulate_ndm(cfg, brain)
    assert traj.shape == (10, 15)
    # Pathology starts at the seed region
    assert traj[0, cfg.seed_region] == cfg.seed_amplitude


def test_ndm_is_deterministic():
    brain = make_synthetic_brain(n_regions=10)
    cfg = NDMConfig(random_seed=123)
    traj1 = simulate_ndm(cfg, brain)
    traj2 = simulate_ndm(cfg, brain)
    assert np.allclose(traj1, traj2), "Same config should produce identical trajectories"


# --------------------------------------------------------------------------
# Agent unit tests
# --------------------------------------------------------------------------

def test_literature_agent_returns_priors():
    agent = LiteratureAgent()
    out = agent.extract_priors()
    assert "priors" in out
    assert "diffusion_rate" in out["priors"]
    assert "gene_weight" in out["priors"]
    assert out["n_papers"] >= 1


def test_hypothesis_agent_initial_proposal():
    lit = LiteratureAgent()
    hyp = HypothesisAgent(n_per_iteration=3)
    proposals = hyp.propose(lit.extract_priors(), iteration=0)
    assert len(proposals) == 3
    for p in proposals:
        assert isinstance(p, Hypothesis)
        assert isinstance(p.config, NDMConfig)
        assert p.iteration == 0


def test_hypothesis_agent_learns_from_feedback():
    """The Hypothesis Agent should bias toward configs similar to high-scoring past verdicts."""
    lit = LiteratureAgent()
    hyp = HypothesisAgent(n_per_iteration=3)

    # First iteration
    proposals_0 = hyp.propose(lit.extract_priors(), iteration=0)
    hyp.cache_configs(proposals_0)

    # Construct fake verdicts where one hypothesis was great, others were poor
    fake_verdicts = [
        Verdict(hypothesis_id=proposals_0[0].id, r_squared=0.95,
                r_squared_ci_low=0.9, r_squared_ci_high=0.99, rmse=0.01,
                pass_threshold=True, notes="great"),
        Verdict(hypothesis_id=proposals_0[1].id, r_squared=0.1,
                r_squared_ci_low=0.0, r_squared_ci_high=0.2, rmse=0.5,
                pass_threshold=False, notes="poor"),
        Verdict(hypothesis_id=proposals_0[2].id, r_squared=0.2,
                r_squared_ci_low=0.1, r_squared_ci_high=0.3, rmse=0.4,
                pass_threshold=False, notes="poor"),
    ]

    # Second iteration: should perturb around the winner
    proposals_1 = hyp.propose(lit.extract_priors(), iteration=1, feedback=fake_verdicts)
    best_config = proposals_0[0].config
    # At least one new proposal should resemble the winner in seed region
    assert any(p.config.seed_region == best_config.seed_region for p in proposals_1)


def test_experiment_agent_runs_simulations():
    brain = make_synthetic_brain(n_regions=10)
    exp = ExperimentAgent(brain)
    cfg = NDMConfig(n_timesteps=5)
    h = Hypothesis(id="test_h", config=cfg, rationale="test", priors={}, iteration=0)
    results = exp.run([h])
    assert len(results) == 1
    assert results[0].trajectories.shape == (5, 10)
    assert results[0].runtime_seconds > 0
    # Provenance log was written
    assert len(exp.run_log) == 1
    assert exp.run_log[0]["hypothesis_id"] == "test_h"


def test_evaluation_agent_scores_and_bootstraps():
    brain = make_synthetic_brain(n_regions=10)
    truth = make_ground_truth(brain)
    evaluator = EvaluationAgent(truth, n_bootstrap=50, r2_threshold=0.7)

    # Make a fake result that is identical to the truth — should score R² ≈ 1
    perfect = ExperimentResult(
        hypothesis_id="perfect",
        trajectories=truth.copy(),
        runtime_seconds=0.0,
        timestamp="now",
        config_signature="sig",
    )
    verdicts = evaluator.evaluate([perfect])
    assert len(verdicts) == 1
    assert verdicts[0].r_squared > 0.99
    assert verdicts[0].pass_threshold is True
    # CI should be tight near 1
    assert verdicts[0].r_squared_ci_low > 0.95


def test_synthesis_agent_produces_report():
    syn = SynthesisAgent()
    fake_h = [Hypothesis(id=f"h{i}", config=NDMConfig(), rationale="", priors={}, iteration=0)
              for i in range(3)]
    fake_v = [
        Verdict(hypothesis_id="h0", r_squared=0.9, r_squared_ci_low=0.85,
                r_squared_ci_high=0.95, rmse=0.1, pass_threshold=True, notes=""),
        Verdict(hypothesis_id="h1", r_squared=0.5, r_squared_ci_low=0.4,
                r_squared_ci_high=0.6, rmse=0.3, pass_threshold=False, notes=""),
        Verdict(hypothesis_id="h2", r_squared=0.3, r_squared_ci_low=0.2,
                r_squared_ci_high=0.4, rmse=0.5, pass_threshold=False, notes=""),
    ]
    report = syn.synthesize(0, fake_h, fake_v)
    assert report["best_hypothesis_id"] == "h0"
    assert report["best_r_squared"] == 0.9
    assert report["n_passed_threshold"] == 1
    assert "narrative" in report
    assert "next_iteration_guidance" in report


# --------------------------------------------------------------------------
# End-to-end smoke test
# --------------------------------------------------------------------------

def test_full_loop_converges():
    """Smoke test: 5 iterations of 5 hypotheses each must show R² improving."""
    brain = make_synthetic_brain(n_regions=20, seed=0)
    truth = make_ground_truth(brain)

    lit = LiteratureAgent()
    hyp = HypothesisAgent(n_per_iteration=5)
    exp = ExperimentAgent(brain)
    evaluator = EvaluationAgent(truth, n_bootstrap=50, r2_threshold=0.7)
    syn = SynthesisAgent()

    priors = lit.extract_priors()
    last_verdicts = None
    best_r2_per_iter = []

    for it in range(5):
        proposals = hyp.propose(priors, it, feedback=last_verdicts)
        hyp.cache_configs(proposals)
        results = exp.run(proposals)
        verdicts = evaluator.evaluate(results)
        report = syn.synthesize(it, proposals, verdicts)
        best_r2_per_iter.append(report["best_r_squared"])
        last_verdicts = verdicts

    # The final iteration must achieve a better best-R² than the first
    assert best_r2_per_iter[-1] > best_r2_per_iter[0], (
        f"Loop did not learn: best R² per iter = {best_r2_per_iter}"
    )


if __name__ == "__main__":
    # Run all tests if invoked directly
    import sys
    test_funcs = [name for name in dir() if name.startswith("test_")]
    failures = 0
    for name in test_funcs:
        try:
            globals()[name]()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failures += 1
        except Exception as e:
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
            failures += 1
    print(f"\n{len(test_funcs) - failures} / {len(test_funcs)} tests passed")
    sys.exit(1 if failures else 0)
