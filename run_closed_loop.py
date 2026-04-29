"""
Closed-loop orchestrator: runs the five-agent loop for N iterations.

Usage:
    python run_closed_loop.py                # default 5 iterations
    python run_closed_loop.py --iterations 10  # custom number
    python run_closed_loop.py --verbose      # print each agent's output

The loop:
    1. Literature Agent extracts priors (once, at start)
    2. For each iteration:
        a. Hypothesis Agent proposes N configs (informed by past verdicts)
        b. Experiment Agent runs all configs through the NDM simulation
        c. Evaluation Agent scores each result against ground truth
        d. Synthesis Agent produces an iteration report
        e. Verdicts feed back into the next Hypothesis cycle
    3. Final report aggregates all iterations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from synthetic_ndm import make_synthetic_brain, make_ground_truth
from agents import (
    LiteratureAgent, HypothesisAgent, ExperimentAgent,
    EvaluationAgent, SynthesisAgent,
)


def run_loop(n_iterations: int = 5, n_per_iter: int = 5, verbose: bool = False):
    print("=" * 72)
    print("AUTONOMOUS NEUROSCIENCE DISCOVERY — FIVE-AGENT CLOSED LOOP DEMO")
    print("(Synthetic NDM, toy version)")
    print("=" * 72)

    # === Initialize the synthetic 'brain' and ground-truth trajectory ===
    brain = make_synthetic_brain(n_regions=30, seed=0)
    ground_truth = make_ground_truth(brain)
    print(f"\n[setup] Synthetic brain: {brain['connectome'].shape[0]} regions, "
          f"{int((brain['connectome'] > 0).sum() / 2)} edges")
    print(f"[setup] Ground-truth trajectories shape: {ground_truth.shape}")

    # === Instantiate the five agents ===
    lit_agent  = LiteratureAgent()
    hyp_agent  = HypothesisAgent(n_per_iteration=n_per_iter)
    exp_agent  = ExperimentAgent(brain)
    eval_agent = EvaluationAgent(ground_truth, n_bootstrap=100, r2_threshold=0.7)
    syn_agent  = SynthesisAgent()

    # === Literature Agent: extract priors once ===
    priors = lit_agent.extract_priors()
    print(f"\n[Literature] Extracted priors from {priors['n_papers']} fixture papers.")
    if verbose:
        print("  Sources:")
        for s in priors["sources"]:
            print(f"    - {s}")
        print("  Priors:")
        print(json.dumps(priors["priors"], indent=4, default=str))

    # === Run the closed loop ===
    all_reports = []
    last_verdicts = None

    for iteration in range(n_iterations):
        print("\n" + "-" * 72)
        print(f"ITERATION {iteration + 1} of {n_iterations}")
        print("-" * 72)

        # Hypothesis Agent: propose
        hypotheses = hyp_agent.propose(priors, iteration, feedback=last_verdicts)
        hyp_agent.cache_configs(hypotheses)
        print(f"[Hypothesis] Proposed {len(hypotheses)} hypotheses.")
        if verbose:
            for h in hypotheses:
                print(f"  - {h.id}: {h.config.signature()}")
                print(f"    Rationale: {h.rationale}")

        # Experiment Agent: run
        results = exp_agent.run(hypotheses)
        total_runtime = sum(r.runtime_seconds for r in results)
        print(f"[Experiment] Ran {len(results)} simulations in {total_runtime*1000:.1f} ms total.")

        # Evaluation Agent: score
        verdicts = eval_agent.evaluate(results)
        n_pass = sum(1 for v in verdicts if v.pass_threshold)
        print(f"[Evaluation] {n_pass}/{len(verdicts)} hypotheses passed R² >= 0.7 threshold.")
        if verbose:
            for v in sorted(verdicts, key=lambda x: x.r_squared, reverse=True):
                print(f"  - {v.hypothesis_id}: {v.notes}")

        # Synthesis Agent: report and guidance
        report = syn_agent.synthesize(iteration, hypotheses, verdicts)
        print(f"[Synthesis] {report['narrative']}")
        print(f"[Synthesis] Next-iteration guidance: {report['next_iteration_guidance']}")
        all_reports.append(report)

        # Feed verdicts back for the next iteration
        last_verdicts = verdicts

    # === Final summary ===
    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)

    best_per_iter = [(r["iteration"], r["best_r_squared"]) for r in all_reports]
    print("\nBest R² per iteration:")
    for it, r2 in best_per_iter:
        bar = "█" * int(max(0, r2) * 40)
        print(f"  Iteration {it+1}: R² = {r2:.3f}  {bar}")

    overall_best = max(all_reports, key=lambda r: r["best_r_squared"] or -1)
    print(f"\nOverall best: iteration {overall_best['iteration']+1}, "
          f"hypothesis {overall_best['best_hypothesis_id']}, "
          f"R² = {overall_best['best_r_squared']:.3f} "
          f"(95% CI: {overall_best['best_r_squared_ci']})")

    # === Write provenance log to disk ===
    out_dir = Path("./run_artifacts")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "run_log.json", "w") as f:
        json.dump(exp_agent.run_log, f, indent=2)
    with open(out_dir / "iteration_reports.json", "w") as f:
        json.dump(all_reports, f, indent=2, default=str)
    print(f"\nProvenance log written to {out_dir}/run_log.json")
    print(f"Iteration reports written to {out_dir}/iteration_reports.json")

    return all_reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=5,
                        help="Number of full closed-loop iterations to run")
    parser.add_argument("--per-iter", type=int, default=8,
                        help="Number of hypotheses to test per iteration")
    parser.add_argument("--verbose", action="store_true",
                        help="Print detailed agent output")
    args = parser.parse_args()

    run_loop(args.iterations, args.per_iter, args.verbose)
