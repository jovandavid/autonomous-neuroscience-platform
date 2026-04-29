# Five-Agent Closed-Loop Demo (Toy Version)

A working proof-of-concept implementation of the autonomous neuroscience
discovery platform proposed in the Google.org Impact Challenge: AI for Science
application by the OIST Neural Computation Unit (Project Lead:
Jovan David Rebolledo-Mendez; Co-PI: Prof. Kenji Doya).

## What this demonstrates

The proposed grant builds an autonomous AI platform where five specialized
agents close the scientific loop: literature → hypothesis → HPC simulation →
evaluation → synthesis → next iteration. This repository contains a
self-contained demonstration that the architecture works end-to-end on a
laptop, using a synthetic Network Diffusion Model (NDM) in place of the real
eNDM that would run on the Brain/MINDS DigitalBrain HPC cluster.

**The synthetic NDM is the only stand-in.** All five agents are real, with
the same input/output contracts they would have in production. Swapping the
toy NDM for the real eNDM is a one-file replacement.

## Architecture

```
  Literature Agent  ──▶  Hypothesis Agent  ──▶  Experiment Agent
                              ▲                         │
                              │                         ▼
                       Synthesis Agent  ◀──  Evaluation Agent
                              │
                              └──▶  next iteration
```

| Agent | Role | Real-system implementation | Toy implementation |
|---|---|---|---|
| Literature | Extract parameter priors from neuroscience papers | RAG over PubMed corpus | Fixture corpus of 3 mock papers |
| Hypothesis | Propose candidate model configurations | LLM (Claude/GPT-4) with structured output and biophysical constraints | Rule-based proposer with explore/exploit + categorical learning |
| Experiment | Run simulations | Slurm array jobs on DigitalBrain HPC, MLflow provenance | Inline simulation, JSON provenance log |
| Evaluation | Score against held-out data | Bootstrap CI, multiple-comparisons correction | Bootstrap CI on synthetic ground truth |
| Synthesis | Produce report and next-iteration guidance | LLM-generated narrative reports | Structured summary with explicit guidance rules |

## Quick start

```bash
cd toy_loop

# Run the closed loop with default settings (5 iterations, 8 hypotheses each)
python run_closed_loop.py

# More iterations to see further convergence
python run_closed_loop.py --iterations 10 --per-iter 8

# Verbose mode shows each agent's detailed output
python run_closed_loop.py --iterations 5 --verbose

# Run the test suite (no external dependencies required)
python test_agents.py
```

## Sample output

A typical 5-iteration run produces this learning curve:

```
Best R² per iteration:
  Iteration 1: R² = 0.400  ███████████████
  Iteration 2: R² = 0.650  ██████████████████████████
  Iteration 3: R² = 0.558  ██████████████████████
  Iteration 4: R² = 0.770  ██████████████████████████████
  Iteration 5: R² = 0.832  █████████████████████████████████

Overall best: iteration 5, R² = 0.832 (95% CI: [0.665, 0.926])
```

The loop autonomously discovers a configuration with R² > 0.83 against the
held-out ground-truth trajectories without ever seeing the true config —
exactly what the production system would do against held-out PET data.

## What runs where

| Component | Toy demo | Production |
|---|---|---|
| Hardware | Laptop CPU | Brain/MINDS DigitalBrain HPC (H100 NVL GPUs) |
| Simulation engine | Synthetic NDM (30 regions, mock connectome) | Real eNDM (50–100 ROIs, marmoset connectome, 237 Allen genes) |
| Validation data | Synthetic trajectories from a held-out config | Longitudinal PET from Brain/MINDS Kyoto cohort (4 marmosets) |
| Job orchestration | Inline Python | Slurm array jobs |
| Provenance | JSON logs (`run_artifacts/`) | MLflow tracking server |
| LLM in agents | Rule-based proposer (no API key) | Claude / GPT-4 with structured prompting |

## Files

- `synthetic_ndm.py` — The toy simulation engine. Defines `NDMConfig`,
  `simulate_ndm`, and ground-truth construction. Replaceable with the real
  eNDM in production.
- `agents.py` — The five agent classes. Each has clear input/output
  contracts. The Hypothesis and Synthesis agents are LLM-ready (rule-based
  in this demo for self-containment).
- `run_closed_loop.py` — The orchestrator. Runs N iterations of the full
  loop, writes provenance logs, prints a learning curve.
- `test_agents.py` — 10 unit and integration tests. All pass.

## Verification

The convergence test in `test_agents.py` (`test_full_loop_converges`)
asserts that across 5 iterations, the final iteration's best R² strictly
exceeds the first iteration's best R². This is the falsifiable acceptance
criterion: the loop must demonstrably learn.

## Cited in

This implementation supports the technical-feasibility (Q28) claim of the
Google.org Impact Challenge: AI for Science application:

> "A working five-agent closed-loop demo running on synthetic NDM has been
> implemented as proof of architectural soundness."

The actual platform replaces the synthetic NDM with the real eNDM, scales
the simulation to DigitalBrain HPC, integrates MLflow for production-grade
provenance, and substitutes Claude/GPT-4 for the rule-based agent components.

## License

Apache 2.0 (matching the open-source commitment in the application's Q13).
