# When does an episodic memory help a simulated robot?

[Experiment ledger](EXPERIMENT_LOG.md) · [Archived metrics](results/) · [Architecture and plots](README.md)

The central question is whether history improves executed behavior when observations or the world change. We distinguish information that a linear probe can decode, information that influences the policy, and improvements in completed tasks.

## Evaluation protocol

Success rate is the mean of the task-level success fractions. Equal episode counts make it equivalent to total wins divided by total starts here. We count environment completions, including failures that time out. The archived training summaries identify seed 3072. The final SG-VEM run used 2,500 steps, batch size 128, a local window of 6, up to 8 prefix positions and memory dropout 0.20.

The recovered Round 4 notebook trained on 40 demonstrations per task. The next 5 demonstrations also supplied the closed-loop starting states (indices 40–44). These starts were used in development. Reusing them for design decisions limits generalization claims. The run reused the three baseline checkpoints. A full fresh training run is a separate replication.

## Rounds 1 and 2 · More context did not consistently help

| Policy | [R1 wins](results/r1/pomdp_mujoco_closedloop.json) | [R2 wins](results/r2/pomdp_mujoco_closedloop.json) |
|---|---:|---:|
| Markov | 6/20 | 22/50 |
| Residual skip | 8/20 | 11/50 |
| Temporal Transformer | 5/20 | 12/50 |
| Hybrid | 8/20 | 21/50 |

The pilot gave two memory policies a two-win lead. The next round removed the explicit absolute clock in the run configuration, increased training from 1,200 to 2,500 steps and evaluated more starts. Markov finished one win ahead of Hybrid. Because several factors changed, this comparison cannot isolate the effect of clock removal. The legacy R2 checkpoint configuration alone does not record the environment switch.

### Round 2.5 · Readout versus dependence

In the [episode-disjoint diagnostic](results/r2/diag_r2_zero_training_v2.json), Hybrid progress MAE fell from 0.0733 on the current latent to 0.0667 on the contextual state. Gripper-command accuracy rose from 95.64% to 98.75%. A probe can recover information even when the policy uses it poorly.

On tasks 1, 4, 6 and 9, Hybrid succeeded in 9/20 full runs, 8/20 with a blank prefix and 0/20 at zero memory scale. Same-task and cross-task shuffles reached 11/20 and 12/20. Removing all memory differs from blanking only the older prefix. The shuffle results weaken a claim that the correct older episode was necessary. They motivated separating the actor and local pathway from prefix retrieval.

## Round 3 · A gate can stay closed

The [controlled ladder](results/r3/pomdp_mujoco_closedloop.json) gave Markov 19/50, local 16/50, local plus prefix 17/50 and SG-VEM 17/50. [Filtered writes](results/r3/pomdp_mujoco_closedloop_surp_filter.json) also achieved 17/50. The [memory-off comparison](results/r3/r3_gate_zero_closedloop.json) covered only the four diagnostic tasks. It was copied into the Round 4 bundle and cannot evaluate the new checkpoint.

| Validation prefix gate | Matched history | Corrupted history |
|---|---:|---:|
| [R3 normal surprise](results/r3/train_summary_sg_vem_hybrid.json) | 0.0034 | 0.0035 |
| R3 injected high surprise | 0.0014 | 0.0014 |
| [R4 normal surprise](results/train_summary_sg_vem_hybrid.json) | 0.6843 | 0.4943 |
| R4 injected high surprise | 0.0264 | 0.0209 |

R3 nearly shut off both good and bad prefixes. This makes its closed-loop results a weak test of useful retrieval.

## Round 4 · Gate response recovered, task gains were concentrated

Training used an 800-step warmup and weighted binary cross-entropy on matched and corrupted histories under normal and injected surprise. The predictor was trained jointly. The gate used its stop-gradient prediction residual. The higher matched-history gate confirms the intended response in the controlled probe. The corrupted-history value of 0.4943 under normal surprise leaves substantial room for incorrect retrieval.

**Clean starts.** [Uniform writes](results/pomdp_mujoco_closedloop.json) solved 16/50 and [filtered writes](results/pomdp_mujoco_closedloop_surp_filter.json) solved 20/50 on the same weights. Task 9 moved from 2 to 5 wins and task 4 from 0 to 1. All other task totals stayed unchanged. Three of four net wins came from one task. Markov reached 19/50 with substantially lower isolated latency.

**Telemetry.** Mean relative surprise was 0.0972 for successful and 0.1307 for failed trajectories in the [uniform run](results/r3_surprise_statistics.json). These are step-weighted observations and longer episodes contribute more. In the [filtered run](results/r3_memory_admission_surp_filter.json), mean quarantine rates were 0.65% and 6.09%. Failures may themselves create surprising observations. These associations cannot establish causality.

**[Dynamic trials](results/dynamic_pomdp/dynamic_pomdp_results.json).** The dynamic policies used uniform writes. During the camera blackout on ticks [60, 80), a detector of dark frames allowed a predicted latent to replace the observation when available. This improved SG-VEM from 15/50 to 19/50. Detection and substitution were evaluated together. A frozen-last-latent control would test how much the predictor adds.

At tick 80 the slip scenario returned displaced free objects to their starting pose or nudged a nearby object if none had moved sufficiently. The resulting disturbance depends on what the policy already moved. With usable cameras, a prediction and enough history, surprise above 0.24 could reset the entire memory buffer. Both SG-VEM variants solved 3/50, versus Markov at 6/50. Equal totals do not imply identical episode outcomes. Resetting history alone did not improve the aggregate.

## Limits and next experiment

No independent blind split, multi-seed interval or real-robot trial is claimed. Test the same starts across seeds, retain episode-level paired outcomes, and compare prediction against frame hold under several blackout durations. For physical perturbations, log which objects moved and evaluate detection, re-localization and recovery separately.

## Source provenance

This release packages the Round 1–4 source code, pinned upstream modules, archived JSON telemetry, and CPU unit tests (including strict monotonicity, zero-init stop-gradient isolation, causality, anti-stall/quarantine buffer, and odd-symmetry locus-projection checks). `EXPERIMENT_LOG.md` is generated directly from the archived JSON files by `scripts/evidence.py` and cross-checked against the workstation log. Absolute checkpoint paths were normalized, and historical `r3`-prefixed filenames at the `results/` root follow the original evaluator. The pinned `SADL` and `LIBERO` revisions make the environment deterministic and may differ from earlier floating setups.
