# Open-JEPA-VEM

**SG-VEM · Surprise-Gated Visual-Proprioceptive Episodic Memory for Latent World Models**

Carlos Hu · LIBERO-10 · PyTorch · MIT

[Results](#results) · [Architecture](#how-it-works) · [Reproduction](#reproduce) · [Checkpoints (HF)](https://huggingface.co/Carlosssmart/Open-JEPA-VEM) · [Colab](notebooks/Colab_R4_SGVEM_Reproduce.ipynb) · [Experiment log](EXPERIMENTS.md)

## When should a world model trust its memory?

Imagine a robot reaching for a mug. If the cameras go dark, the last few observations may still tell the robot where to reach. If the mug slips, the same observations can lead the gripper to an empty spot. Both events can surprise a predictor. Do they call for the same response?

We tested both events in simulation. **During a camera blackout, replacing missing observations with predicted latents raised success from 30% to 38%. After objects moved, resetting memory left success at 6%.** These interventions used the same SG-VEM weights.

![Task 9 during a camera blackout, with policies shown side by side](assets/gifs/occlusion_blackout.gif)

*LIBERO-10 task 9. Both cameras go dark for 20 simulation ticks. The bridge policy uses the JEPA prediction when both views are dark and a prediction is available.*

## Results

**Evaluation status · Development results only.** The blind evaluation is in progress. Each Round 4 condition covers 10 tasks with 5 starts per task. Starts 40–44 were also used for validation. Each additional success changes the reported rate by 2 percentage points.

| Round 4 policy | Clean | Blackout | Slip/reset | ms/replan |
|---|---:|---:|---:|---:|
| Markov | 38% | 28% | **12%** | **4.383** |
| Local visual-proprioceptive history | 32% | 28% | 2% | 8.776 |
| Local history + prefix | 34% | 20% | 8% | 11.778 |
| SG-VEM, uniform writes | 32% | 30% | 6% | 16.009 |
| SG-VEM + write filter | **40%** | — | — | — |
| SG-VEM + prediction bridge | — | **38%** | — | — |
| SG-VEM + buffer reset | — | — | 6% | — |

Dashes indicate unmeasured combinations. Latency measures isolated model inference for the base policies. The dynamic runs use uniform writes. Each intervention is compared with the corresponding uniform-write SG-VEM run.

[Clean scores](results/pomdp_mujoco_closedloop.json) · [Filtered scores](results/pomdp_mujoco_closedloop_surp_filter.json) · [Dynamic scores](results/dynamic_pomdp/dynamic_pomdp_results.json) · [Latency](results/r3_isolated_latency.json)

![Success rates under clean observations, camera blackout and object displacement](assets/figures/fig4_dynamic_pomdp_stress_tests.png)

### Where did the clean improvement come from?

Filtering writes raised the total from 16 to 20 successes. Task 9 accounted for three extra wins (2/5 to 5/5), and task 4 accounted for one (0/5 to 1/5). The other eight task totals were unchanged. The filtered model finished just one episode ahead of Markov, which was also faster. A general advantage remains unproven.

![Clean task 9 comparison](assets/gifs/clean.gif)

*Example clean rollout. The filter comparison above comes from the two evaluation files.*

### What happened when objects moved?

At tick 80, the simulator restores displaced objects to their starting poses or nudges a nearby object if none moved far enough. The reset policy can clear its whole buffer when the cameras are usable and surprise exceeds the intervention threshold. Both SG-VEM runs finished at 3/50, compared with 6/50 for Markov.

![Task 9 with an object disturbance at tick 80](assets/gifs/object_slip_reset.gif)

![Surprise and local and prefix gates during one task 9 slip episode](assets/figures/fig3_live_perturbation_timeline.png)

*This trace follows the base SG-VEM policy. The horizontal line marks the reset policy’s threshold for reference. A physical intervention need not trigger a reset.*

## How it works

The encoder projects scene and wrist images with proprioception into a state $z_t$. A jointly trained, action-conditioned JEPA predictor estimates the next latent. The gate receives a detached residual $e_t = \mathrm{stop\_gradient}(z_t-\hat z_t)$. The forward objective trains the predictor. Memory losses cannot backpropagate through this residual.

The local causal pathway processes recent states. A separate pathway retrieves an older prefix. The episodic encoder excludes direct action tokens and the absolute clock. The actor still uses the previous action, and the predictor still conditions on actions.

For a valid prefix, with residual direction, prediction availability and context held fixed, the prefix gate is

$$g_{pre}=\sigma\left(b-\mathrm{softplus}(\beta)\max(0,\rho-\tau)\right),\qquad \rho=\|e_t\|/\max(\|z_t\|,\epsilon).$$

The slope with respect to surprise magnitude is zero below the threshold and negative above it. This conditional derivative does not constrain a trajectory where context and direction change together. Read gating, optional write filtering and latent substitution are distinct interventions.

### Did the gate learn to respond?

The validation probe changes the history and prediction error independently. The cells report mean prefix gate values. Higher values let more of the prefix through.

| Probe condition | [Round 3](results/r3/train_summary_sg_vem_hybrid.json) | [Round 4](results/train_summary_sg_vem_hybrid.json) |
|---|---:|---:|
| Matched history, normal surprise | 0.0034 | 0.6843 |
| Corrupted history, normal surprise | 0.0035 | 0.4943 |
| Matched history, injected high surprise | 0.0014 | 0.0264 |
| Corrupted history, injected high surprise | 0.0014 | 0.0209 |

Round 3 kept the gate almost closed. After warmup and weighted gate supervision in Round 4, high surprise strongly suppressed the prefix. With normal surprise, corrupted history still received a mean gate of 0.4943. The gate is more responsive to injected error than to history corruption alone.

![Historical memory-off comparisons and Round 4 gate probe](assets/figures/fig1_ablation_and_gate_matrix.png)

*Left: historical four-task diagnostics from Rounds 2.5 and 3. Right: Round 4 validation. The archived gate-off results were carried over from Round 3.*

![Surprise by episode outcome and memory admission rates](assets/figures/fig2_jepa_surprise_diagnostics.png)

*Left: [step-level surprise](results/r3_surprise_statistics.json) with uniform writes. Right: [admission rates](results/r3_memory_admission_surp_filter.json) with filtered writes. Longer episodes contribute more steps. These associations do not establish whether surprise caused failure.*

### How the experiments evolved

| Round | Question | Observation |
|---|---|---|
| [1](results/r1/pomdp_mujoco_closedloop.json) | Can history help? | Hybrid solved 8/20 and Markov 6/20. |
| [2](results/r2/pomdp_mujoco_closedloop.json) | Does the lead persist with more training and starts? | Hybrid solved 21/50 and Markov 22/50. |
| [2.5](results/r2/diag_r2_zero_training_v2.json) | Does the older prefix matter? | Hybrid solved 9/20 with full context and 8/20 with a blank prefix on four tasks. |
| [3](results/r3/pomdp_mujoco_closedloop.json) | Can a learned gate select history? | SG-VEM solved 17/50 with a nearly closed prefix gate. |
| [4](EXPERIMENTS.md) | What happens when perception or the world changes? | The prediction bridge helped under blackout. Buffer reset showed no aggregate gain after displacement. |

Training budgets, model variants and evaluation protocols changed across rounds. See the [experiment ledger](EXPERIMENT_LOG.md) for provenance.

## Reproduce

The Python import name remains `sg_vem_jepa`. Run from the repository root in a fresh Python environment. CPU checks and archived plots need no simulation, downloads of model weights or API keys.

```bash
python -m pip install -e '.[test,hub]'
pytest tests/
python -m sg_vem_jepa.plot_sgvem_figures --results results --out-dir assets/figures
```

For simulation use Linux or WSL with CUDA, EGL, Git and Bash. Install a compatible CUDA build of PyTorch first. Setup installs extras, prepares a private LIBERO/robosuite tree and downloads the LIBERO-10 demonstrations if missing. SigLIP assets are fetched at first use. Set DATA_DIR to reuse an existing dataset root containing libero_10/.

```bash
# Run the full fresh ladder and evaluate it
bash scripts/setup_env.sh && bash scripts/train_ablation.sh && WEIGHTS=runs/train bash scripts/eval_all.sh
```

To mirror the original reuse protocol, copy the three verified baseline files into an empty runs/train directory and set VARIANTS=sg_vem_hybrid for the training command. A fresh ladder can differ from historical weights. Evaluation writes to a new runs subdirectory. Set WORKERS to adjust parallelism. Archived figure generation combines historical and current runs.

## Checkpoints

Git tracks only SHA-256 checksums ([results/SHA256SUMS.txt](results/SHA256SUMS.txt)). The four verified checkpoints (~310 MB total) are published on [Hugging Face Hub (`Carlosssmart/Open-JEPA-VEM`)](https://huggingface.co/Carlosssmart/Open-JEPA-VEM) and mirrored on [GitHub Release `v0.1.0`](https://github.com/ada-jh4026/Open-JEPA-VEM/releases/tag/v0.1.0):

```bash
python scripts/download_weights.py --repo-id Carlosssmart/Open-JEPA-VEM
python scripts/check_cpu.py
bash scripts/setup_env.sh && bash scripts/eval_all.sh
```

| File downloaded by the script | Policy | SHA-256 prefix |
|---|---|---|
| v0_markov.pt | Current state | aa39cab6576c |
| local_visual_hybrid.pt | Local history | fc1278feb911 |
| local_prefix_hybrid.pt | Local and older history | 0d75ab03890d |
| sg_vem_hybrid.pt | Surprise-gated memory | 719defcd4d8f |

To publish, authenticate with `hf auth login`, run `python scripts/upload_weights_hf.py --repo-id "$HF_REPO" --dry-run`, then repeat without the dry-run flag. Use a dedicated Hub repository. Only the verified files, manifest and model card are uploaded.

## Credits and scope

MIT code, with upstream notices in [LICENSE](LICENSE). Adapted from [vanwayplus/open_solved_jepa at fe5a803](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a803) and [zju3dv/SADL](https://github.com/zju3dv/SADL). Thanks to [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and the [demonstration mirror](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets). Dataset and external model terms remain separate. This is a simulation study.
