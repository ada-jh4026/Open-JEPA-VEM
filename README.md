# Open-JEPA-VEM

**SG-VEM · Surprise-Gated Visual-Proprioceptive Episodic Memory for Latent World Models**

Carlos Hu · LIBERO-10 · PyTorch · MIT

[Results](#results) · [Architecture](#how-it-works) · [Reproduction](#reproduce) · [Checkpoints (HF)](https://huggingface.co/Carlosssmart/Open-JEPA-VEM) · [Colab](notebooks/Colab_R4_SGVEM_Reproduce.ipynb) · [Experiment log](EXPERIMENTS.md)

## When should a world model trust its memory?

Imagine a robot reaching for a mug. If the cameras go dark, the last few observations may still tell the robot where to reach. If the mug slips, the same observations can lead the gripper to an empty spot. Both events can surprise a predictor. Do they call for the same response?

We tested both events in simulation across 100 held-out LIBERO-10 episodes per condition (50 development starts `40–44` and 50 strictly held-out blind starts `45–49`). **During a 20-tick camera blackout, replacing missing observations with JEPA-predicted latents raised success from 30% to 38% on the development split and replicated identically from 32% to 40% on the blind split (39% vs. 25% Markov across 100 episodes). After objects moved at tick 80, resetting memory reached 6% (dev) and 12% (blind), tying Markov at 9% overall.** All interventions reused the same `sg_vem_hybrid.pt` weights.

![Task 9 during a camera blackout, with policies shown side by side](assets/gifs/occlusion_blackout.gif)

*LIBERO-10 task 9. Both cameras go dark for 20 simulation ticks. The bridge policy uses the JEPA prediction when both views are dark and a prediction is available.*

## Results

**Evaluation status · Development (`40–44`) + Strictly Held-Out Blind (`45–49`) complete.** Every Round 4 condition was evaluated on 10 LIBERO-10 tasks × 5 development starts (`40–44`, also used for validation) and replicated on 10 tasks × 5 strictly untouched blind starts (`45–49`), totaling **100 held-out episodes per cell**. Values below show `Dev / Blind` (`100-ep pooled`).

| Round 4 policy | Clean (`Dev / Blind / 100-ep`) | Blackout (`Dev / Blind / 100-ep`) | Slip/reset (`Dev / Blind / 100-ep`) | ms/replan |
|---|---:|---:|---:|---:|
| Markov | 38% / 34% (**36%**) | 28% / 22% (**25%**) | 12% / 6% (**9%**) | **4.383** |
| Local visual-proprioceptive history | 32% / 36% (**34%**) | 28% / 24% (**26%**) | 2% / 4% (**3%**) | 8.776 |
| Local history + prefix (ungated) | 34% / 30% (**32%**) | 20% / 34% (**27%**) | 8% / 10% (**9%**) | 11.778 |
| SG-VEM, uniform writes | 32% / **44%** (**38%**) | 30% / 32% (**31%**) | 6% / 10% (**8%**) | 16.009 |
| SG-VEM + write filter | **40%** / 40% (**40%**) | — | — | — |
| SG-VEM + prediction bridge | — | **38%** / **40%** (**39%**) | — | — |
| SG-VEM + buffer reset | — | — | 6% / **12%** (**9%**) | — |

Dashes indicate unmeasured combinations. Latency measures isolated single-process A100 inference for the base policies. Dynamic runs use uniform writes; each intervention uses the identical `sg_vem_hybrid.pt` checkpoint.

Dev JSONs: [Clean](results/pomdp_mujoco_closedloop.json) · [Filtered](results/pomdp_mujoco_closedloop_surp_filter.json) · [Dynamic](results/dynamic_pomdp/dynamic_pomdp_results.json) · [Latency](results/r3_isolated_latency.json)  
Blind (`45–49`) JSONs: [Clean](results/blind_demo45_49/blind45_49_clean_closedloop.json) · [Filtered](results/blind_demo45_49/blind45_49_clean_surp_filter.json) · [Dynamic](results/blind_demo45_49/blind45_49_dynamic_results.json)

![Development vs. strictly held-out blind split replication across Clean, Camera Blackout, and Object Slip/Reset](assets/figures/fig5_dev_vs_blind_replication.png)

*Paired replication across starts `40–44` (blue, 50 eps) and strictly untouched blind starts `45–49` (green, 50 eps), with 100-episode combined means (orange diamonds). Under camera blackout, the JEPA prediction bridge delivers an identical `+8 pp` gain over base SG-VEM on both splits (`30%→38%` dev, `32%→40%` blind; `39%` vs. `25%` Markov pooled).*

![Success rates under clean observations, camera blackout and object displacement](assets/figures/fig4_dynamic_pomdp_stress_tests.png)

*Development-split (`40–44`) side-by-side summary across all three protocols.*

### Where did the clean improvement come from?

Across 100 held-out clean episodes, ungated long-term prefix (`32%`) consistently trailed Markov (`36%`), whereas surprise-gated SG-VEM finished ahead under both uniform writes (`38%`) and filtered writes (`40%`). However, two caveats remain important:

- **Split-dependent filter effect:** Write filtering helped on dev (`32%→40%`, +3 wins on task 9 and +1 on task 4), but on the blind split uniform writes reached `44%` (22/50) while filtered writes stayed at `40%` (20/50, −1 each on tasks 3 and 9). Filtering stabilized performance at `40%` across both splits rather than strictly dominating uniform writes everywhere.
- **Task concentration:** Task 9 (mug in microwave + close door) still accounts for most of the net clean advantage over Markov (`7/10` uniform and `9/10` filtered vs. `1/10` Markov across `40–49`). Markov also remains ~3.6× faster per replan.

![Clean task 9 comparison](assets/gifs/clean.gif)

*Example clean rollout on task 9 (`40–44` development split).*

### What happened when objects moved?

At tick 80, the simulator restores displaced objects to their starting poses or nudges a nearby object if none moved far enough. The reset policy can clear its whole buffer when cameras are usable and surprise exceeds `0.24`. On dev (`40–44`), both SG-VEM runs finished at `3/50 (6%)` vs. `6/50 (12%)` for Markov; on the blind split (`45–49`), the order flipped to `6/50 (12%)` for `sg_vem_surp_reset` and `5/50 (10%)` for base SG-VEM vs. `3/50 (6%)` for Markov. Pooled across 100 episodes, Markov (`9%`), ungated prefix (`9%`), and `sg_vem_surp_reset` (`9%`) are tied — confirming that pure offline imitation policies lack mid-grasp recovery behavior regardless of memory resets.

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
