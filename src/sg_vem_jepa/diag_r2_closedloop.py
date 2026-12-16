"""Zero-Training Closed-Loop & Latent Probe Diagnostic Suite (Methodology-Audited v2).

Fixes all methodological confounders:
  1. Honest probe naming: `gripper_cmd_acc` (action dim 6), `prog_gt40_acc` (unified 0.40 threshold).
  2. Unconfounded 3-way prefix controls: `blank_prefix`, `same_task_shuffle` (time-range matched
     with real matching prev_act_prefix), and `cross_task_shuffle` (time-range matched with real prev_act).
  3. Exact clamped executed actions fed to JEPA ARPredictor (`||z_t - z_hat_t||`), aligned with training.
  4. Automated bit-for-bit equivalence assertion (`< 1e-5`) between diagnostic path and `act_direct_contextual`.
  5. Includes `v0_markov` apples-to-apples in the exact same closed-loop & JEPA residual table.
  Note: Runs on `demo_40..44` for exploratory mechanism diagnosis; `demo_45..49` remain strictly untouched
  for final confirmation of the next-stage architecture.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import shutil
import sys
from pathlib import Path
from typing import Any


os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import h5py
import numpy as np
import torch

from sg_vem_jepa.dataset import SigLIPEmbedder, discover_libero_hdf5s, extract_proprio_from_env_obs, extract_proprio_from_hdf5_obs
from sg_vem_jepa.dataset_pomdp import LiberoEpisodicDataset
from sg_vem_jepa.eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done
from sg_vem_jepa.eval_pomdp import load_pomdp_checkpoint
from sg_vem_jepa.temporal_memory import OnlineEpisodicMemoryBuffer


@torch.no_grad()
def verify_diagnostic_equivalence(ckpt_path: Path, device: torch.device) -> None:
    """Assert diagnostic step path (a_brain=1, a_actor=1, normal) matches act_direct_contextual (<1e-5)."""
    model, payload = load_pomdp_checkpoint(ckpt_path, device=device)
    cfg = payload["config"]
    buf_ref = OnlineEpisodicMemoryBuffer(int(cfg.get("num_prefix", 8)), int(cfg.get("window_frames", 6)))
    buf_diag = OnlineEpisodicMemoryBuffer(int(cfg.get("num_prefix", 8)), int(cfg.get("window_frames", 6)))

    torch.manual_seed(0)
    e = torch.randn(1, 768, device=device)
    max_diff = 0.0
    for k in range(15):
        av = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, device=device)
        wr = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, device=device)
        pr = torch.randn(1, 12, device=device)
        pa = torch.randn(1, 35, device=device) * 0.2

        act_ref, _, _, _ = model.act_direct_contextual(av, wr, pr, pa, e, memory_buffer=buf_ref, tick=k * 5)

        _, z_t = model.encode_single(av, wr, pr)
        z_t = z_t.float()
        buf_diag.push(z_t, pa, tick=k * 5)
        ctx = buf_diag.get_context(device=device)
        mem_delta = model.compute_belief_states(
            z_local=ctx["z_local"], prev_act_local=ctx["prev_act_local"], ticks_local=ctx["ticks_local"],
            z_prefix=ctx["z_prefix"], prev_act_prefix=ctx["prev_act_prefix"], ticks_prefix=ctx["ticks_prefix"],
            prefix_mask=ctx["prefix_mask"], e_siglip=e,
        )["mem_delta"][:, -1].float()
        s_brain = z_t + 1.0 * mem_delta
        s_actor = z_t + (1.0 if getattr(model, "actor_use_belief", True) else 0.0) * mem_delta
        m_t, _ = model.tangent_head(s_brain, e, detach_state=True)
        prev_emb = model.action_encoder(pa[:, None, :].float())[:, 0]
        act_diag = model.intent_actor.action_mean(s_actor.float(), m_t.float(), prev_emb.float()).view(1, 5, 7).clamp(-1.0, 1.0)
        max_diff = max(max_diff, float((act_ref - act_diag).abs().max().item()))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    assert max_diff < 1e-5, f"Diagnostic inference diverged from act_direct_contextual! max_diff={max_diff}"
    print(f"[PASS] Equivalence verified ({ckpt_path.name}): max_abs_diff = {max_diff:.2e} (< 1e-5)", flush=True)


@torch.no_grad()
def run_latent_probes(
    runs_dir: Path,
    data_root: str,
    siglip: SigLIPEmbedder,
    device: torch.device,
    demo_start: int = 40,
    val_demos: int = 5,
) -> dict[str, Any]:
    """Episode-disjoint ridge linear probes on held-out demo_40..44 (loads ONLY held-out demos -> low RAM)."""
    files = discover_libero_hdf5s(extra_data_root=data_root)["libero_10"]
    raw_val_eps: list[dict[str, Any]] = []
    instructions: list[str] = []
    for fpath in files:
        with h5py.File(fpath, "r") as hf:
            ins = str(json.loads(hf["data"].attrs["problem_info"])["language_instruction"]).strip()
            instructions.append(ins)
            keys = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            for dk in keys[demo_start : demo_start + val_demos]:
                grp = hf["data"][dk]
                actions = grp["actions"][:].astype(np.float32)
                L = len(actions)
                ticks = list(range(0, L, 5))
                raw_val_eps.append({
                    "instruction": ins,
                    "L": L,
                    "ticks": ticks,
                    "av": np.transpose(grp["obs/agentview_rgb"][ticks], (0, 3, 1, 2)).copy(),
                    "wr": np.transpose(grp["obs/eye_in_hand_rgb"][ticks], (0, 3, 1, 2)).copy(),
                    "pr_raw": extract_proprio_from_hdf5_obs(grp["obs"])[ticks],
                    "actions": actions,
                    "pa": np.stack([LiberoEpisodicDataset._prev_action_chunk(actions, ti, 5, 5) for ti in ticks], axis=0),
                })

    unique_ins = list(dict.fromkeys(instructions))
    emb_map = {ins: emb.unsqueeze(0).to(device) for ins, emb in zip(unique_ins, siglip.encode_texts(unique_ins))}

    def fit_eval_probe(X_tr, y_tr, X_te, y_te, binary: bool) -> float:
        m = X_tr.mean(0, keepdim=True)
        sd = X_tr.std(0, keepdim=True).clamp_min(1e-5)
        A = (X_tr - m) / sd
        B = (X_te - m) / sd
        y_m = y_tr.mean(0, keepdim=True)
        w = torch.linalg.solve(A.T @ A + 0.05 * len(A) * torch.eye(A.shape[1]), A.T @ (y_tr - y_m))
        pred = B @ w + y_m
        if binary:
            return float(((pred.squeeze(-1) > 0.5) == (y_te.squeeze(-1) > 0.5)).float().mean().item())
        return float((pred.squeeze(-1) - y_te.squeeze(-1)).abs().mean().item())

    probe_results: dict[str, Any] = {}
    for variant in ["v0_markov", "temporal_res_skip", "temporal_transformer", "temporal_hybrid"]:
        ckpt = runs_dir / f"{variant}.pt"
        if not ckpt.exists():
            continue
        model, payload = load_pomdp_checkpoint(ckpt, device=device)
        cfg = payload["config"]
        p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]
        num_pre, win_f = int(cfg.get("num_prefix", 8)), int(cfg.get("window_frames", 6))

        Z_tr, S_tr, prog_tr, p40_tr, gcmd_tr = [], [], [], [], []
        Z_te, S_te, prog_te, p40_te, gcmd_te = [], [], [], [], []

        for ei, ep in enumerate(raw_val_eps):
            L = ep["L"]
            ticks = ep["ticks"]
            pr_norm = ((ep["pr_raw"] - p_mean) / p_std).astype(np.float32)
            _, Z_ep = model.encode_single(
                torch.from_numpy(ep["av"]).to(device),
                torch.from_numpy(ep["wr"]).to(device),
                torch.from_numpy(pr_norm).to(device),
            )
            Z_ep = Z_ep.float()
            e_txt = emb_map[ep["instruction"]]
            buf = OnlineEpisodicMemoryBuffer(num_prefix=num_pre, local_window=win_f)
            is_test = (ei % val_demos) >= 3

            for ci, tk in enumerate(ticks):
                z_t = Z_ep[ci : ci + 1]
                pa_t = torch.from_numpy(ep["pa"][ci : ci + 1]).to(device)
                buf.push(z_t, pa_t, tick=tk)
                if model.memory_type == "none":
                    s_t = z_t
                else:
                    ctx = buf.get_context(device=device)
                    s_t = model.compute_belief_states(
                        z_local=ctx["z_local"], prev_act_local=ctx["prev_act_local"], ticks_local=ctx["ticks_local"],
                        z_prefix=ctx["z_prefix"], prev_act_prefix=ctx["prev_act_prefix"], ticks_prefix=ctx["ticks_prefix"],
                        prefix_mask=ctx["prefix_mask"], e_siglip=e_txt,
                    )["s_local"][:, -1]

                prog = float(tk) / float(max(1, L - 1))
                p40 = 1.0 if prog >= 0.40 else 0.0  # Unified 0.40 threshold (time-progress proxy)
                gcmd = 1.0 if float(ep["actions"][tk, 6]) > 0.0 else 0.0  # Gripper action command (not contact)

                if is_test:
                    Z_te.append(z_t.cpu()); S_te.append(s_t.cpu())
                    prog_te.append(prog); p40_te.append(p40); gcmd_te.append(gcmd)
                else:
                    Z_tr.append(z_t.cpu()); S_tr.append(s_t.cpu())
                    prog_tr.append(prog); p40_tr.append(p40); gcmd_tr.append(gcmd)

        Ztr, Str = torch.cat(Z_tr), torch.cat(S_tr)
        Zte, Ste = torch.cat(Z_te), torch.cat(S_te)
        ptr, pte = torch.tensor(prog_tr)[:, None], torch.tensor(prog_te)[:, None]
        p40tr, p40te = torch.tensor(p40_tr)[:, None], torch.tensor(p40_te)[:, None]
        gtr, gte = torch.tensor(gcmd_tr)[:, None], torch.tensor(gcmd_te)[:, None]

        probe_results[variant] = {
            "z_progress_mae": round(fit_eval_probe(Ztr, ptr, Zte, pte, False), 4),
            "s_progress_mae": round(fit_eval_probe(Str, ptr, Ste, pte, False), 4),
            "z_prog_gt40_acc": round(fit_eval_probe(Ztr, p40tr, Zte, p40te, True), 4),
            "s_prog_gt40_acc": round(fit_eval_probe(Str, p40tr, Ste, p40te, True), 4),
            "z_gripper_cmd_acc": round(fit_eval_probe(Ztr, gtr, Zte, gte, True), 4),
            "s_gripper_cmd_acc": round(fit_eval_probe(Str, gtr, Ste, gte, True), 4),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return probe_results


@torch.no_grad()
def _encode_demo_prefix_bank(
    hdf_path: str,
    demo_idx: int,
    model: Any,
    p_mean: np.ndarray,
    p_std: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode an entire demo at 5-tick stride into (Z_chunks [N, D], prev_act_chunks [N, 35])."""
    with h5py.File(hdf_path, "r") as hf:
        keys = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        grp = hf["data"][keys[demo_idx]]
        actions = grp["actions"][:].astype(np.float32)
        L = len(actions)
        ticks = list(range(0, L, 5))
        av = np.transpose(grp["obs/agentview_rgb"][ticks], (0, 3, 1, 2)).copy()
        wr = np.transpose(grp["obs/eye_in_hand_rgb"][ticks], (0, 3, 1, 2)).copy()
        pr = ((extract_proprio_from_hdf5_obs(grp["obs"])[ticks] - p_mean) / p_std).astype(np.float32)
        _, z_bank = model.encode_single(
            torch.from_numpy(av).to(device),
            torch.from_numpy(wr).to(device),
            torch.from_numpy(pr).to(device),
        )
        pa_bank = np.stack([LiberoEpisodicDataset._prev_action_chunk(actions, ti, 5, 5) for ti in ticks], axis=0)
    return z_bank.float().cpu(), torch.from_numpy(pa_bank).float()


def _replace_prefix_causally(
    ctx: dict[str, torch.Tensor],
    z_bank: torch.Tensor,
    pa_bank: torch.Tensor,
    device: torch.device,
    seed: int = 0,
) -> None:
    """Replace active prefix slots with causally time-range-matched, order-shuffled (z, prev_act) pairs."""
    p_mask = ctx["prefix_mask"][0].cpu().numpy()
    if not p_mask.any():
        return
    p_ticks = ctx["ticks_prefix"][0].cpu().numpy()
    valid_slots = [s for s, v in enumerate(p_mask) if v]
    max_tk = max(float(p_ticks[s]) for s in valid_slots)
    n_bank = len(z_bank)
    # Strictly causal upper bound <= current prefix max tick (never leaks future!)
    hi_ci = int(min(max(0, round(max_tk / 5.0)), n_bank - 1))
    rng = np.random.RandomState(seed)
    pool = np.arange(hi_ci + 1)
    if len(pool) >= len(valid_slots):
        chosen = rng.choice(pool, size=len(valid_slots), replace=False)
    else:
        chosen = rng.randint(0, len(pool), size=len(valid_slots))

    z_rep = ctx["z_prefix"].clone()
    pa_rep = ctx["prev_act_prefix"].clone()
    for slot, ci in zip(valid_slots, chosen):
        ci_int = int(ci)
        z_rep[0, slot] = z_bank[ci_int].to(device)
        pa_rep[0, slot] = pa_bank[ci_int].to(device)
    ctx["z_prefix"] = z_rep
    ctx["prev_act_prefix"] = pa_rep


@torch.no_grad()
def run_diagnostic_episode(
    env: Any,
    init_state: np.ndarray,
    model: Any,
    payload: dict[str, Any],
    e_siglip: torch.Tensor,
    device: torch.device,
    alpha_brain: float = 1.0,
    alpha_actor: float = 1.0,
    prefix_mode: str = "normal",
    same_task_bank: tuple[torch.Tensor, torch.Tensor] | None = None,
    cross_task_bank: tuple[torch.Tensor, torch.Tensor] | None = None,
    max_steps: int = 320,
    replan_every: int = 5,
    log_jepa_residual: bool = False,
) -> dict[str, Any]:
    cfg = payload["config"]
    p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]
    mem_buf = OnlineEpisodicMemoryBuffer(
        num_prefix=int(cfg.get("num_prefix", 8)),
        local_window=int(cfg.get("window_frames", 6)),
    )

    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(init_state)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    prev_chunk = np.zeros((1, 35), dtype=np.float32)
    executed_buffer: list[np.ndarray] = []
    # Exact clamped executed action history for JEPA forward-predictor surprise ||z_t - P(z_{<t}, a_{<t})||
    z_hist_pred: list[torch.Tensor] = []
    act_hist_pred: list[torch.Tensor] = []
    residuals: list[float] = []

    succeeded = False
    success_step = max_steps

    for step in range(max_steps):
        if step % replan_every == 0:
            av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
            wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
            pr_norm = ((extract_proprio_from_env_obs(obs) - p_mean) / p_std)[None]
            if executed_buffer:
                recent = np.stack(executed_buffer[-5:], axis=0)
                pc = np.zeros((5, 7), dtype=np.float32)
                pc[-len(recent) :] = recent
                prev_chunk = pc.reshape(1, 35)

            _, z_t = model.encode_single(
                torch.from_numpy(av).to(device),
                torch.from_numpy(wr).to(device),
                torch.from_numpy(pr_norm).to(device),
            )
            z_t = z_t.float()

            # JEPA Forward-Prediction Surprise using EXACT executed clamped actions (aligned with train!)
            if log_jepa_residual and len(z_hist_pred) >= 1:
                win = min(model.history_size, len(z_hist_pred))
                z_ctx = torch.cat(z_hist_pred[-win:], dim=0).unsqueeze(0)
                a_ctx = torch.cat(act_hist_pred[-win:], dim=0).unsqueeze(0)
                raw_pred = model.predictor(z_ctx, model.action_encoder(a_ctx))
                z_hat = model.pred_proj(raw_pred[:, -1]).float()
                residuals.append(float((z_t - z_hat).norm(dim=-1).item()))

            pa_tensor = torch.from_numpy(prev_chunk).to(device)
            mem_buf.push(z_t, pa_tensor, tick=step)

            if model.memory_type == "none" or (alpha_brain == 0.0 and alpha_actor == 0.0):
                mem_delta = torch.zeros_like(z_t)
            else:
                ctx = mem_buf.get_context(device=device)
                if prefix_mode == "blank_prefix":
                    ctx["z_prefix"] = torch.zeros_like(ctx["z_prefix"])
                    ctx["prev_act_prefix"] = torch.zeros_like(ctx["prev_act_prefix"])
                    ctx["prefix_mask"] = torch.zeros_like(ctx["prefix_mask"])
                elif prefix_mode == "same_task_shuffle" and same_task_bank is not None:
                    _replace_prefix_causally(ctx, same_task_bank[0], same_task_bank[1], device, seed=1009 + step)
                elif prefix_mode == "cross_task_shuffle" and cross_task_bank is not None:
                    _replace_prefix_causally(ctx, cross_task_bank[0], cross_task_bank[1], device, seed=2027 + step)

                mem_delta = model.compute_belief_states(
                    z_local=ctx["z_local"], prev_act_local=ctx["prev_act_local"], ticks_local=ctx["ticks_local"],
                    z_prefix=ctx["z_prefix"], prev_act_prefix=ctx["prev_act_prefix"], ticks_prefix=ctx["ticks_prefix"],
                    prefix_mask=ctx["prefix_mask"], e_siglip=e_siglip,
                )["mem_delta"][:, -1].float()

            s_brain = z_t + alpha_brain * mem_delta
            s_actor = z_t + alpha_actor * mem_delta
            m_t, _ = model.tangent_head(s_brain, e_siglip, detach_state=True)
            prev_emb = model.action_encoder(pa_tensor[:, None, :].float())[:, 0]
            act_clamped = model.intent_actor.action_mean(s_actor.float(), m_t.float(), prev_emb.float()).view(5, 7).clamp(-1.0, 1.0)
            cur_plan = act_clamped.cpu().numpy()

            if log_jepa_residual:
                z_hist_pred.append(z_t.detach())
                # Store EXACT clamped executed action chunk (fixes unclamped action mismatch!)
                act_hist_pred.append(act_clamped.detach().reshape(1, 35).float())

        action = cur_plan[step % replan_every].astype(np.float64)
        executed_buffer.append(action.astype(np.float32))
        reset_env_done(env)
        obs, _, _, _ = env.step(action)
        if env.check_success():
            succeeded, success_step = True, step + 1
            break

    return {
        "success": int(succeeded),
        "steps": int(success_step),
        "mean_jepa_res": float(np.mean(residuals)) if residuals else 0.0,
        "peak_jepa_res": float(np.max(residuals)) if residuals else 0.0,
    }


def _diag_worker(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from libero.libero import benchmark

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = benchmark.get_benchmark_dict()["libero_10"]().get_task(job["tid"])
    env = make_task_env(task, resolution=128)
    e_task = torch.from_numpy(job["e_task"]).to(device)
    model, payload = load_pomdp_checkpoint(Path(job["runs_dir"]) / f"{job['variant']}.pt", device=device)
    p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]

    with h5py.File(job["hdf"], "r") as hf:
        keys = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        eval_demo_idxs = list(range(job["start"], job["start"] + job["n_eps"]))
        init_states = [hf["data"][keys[i]]["states"][0] for i in eval_demo_idxs]

    need_same = any(c["prefix_mode"] == "same_task_shuffle" for c in job["configs"])
    need_cross = any(c["prefix_mode"] == "cross_task_shuffle" for c in job["configs"])

    # Pre-encode same-task banks (for each eval episode ei, pair with a DIFFERENT held-out demo of the SAME task!)
    same_banks = {}
    if need_same:
        for ei, di in enumerate(eval_demo_idxs):
            other_di = eval_demo_idxs[(ei + 1) % len(eval_demo_idxs)]
            same_banks[ei] = _encode_demo_prefix_bank(job["hdf"], other_di, model, p_mean, p_std, device)

    cross_bank = None
    if need_cross and job.get("other_hdf"):
        cross_bank = _encode_demo_prefix_bank(job["other_hdf"], job["start"], model, p_mean, p_std, device)

    cfg_results = {}
    for cfg in job["configs"]:
        ep_outs = []
        for ei, st0 in enumerate(init_states):
            ep_outs.append(
                run_diagnostic_episode(
                    env=env, init_state=st0, model=model, payload=payload, e_siglip=e_task, device=device,
                    alpha_brain=cfg["alpha_brain"], alpha_actor=cfg["alpha_actor"], prefix_mode=cfg["prefix_mode"],
                    same_task_bank=same_banks.get(ei), cross_task_bank=cross_bank,
                    log_jepa_residual=cfg.get("log_res", False),
                )
            )
        cfg_results[cfg["name"]] = ep_outs

    env.close()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"variant": job["variant"], "tid": job["tid"], "language": task.language, "configs": cfg_results}


def main() -> None:
    os.environ.setdefault("POMDP_NO_ABS_TIME", "1")
    runs_dir = Path(sys.argv[1])
    data_root = sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==================== PART 0: Inference Equivalence Check ====================
    print("=== [DIAG 0/3] Verifying Diagnostic Inference == act_direct_contextual ===", flush=True)
    for v_chk in ["v0_markov", "temporal_hybrid", "temporal_transformer"]:
        p_chk = runs_dir / f"{v_chk}.pt"
        if p_chk.exists():
            verify_diagnostic_equivalence(p_chk, device)

    siglip = SigLIPEmbedder(device=str(device))

    # ==================== PART 1: Honest Linear Probes (~10s, low RAM) ====================
    print("=== [DIAG 1/3] Episode-Disjoint Linear Probes on Held-Out demo_40..44 (z_t vs s_t) ===", flush=True)
    probes = run_latent_probes(runs_dir, data_root, siglip, device, demo_start=40, val_demos=5)
    for v, pm in probes.items():
        print(
            f"  {v:22s} | prog_mae: z={pm['z_progress_mae']:.4f} -> s={pm['s_progress_mae']:.4f} "
            f"| prog>=40%_acc: z={pm['z_prog_gt40_acc']*100:.1f}% -> s={pm['s_prog_gt40_acc']*100:.1f}% "
            f"| gripper_cmd_acc: z={pm['z_gripper_cmd_acc']*100:.1f}% -> s={pm['s_gripper_cmd_acc']*100:.1f}%",
            flush=True,
        )

    # ==================== PART 2: Closed-Loop Causal Interventions ====================
    focus_tids = [1, 4, 6, 9]
    from libero.libero import benchmark
    b = benchmark.get_benchmark_dict()["libero_10"]()
    files = discover_libero_hdf5s(extra_data_root=data_root)["libero_10"]
    task_meta = {
        tid: {
            "hdf": match_hdf5_for_task(b.get_task(tid), files),
            "e_task": siglip.encode_texts([b.get_task(tid).language.strip()]).cpu().numpy(),
        }
        for tid in focus_tids
    }
    del siglip
    if device.type == "cuda":
        torch.cuda.empty_cache()

    v0_cfgs = [
        {"name": "full_a1.0", "alpha_brain": 1.0, "alpha_actor": 1.0, "prefix_mode": "normal", "log_res": True},
    ]
    hybrid_cfgs = [
        {"name": "full_a1.0",          "alpha_brain": 1.0,  "alpha_actor": 1.0,  "prefix_mode": "normal",             "log_res": True},
        {"name": "scale_a0.0",         "alpha_brain": 0.0,  "alpha_actor": 0.0,  "prefix_mode": "normal",             "log_res": False},
        {"name": "scale_a0.25",        "alpha_brain": 0.25, "alpha_actor": 0.25, "prefix_mode": "normal",             "log_res": False},
        {"name": "scale_a0.5",         "alpha_brain": 0.5,  "alpha_actor": 0.5,  "prefix_mode": "normal",             "log_res": False},
        {"name": "decoupled_b1_a0",    "alpha_brain": 1.0,  "alpha_actor": 0.0,  "prefix_mode": "normal",             "log_res": False},
        {"name": "blank_prefix",       "alpha_brain": 1.0,  "alpha_actor": 1.0,  "prefix_mode": "blank_prefix",       "log_res": False},
        {"name": "same_task_shuffle",  "alpha_brain": 1.0,  "alpha_actor": 1.0,  "prefix_mode": "same_task_shuffle",  "log_res": False},
        {"name": "cross_task_shuffle", "alpha_brain": 1.0,  "alpha_actor": 1.0,  "prefix_mode": "cross_task_shuffle", "log_res": False},
    ]
    tf_cfgs = [
        {"name": "full_a1.0",         "alpha_brain": 1.0, "alpha_actor": 1.0, "prefix_mode": "normal",            "log_res": True},
        {"name": "scale_a0.0",        "alpha_brain": 0.0, "alpha_actor": 0.0, "prefix_mode": "normal",            "log_res": False},
        {"name": "scale_a0.5",        "alpha_brain": 0.5, "alpha_actor": 0.5, "prefix_mode": "normal",            "log_res": False},
        {"name": "decoupled_b1_a0",   "alpha_brain": 1.0, "alpha_actor": 0.0, "prefix_mode": "normal",            "log_res": False},
        {"name": "blank_prefix",      "alpha_brain": 1.0, "alpha_actor": 1.0, "prefix_mode": "blank_prefix",      "log_res": False},
        {"name": "same_task_shuffle", "alpha_brain": 1.0, "alpha_actor": 1.0, "prefix_mode": "same_task_shuffle", "log_res": False},
    ]

    jobs = []
    for variant, cfgs in [("v0_markov", v0_cfgs), ("temporal_hybrid", hybrid_cfgs), ("temporal_transformer", tf_cfgs)]:
        if not (runs_dir / f"{variant}.pt").exists():
            continue
        for idx_t, tid in enumerate(focus_tids):
            other_tid = focus_tids[(idx_t + 1) % len(focus_tids)]
            for c in cfgs:
                jobs.append({
                    "variant": variant,
                    "tid": tid,
                    "hdf": task_meta[tid]["hdf"],
                    "other_hdf": task_meta[other_tid]["hdf"],
                    "e_task": task_meta[tid]["e_task"],
                    "runs_dir": str(runs_dir),
                    "start": 40,
                    "n_eps": 5,
                    "configs": [c],
                })

    print(
        f"=== [DIAG 2/3] Launching {min(n_workers, len(jobs))} parallel workers ({len(jobs)} jobs) "
        f"on Tasks {focus_tids} x 5 held-out eps (demo_40..44; demo_45..49 reserved untouched!) ===",
        flush=True,
    )
    agg: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {}
    with cf.ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        for fut in cf.as_completed([ex.submit(_diag_worker, j) for j in jobs]):
            o = fut.result()
            agg.setdefault(o["variant"], {}).setdefault(o["tid"], {}).update(o["configs"])
            done_str = " | ".join(
                f"{cn}: {100*np.mean([e['success'] for e in elist]):.0f}%"
                for cn, elist in o["configs"].items()
            )
            print(f"  [{o['variant']} task {o['tid']}] {done_str}", flush=True)

    # ==================== PART 3: Structured Summary & JEPA Residual Analysis ====================
    print("\n=== [DIAG 3/3] AUDITED ZERO-TRAINING DIAGNOSTIC SUMMARY ===", flush=True)
    for variant, cfgs in [("v0_markov", v0_cfgs), ("temporal_hybrid", hybrid_cfgs), ("temporal_transformer", tf_cfgs)]:
        if variant not in agg:
            continue
        print(f"\n--- {variant} ---", flush=True)
        print(
            f"  {'Intervention':18s} | {'T1(hurt)':>8s} | {'T6(hurt)':>8s} | {'T4(POMDP)':>9s} | {'T9(POMDP)':>9s} | {'4-Task Avg':>10s}",
            flush=True,
        )
        for c in cfgs:
            cn = c["name"]
            srs = [100.0 * float(np.mean([e["success"] for e in agg[variant][tid][cn]])) for tid in focus_tids]
            print(
                f"  {cn:18s} | {srs[0]:7.0f}% | {srs[2]:7.0f}% | {srs[1]:8.0f}% | {srs[3]:8.0f}% | {float(np.mean(srs)):9.1f}%",
                flush=True,
            )

        succ_r = [e["mean_jepa_res"] for tid in focus_tids for e in agg[variant][tid]["full_a1.0"] if e["success"]]
        fail_r = [e["mean_jepa_res"] for tid in focus_tids for e in agg[variant][tid]["full_a1.0"] if not e["success"]]
        succ_p = [e["peak_jepa_res"] for tid in focus_tids for e in agg[variant][tid]["full_a1.0"] if e["success"]]
        fail_p = [e["peak_jepa_res"] for tid in focus_tids for e in agg[variant][tid]["full_a1.0"] if not e["success"]]
        print(
            f"  [JEPA Surprise ||z_t - z_hat_t|| (clamped act)] "
            f"Succeeded(n={len(succ_r)}): mean={np.mean(succ_r) if succ_r else 0:.3f}, peak={np.mean(succ_p) if succ_p else 0:.3f} | "
            f"Failed(n={len(fail_r)}): mean={np.mean(fail_r) if fail_r else 0:.3f}, peak={np.mean(fail_p) if fail_p else 0:.3f}",
            flush=True,
        )

    out_path = runs_dir / "diag_r2_zero_training_v2.json"
    out_path.write_text(json.dumps({"probes": probes, "closed_loop": agg}, indent=2), encoding="utf-8")
    print(f"\nSaved full audited diagnostic report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
