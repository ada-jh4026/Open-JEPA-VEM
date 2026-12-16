"""POMDP Offline Diagnostics & Live 3D LIBERO MuJoCo Closed-Loop Evaluator.

Evaluates `v0_markov`, `temporal_res_skip`, `temporal_transformer`, and `temporal_hybrid`:
  1. Offline POMDP diagnostics:
     - Stage-1 (0..40%) vs Stage-2 (40..100%) tangent cosine, CKA & action MAE
     - Real vs Blank vs Shuffled episodic prefix ablation (memory sensitivity check)
     - Exact odd-symmetry verb reversal & unseen adverb speed preservation under history
  2. Live 3D LIBERO MuJoCo closed-loop rollouts using zero-re-encoding `OnlineEpisodicMemoryBuffer`:
     - Per-task & suite-level success rates + isolated eager latency (ms/replan)
     - Side-by-side comparison GIF on LIBERO-10 showing V0 Markov aliasing vs Memory completion!
"""

from __future__ import annotations
from sg_vem_jepa.checkpoint import read_checkpoint

import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")

import concurrent.futures as cf
import h5py
import multiprocessing as mp
import numpy as np
import torch
import torch.nn.functional as F

from sg_vem_jepa.cka_losses import effective_rank, linear_cka
from sg_vem_jepa.dataset import (
    SUITES,
    LiberoMultiStrideDataset,
    SigLIPEmbedder,
    discover_libero_hdf5s,
    extract_proprio_from_env_obs,
)
from sg_vem_jepa.dataset_pomdp import LiberoEpisodicDataset, load_selected_suites_corpus
from sg_vem_jepa.eval_offline import UNSEEN_ADVERB_PAIRS
from sg_vem_jepa.models_pomdp import SGVEM_TYPES, ContextPlatonicJEPA
from sg_vem_jepa.sg_vem import FastGPUEpisodicBuffer
from sg_vem_jepa.temporal_memory import OnlineEpisodicMemoryBuffer


def load_pomdp_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ContextPlatonicJEPA, dict[str, Any]]:
    payload = read_checkpoint(ckpt_path, device)
    cfg = payload["config"]
    model = ContextPlatonicJEPA(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        w_lex=payload["w_lex"],
        u_act=payload["u_act"],
        pretrained_backbone=False,
        memory_type=cfg["memory_type"],
        projector_norm=cfg["projector_norm"],
        use_locus_film=cfg.get("use_locus_film", True),
        actor_use_belief=cfg.get("actor_use_belief", True),
        use_abs_time=cfg.get("use_abs_time", os.environ.get("POMDP_NO_ABS_TIME") != "1"),
        mem_drop_prob=cfg.get("mem_drop_prob", 0.20),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


@torch.no_grad()
def eval_offline_pomdp_audit(
    model: ContextPlatonicJEPA,
    payload: dict[str, Any],
    corpus: dict[str, Any],
    siglip: SigLIPEmbedder,
    device: torch.device,
) -> dict[str, Any]:
    """Run held-out Stage-1/Stage-2, Real-vs-Blank-vs-Shuffled prefix, reversal, and adverb checks."""
    cfg = payload["config"]
    num_prefix = int(cfg.get("num_prefix", 8))
    window_frames = int(cfg.get("window_frames", 6))

    val_eps = corpus["val_episodes"]
    stage1_cos, stage2_cos = [], []
    stage1_mae, stage2_mae = [], []
    stage2_blank_mae, stage2_no_hist_mae, stage2_shuffled_mae, stage2_gate_zero_mae = [], [], [], []
    g_loc_vals, g_pre_vals = [], []
    m_all, dz_all, h_all, z_all = [], [], [], []
    rev_latent_flips, adv_speed_ratios, adv_hits = [], [], []
    is_sgvem = model.memory_type in SGVEM_TYPES

    # Encode full episode latents once per held-out episode (matches online buffer!)
    ep_latents: list[tuple[Any, torch.Tensor, torch.Tensor, np.ndarray]] = []
    for ep in val_eps:
        L = len(ep.actions)
        chunk_ticks = list(range(0, L, 5))
        av = torch.from_numpy(ep.agentview[chunk_ticks]).to(device)
        wr = torch.from_numpy(ep.wrist[chunk_ticks]).to(device)
        pr = torch.from_numpy(ep.proprio[chunk_ticks]).to(device)
        h_chunks, z_chunks = [], []
        for i in range(0, len(chunk_ticks), 128):
            hc, zc = model.encode_single(av[i : i + 128], wr[i : i + 128], pr[i : i + 128])
            h_chunks.append(hc.float())
            z_chunks.append(zc.float())
        H_ep = torch.cat(h_chunks, dim=0)
        Z_ep = torch.cat(z_chunks, dim=0)
        pa_ep = np.stack(
            [LiberoEpisodicDataset._prev_action_chunk(ep.actions, ti, 5, 5) for ti in chunk_ticks],
            axis=0,
        )
        ep_latents.append((ep, H_ep, Z_ep, pa_ep))

    for ei, (ep, H_ep, Z_ep, pa_ep) in enumerate(ep_latents):
        L = len(ep.actions)
        n_chunks = Z_ep.shape[0]
        if n_chunks < 4:
            continue
        e_txt = siglip.encode_texts([ep.instruction]).to(device)

        # Pick a mismatched episode for shuffled-prefix causal control
        other_ep, _, other_Z, other_pa = ep_latents[(ei + 1) % len(ep_latents)]

        buf = model.make_online_buffer(
            num_prefix=num_prefix,
            window_frames=window_frames,
            device=device,
            surprise_filter=False,
        )
        for ci in range(n_chunks - 1):
            tick = ci * 5
            z_t = Z_ep[ci : ci + 1]
            z_next = Z_ep[ci + 1 : ci + 2]
            dz_t = z_next - z_t
            pa_t = torch.from_numpy(pa_ep[ci : ci + 1]).to(device)
            gt_act = torch.from_numpy(
                LiberoMultiStrideDataset._resample_action_chunk(ep.actions, tick, 5, 5).reshape(1, -1)
            ).to(device)

            if isinstance(buf, FastGPUEpisodicBuffer):
                pred_ctx = buf.get_predictor_context()
                if pred_ctx is not None:
                    z_c, a_c = pred_ctx
                    z_hat = model.pred_proj(model.predictor(z_c, model.action_encoder(a_c))[:, -1]).float()
                    e_pred, has_p = (z_t - z_hat).detach(), True
                else:
                    e_pred, has_p = None, False
                buf.push(z_t, pa_t, tick=tick, e_pred=e_pred, has_pred=has_p)
            else:
                buf.push(z_t, pa_t, tick=tick)
            ctx = buf.get_context(device=device)

            if model.memory_type == "none":
                s_t = z_t
            else:
                mem_out = model.compute_belief_states(
                    z_local=ctx["z_local"],
                    prev_act_local=ctx["prev_act_local"],
                    ticks_local=ctx["ticks_local"],
                    z_prefix=ctx["z_prefix"],
                    prev_act_prefix=ctx["prev_act_prefix"],
                    ticks_prefix=ctx["ticks_prefix"],
                    prefix_mask=ctx["prefix_mask"],
                    e_siglip=e_txt,
                    e_pred_local=ctx.get("e_pred_local"),
                    has_pred_local=ctx.get("has_pred_local"),
                    mem_drop_prob=0.0,
                )
                s_t = mem_out["s_local"][:, -1]
                if is_sgvem:
                    g_loc_vals.append(float(mem_out["g_loc"][:, -1].mean().item()))
                    if model.memory_type in {"local_prefix", "sg_vem"} and bool(ctx["prefix_mask"].any()):
                        g_pre_vals.append(float(mem_out["g_pre"][:, -1].mean().item()))

            if isinstance(buf, FastGPUEpisodicBuffer):
                buf.push_executed_step(z_t, gt_act.clamp(-1.0, 1.0))

            m_t, _ = model.tangent_head(s_t, e_txt, detach_state=True)
            prev_emb = model.action_encoder(pa_t[:, None, :])[:, 0]
            a_st = s_t if (model.actor_use_belief and model.memory_type != "none") else z_t
            pred_act = model.intent_actor.action_mean(a_st, m_t, prev_emb)
            mae = float((pred_act - gt_act).abs().mean().item())

            valid_dz = dz_t.norm().item() > 1e-4
            cos_val = float(F.cosine_similarity(m_t, dz_t, dim=-1).item()) if valid_dz else None

            prog = float(tick) / float(max(1, L - 1))
            if prog < 0.40:
                stage1_mae.append(mae)
                if cos_val is not None:
                    stage1_cos.append(cos_val)
            else:
                stage2_mae.append(mae)
                if cos_val is not None:
                    stage2_cos.append(cos_val)

                # Pure-vision graceful fallback (gate = 0 -> s_t = z_t)
                m_g0, _ = model.tangent_head(z_t, e_txt, detach_state=True)
                a_g0 = model.intent_actor.action_mean(z_t, m_g0, prev_emb)
                stage2_gate_zero_mae.append(float((a_g0 - gt_act).abs().mean().item()))

                # Causal prefix ablation on Stage-2 steps where prefix is active
                if model.memory_type != "none" and bool(ctx["prefix_mask"].any()):
                    # (a) Blank LONG-TERM prefix ONLY (preserve local window -> unconfounded!)
                    mb = model.compute_belief_states(
                        z_local=ctx["z_local"],
                        prev_act_local=ctx["prev_act_local"],
                        ticks_local=ctx["ticks_local"],
                        z_prefix=torch.zeros_like(ctx["z_prefix"]),
                        prev_act_prefix=torch.zeros_like(ctx["prev_act_prefix"]),
                        ticks_prefix=torch.zeros_like(ctx["ticks_prefix"]),
                        prefix_mask=torch.zeros_like(ctx["prefix_mask"]),
                        e_siglip=e_txt,
                        e_pred_local=ctx.get("e_pred_local"),
                        has_pred_local=ctx.get("has_pred_local"),
                        mem_drop_prob=0.0,
                    )
                    sb = mb["s_local"][:, -1]
                    mtb, _ = model.tangent_head(sb, e_txt, detach_state=True)
                    ab = model.intent_actor.action_mean(sb if model.actor_use_belief else z_t, mtb, prev_emb)
                    stage2_blank_mae.append(float((ab - gt_act).abs().mean().item()))

                    # (b) Blank ALL history (both long-term prefix and local window -> single frame)
                    e_loc_last = ctx["e_pred_local"][:, -1:] if "e_pred_local" in ctx else None
                    hp_last = ctx["has_pred_local"][:, -1:] if "has_pred_local" in ctx else None
                    mnh = model.compute_belief_states(
                        z_local=ctx["z_local"][:, -1:],
                        prev_act_local=ctx["prev_act_local"][:, -1:],
                        ticks_local=ctx["ticks_local"][:, -1:],
                        z_prefix=torch.zeros_like(ctx["z_prefix"]),
                        prev_act_prefix=torch.zeros_like(ctx["prev_act_prefix"]),
                        ticks_prefix=torch.zeros_like(ctx["ticks_prefix"]),
                        prefix_mask=torch.zeros_like(ctx["prefix_mask"]),
                        e_siglip=e_txt,
                        e_pred_local=e_loc_last,
                        has_pred_local=hp_last,
                        mem_drop_prob=0.0,
                    )
                    snh = mnh["s_local"][:, 0]
                    mtnh, _ = model.tangent_head(snh, e_txt, detach_state=True)
                    anh = model.intent_actor.action_mean(snh if model.actor_use_belief else z_t, mtnh, prev_emb)
                    stage2_no_hist_mae.append(float((anh - gt_act).abs().mean().item()))

                    # (c) Shuffled prefix from another episode (preserving local window!)
                    m_len = ctx["z_prefix"].shape[1]
                    o_idxs = np.linspace(0, other_Z.shape[0] - 1, num=m_len).round().astype(int)
                    ms = model.compute_belief_states(
                        z_local=ctx["z_local"],
                        prev_act_local=ctx["prev_act_local"],
                        ticks_local=ctx["ticks_local"],
                        z_prefix=other_Z[o_idxs].unsqueeze(0),
                        prev_act_prefix=torch.from_numpy(other_pa[o_idxs]).unsqueeze(0).to(device),
                        ticks_prefix=ctx["ticks_prefix"],
                        prefix_mask=ctx["prefix_mask"],
                        e_siglip=e_txt,
                        e_pred_local=ctx.get("e_pred_local"),
                        has_pred_local=ctx.get("has_pred_local"),
                        mem_drop_prob=0.0,
                    )
                    ss = ms["s_local"][:, -1]
                    mts, _ = model.tangent_head(ss, e_txt, detach_state=True)
                    ash = model.intent_actor.action_mean(ss if model.actor_use_belief else z_t, mts, prev_emb)
                    stage2_shuffled_mae.append(float((ash - gt_act).abs().mean().item()))
                else:
                    stage2_blank_mae.append(mae)
                    stage2_no_hist_mae.append(mae)
                    stage2_shuffled_mae.append(mae)

            # Sample one midpoint step per episode for unseen adverb & lexical sign symmetry check
            if ci == n_chunks // 2:
                v_base = pred_act[0].view(5, 7)[:, :6].reshape(-1)
                for fast_adv, slow_adv in UNSEEN_ADVERB_PAIRS[:2]:
                    e_f, e_s = siglip.encode_texts([fast_adv + ep.instruction, slow_adv + ep.instruction]).to(device)
                    m_f, _ = model.tangent_head(s_t, e_f[None], detach_state=True)
                    m_s, _ = model.tangent_head(s_t, e_s[None], detach_state=True)
                    v_f = model.intent_actor.action_mean(a_st, m_f, prev_emb)[0].view(5, 7)[:, :6].reshape(-1)
                    v_s = model.intent_actor.action_mean(a_st, m_s, prev_emb)[0].view(5, 7)[:, :6].reshape(-1)
                    ratio = float(v_f.norm().item() / max(v_s.norm().item(), 1e-5))
                    dir_ok = (
                        F.cosine_similarity(v_f[None], v_base[None]).item() > 0.70
                        and F.cosine_similarity(v_s[None], v_base[None]).item() > 0.70
                    )
                    adv_speed_ratios.append(ratio)
                    adv_hits.append(float(dir_ok and ratio > 1.03))

                # Check latent sign flip on generic antonym prompts at this exact belief state s_t
                e_p, e_n = siglip.encode_texts(
                    ["push the object forward", "pull the object back"]
                ).to(device)
                mp, _ = model.tangent_head(s_t, e_p[None], detach_state=True)
                mn, _ = model.tangent_head(s_t, e_n[None], detach_state=True)
                rev_latent_flips.append(float(F.cosine_similarity(mp, mn, dim=-1).item() < 0.0))

            if ci % 4 == 0:
                m_all.append(m_t.cpu())
                dz_all.append(dz_t.cpu())
                h_all.append(H_ep[ci : ci + 1].cpu())
                z_all.append(z_t.cpu())

    M = torch.cat(m_all, dim=0)
    DZ = torch.cat(dz_all, dim=0)
    H = torch.cat(h_all, dim=0)
    Z = torch.cat(z_all, dim=0)

    s2_r = float(np.mean(stage2_mae)) if stage2_mae else 0.0
    s2_b = float(np.mean(stage2_blank_mae)) if stage2_blank_mae else s2_r
    s2_nh = float(np.mean(stage2_no_hist_mae)) if stage2_no_hist_mae else s2_r
    s2_sh = float(np.mean(stage2_shuffled_mae)) if stage2_shuffled_mae else s2_r

    return {
        "stage1_mae": float(np.mean(stage1_mae)) if stage1_mae else 0.0,
        "stage2_mae": s2_r,
        "stage2_blank_prefix_mae": s2_b,
        "stage2_no_history_mae": s2_nh,
        "stage2_shuffled_prefix_mae": s2_sh,
        "stage2_gate_zero_mae": float(np.mean(stage2_gate_zero_mae)) if stage2_gate_zero_mae else s2_r,
        "causal_memory_gain_vs_blank": float(s2_b - s2_r),
        "causal_total_history_gain": float(s2_nh - s2_r),
        "causal_memory_gain_vs_shuffled": float(s2_sh - s2_r),
        "mean_g_loc": float(np.mean(g_loc_vals)) if g_loc_vals else 0.0,
        "mean_g_pre": float(np.mean(g_pre_vals)) if g_pre_vals else 0.0,
        "stage1_tangent_cos": float(np.mean(stage1_cos)) if stage1_cos else 0.0,
        "stage2_tangent_cos": float(np.mean(stage2_cos)) if stage2_cos else 0.0,
        "overall_tangent_cka": float(linear_cka(M, DZ).item()),
        "unseen_adverb_scaling_acc": float(np.mean(adv_hits)) if adv_hits else 0.0,
        "unseen_adverb_speed_ratio": float(np.mean(adv_speed_ratios)) if adv_speed_ratios else 1.0,
        "push_pull_latent_reversal_rate": float(np.mean(rev_latent_flips)) if rev_latent_flips else 0.0,
        "encoder_eff_rank": effective_rank(H),
        "projector_eff_rank": effective_rank(Z),
    }


@torch.no_grad()
def run_closed_loop_pomdp_episode(
    env: Any,
    init_state: np.ndarray,
    model: ContextPlatonicJEPA,
    payload: dict[str, Any],
    e_siglip: torch.Tensor,
    device: torch.device,
    max_steps: int = 320,
    replan_every: int = 5,
    record_frames: bool = False,
    surprise_filter: bool = False,
) -> dict[str, Any]:
    from sg_vem_jepa.eval_mujoco import reset_env_done

    cfg = payload["config"]
    p_mean = payload["proprio_mean"]
    p_std = payload["proprio_std"]
    mem_buf = model.make_online_buffer(
        num_prefix=int(cfg.get("num_prefix", 8)),
        window_frames=int(cfg.get("window_frames", 6)),
        device=device,
        surprise_filter=bool(surprise_filter),
    )

    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(init_state)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    prev_chunk = np.zeros((1, 35), dtype=np.float32)
    executed_buffer: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    eef_positions: list[np.ndarray] = []
    latencies_ms: list[float] = []
    succeeded = False
    success_step = max_steps

    for step in range(max_steps):
        if record_frames and (step % 2 == 0):
            frames.append(obs["agentview_image"][::-1].copy())
        eef_positions.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy())

        if step % replan_every == 0:
            av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
            wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
            pr_raw = extract_proprio_from_env_obs(obs)
            pr_norm = ((pr_raw - p_mean) / p_std)[None]

            if executed_buffer:
                recent = np.stack(executed_buffer[-5:], axis=0)
                pc = np.zeros((5, 7), dtype=np.float32)
                pc[-len(recent) :] = recent
                prev_chunk = pc.reshape(1, 35)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            act_chunk, _, _, _ = model.act_direct_contextual(
                torch.from_numpy(av).to(device),
                torch.from_numpy(wr).to(device),
                torch.from_numpy(pr_norm).to(device),
                torch.from_numpy(prev_chunk).to(device),
                e_siglip=e_siglip,
                memory_buffer=mem_buf,
                tick=step,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cur_plan = act_chunk[0].cpu().numpy()

        action = cur_plan[step % replan_every].astype(np.float64)
        executed_buffer.append(action.astype(np.float32))
        reset_env_done(env)
        obs, _, _, _ = env.step(action)

        if env.check_success():
            succeeded = True
            success_step = step + 1
            if record_frames:
                frames.append(obs["agentview_image"][::-1].copy())
            break

    eef_arr = np.stack(eef_positions, axis=0)
    if len(eef_arr) >= 2:
        mean_speed_cms = float(np.linalg.norm(np.diff(eef_arr, axis=0), axis=-1).mean() * 100.0 * 20.0)
    else:
        mean_speed_cms = 0.0

    telemetry = mem_buf.get_telemetry() if isinstance(mem_buf, FastGPUEpisodicBuffer) else {}
    rel_rhos = list(mem_buf.rel_rhos) if isinstance(mem_buf, FastGPUEpisodicBuffer) else []
    return {
        "success": succeeded,
        "steps": int(success_step),
        "mean_speed_cms": mean_speed_cms,
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "frames": frames,
        "telemetry": telemetry,
        "rel_rhos": rel_rhos,
    }


def _eval_single_task_worker(task_args: dict[str, Any]) -> dict[str, Any]:
    """Isolated subprocess worker evaluating all variants on one LIBERO task (5-10x faster on multi-core)."""
    import os
    import sys
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from libero.libero import benchmark
    from sg_vem_jepa.eval_mujoco import make_task_env, match_hdf5_for_task, save_side_by_side_gif

    suite = task_args["suite"]
    tid = task_args["tid"]
    max_steps = task_args["max_steps"]
    runs_dir = Path(task_args["runs_dir"])
    variants = task_args["variants"]
    hdf_path = task_args["hdf_path"]
    episodes_per_task = task_args["episodes_per_task"]
    eval_demo_start = task_args["eval_demo_start"]
    e_task_np = task_args["e_task_np"]
    record_gif_dir = Path(task_args["gif_out_dir"]) if task_args.get("gif_out_dir") else None
    record_this_gif = bool(task_args.get("record_gif", False))
    surprise_filter = bool(task_args.get("surprise_filter", False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e_task = torch.from_numpy(e_task_np).to(device)

    b = benchmark.get_benchmark_dict()[suite]()
    task = b.get_task(tid)
    env = make_task_env(task, resolution=128)

    init_states = []
    with h5py.File(hdf_path, "r") as hf:
        demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
        for dk in demo_keys[eval_demo_start : eval_demo_start + episodes_per_task]:
            init_states.append(hf["data"][dk]["states"][0])

    task_out: dict[str, Any] = {"suite": suite, "tid": tid, "language": task.language, "variants": {}}
    ep0_runs_for_gif = {}

    for variant in variants:
        model, payload = load_pomdp_checkpoint(runs_dir / f"{variant}.pt", device=device)
        hits, lats, telems, ep_rhos = [], [], [], []
        for ei, st0 in enumerate(init_states):
            rec_gif = record_this_gif and (record_gif_dir is not None) and (ei == 0)
            ep_out = run_closed_loop_pomdp_episode(
                env=env,
                init_state=st0,
                model=model,
                payload=payload,
                e_siglip=e_task,
                device=device,
                max_steps=max_steps,
                replan_every=5,
                record_frames=rec_gif,
                surprise_filter=surprise_filter,
            )
            hits.append(float(ep_out["success"]))
            lats.append(float(ep_out["mean_latency_ms"]))
            telems.append(ep_out.get("telemetry", {}))
            ep_rhos.append(ep_out.get("rel_rhos", []))
            if rec_gif:
                ep0_runs_for_gif[variant] = ep_out
        task_out["variants"][variant] = {
            "hits": hits,
            "sr": float(np.mean(hits)),
            "lats": lats,
            "telems": telems,
            "ep_rhos": ep_rhos,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if ep0_runs_for_gif and record_gif_dir is not None:
        record_gif_dir.mkdir(parents=True, exist_ok=True)
        v_names = list(ep0_runs_for_gif.keys())
        save_side_by_side_gif(
            panel_runs=[ep0_runs_for_gif[k] for k in v_names],
            titles=v_names,
            subtitles=[task.language[:36] for _ in v_names],
            out_gif=record_gif_dir / f"pomdp_compare_{suite}_task{tid}.gif",
        )

    env.close()
    return task_out


def _summarize_rhos(rho_lists: list[list[float]], hits: list[float]) -> dict[str, Any]:
    def _q(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"n_steps": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
        a = np.asarray(vals, dtype=np.float32)
        return {
            "n_steps": int(a.size),
            "mean": round(float(np.mean(a)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "p99": round(float(np.percentile(a, 99)), 4),
        }

    all_r = [r for rl in rho_lists for r in rl]
    succ_r = [r for rl, h in zip(rho_lists, hits) if h > 0.5 for r in rl]
    fail_r = [r for rl, h in zip(rho_lists, hits) if h <= 0.5 for r in rl]
    return {"all": _q(all_r), "succeeded": _q(succ_r), "failed": _q(fail_r)}


def _summarize_admission(telems: list[dict[str, float]], hits: list[float]) -> dict[str, Any]:
    keys = ["archive_size", "mean_valid_prefix_count", "admission_rate", "quarantine_rate", "novelty_skip_rate"]

    def _agg(sub: list[dict[str, float]]) -> dict[str, float]:
        valid = [t for t in sub if t]
        if not valid:
            return {"n_episodes": 0}
        out: dict[str, float] = {"n_episodes": float(len(valid))}
        for k in keys:
            out[k] = round(float(np.mean([t.get(k, 0.0) for t in valid])), 4)
        return out

    return {
        "all": _agg(telems),
        "succeeded": _agg([t for t, h in zip(telems, hits) if h > 0.5]),
        "failed": _agg([t for t, h in zip(telems, hits) if h <= 0.5]),
    }


def evaluate_mujoco_variants(
    models_by_variant: dict[str, tuple[ContextPlatonicJEPA, dict[str, Any]]],
    siglip: SigLIPEmbedder,
    by_suite_files: dict[str, list[str]],
    suites: list[str],
    episodes_per_task: int,
    device: torch.device,
    gif_out_dir: Path | None = None,
    runs_dir: Path | None = None,
    eval_demo_start: int = 20,
    num_workers: int = 1,
    surprise_filter: bool = False,
) -> dict[str, Any]:
    from libero.libero import benchmark
    from sg_vem_jepa.eval_mujoco import make_task_env, match_hdf5_for_task, save_side_by_side_gif

    results: dict[str, Any] = {v: {"suites": {}, "per_task": []} for v in models_by_variant}
    variant_names = list(models_by_variant.keys())

    # Fast parallel task-level evaluation across CPU cores (massive 5-10x speedup on 12-core A100 VMs!)
    if num_workers > 1 and runs_dir is not None:
        # Free parent GPU memory before spawning workers
        models_by_variant.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for suite in suites:
            b = benchmark.get_benchmark_dict()[suite]()
            max_steps = 320 if suite == "libero_10" else 230
            jobs = []
            for tid in range(b.get_num_tasks()):
                task = b.get_task(tid)
                hdf_path = match_hdf5_for_task(task, by_suite_files[suite])
                e_task_np = siglip.encode_texts([task.language.strip()]).cpu().numpy()
                jobs.append(
                    {
                        "suite": suite,
                        "tid": tid,
                        "max_steps": max_steps,
                        "runs_dir": str(runs_dir),
                        "variants": variant_names,
                        "hdf_path": hdf_path,
                        "episodes_per_task": episodes_per_task,
                        "eval_demo_start": eval_demo_start,
                        "e_task_np": e_task_np,
                        "gif_out_dir": str(gif_out_dir) if gif_out_dir else None,
                        "record_gif": (suite == "libero_10" and tid in (1, 4, 6, 9)),
                        "surprise_filter": bool(surprise_filter),
                    }
                )

            suite_hits = {v: [] for v in variant_names}
            suite_lat = {v: [] for v in variant_names}
            suite_telems = {v: [] for v in variant_names}
            suite_rhos = {v: [] for v in variant_names}
            task_outs: dict[int, dict[str, Any]] = {}
            ctx = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(max_workers=min(num_workers, len(jobs)), mp_context=ctx) as ex:
                futs = {ex.submit(_eval_single_task_worker, job): job["tid"] for job in jobs}
                for fut in cf.as_completed(futs):
                    tout = fut.result()
                    tid = tout["tid"]
                    task_outs[tid] = tout
                    print(
                        f"[{suite} task {tid}/9] "
                        + " | ".join(f"{v}: {tout['variants'][v]['sr']*100:.0f}%" for v in variant_names)
                        + f" ({tout['language']})",
                        flush=True,
                    )

            for tid in range(b.get_num_tasks()):
                tout = task_outs[tid]
                for v in variant_names:
                    suite_hits[v].extend(tout["variants"][v]["hits"])
                    suite_lat[v].extend(tout["variants"][v]["lats"])
                    suite_telems[v].extend(tout["variants"][v].get("telems", []))
                    suite_rhos[v].extend(tout["variants"][v].get("ep_rhos", []))
                    results[v]["per_task"].append(
                        {"suite": suite, "task_id": tid, "language": tout["language"], "sr": tout["variants"][v]["sr"]}
                    )

            for v in variant_names:
                results[v]["suites"][suite] = {
                    "sr": float(np.mean(suite_hits[v])),
                    "n_episodes": len(suite_hits[v]),
                    "mean_plan_latency_ms": float(np.mean(suite_lat[v])),
                }
                results[v]["surprise_stats"] = _summarize_rhos(suite_rhos[v], suite_hits[v])
                results[v]["memory_admission"] = _summarize_admission(suite_telems[v], suite_hits[v])
            print(
                f"=== SUITE SUMMARY {suite} === "
                + " | ".join(
                    f"{v}: {results[v]['suites'][suite]['sr']*100:.1f}% ({results[v]['suites'][suite]['mean_plan_latency_ms']:.2f}ms)"
                    for v in variant_names
                ),
                flush=True,
            )

        for v in variant_names:
            results[v]["overall_macro_sr"] = float(np.mean([results[v]["suites"][s]["sr"] for s in suites]))
        return results

    gif_saved = False

    for suite in suites:
        b = benchmark.get_benchmark_dict()[suite]()
        max_steps = 320 if suite == "libero_10" else 230
        suite_hits = {v: [] for v in models_by_variant}
        suite_lat = {v: [] for v in models_by_variant}

        for tid in range(b.get_num_tasks()):
            task = b.get_task(tid)
            hdf_path = match_hdf5_for_task(task, by_suite_files[suite])
            env = make_task_env(task, resolution=128)
            e_task = siglip.encode_texts([task.language.strip()]).to(device)

            init_states = []
            with h5py.File(hdf_path, "r") as hf:
                demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
                for dk in demo_keys[eval_demo_start : eval_demo_start + episodes_per_task]:
                    init_states.append(hf["data"][dk]["states"][0])

            ep0_runs_for_gif = {}
            for variant, (model, payload) in models_by_variant.items():
                task_hits = []
                for ei, st0 in enumerate(init_states):
                    rec_gif = (gif_out_dir is not None) and (not gif_saved) and (suite == "libero_10") and (ei == 0)
                    ep_out = run_closed_loop_pomdp_episode(
                        env=env,
                        init_state=st0,
                        model=model,
                        payload=payload,
                        e_siglip=e_task,
                        device=device,
                        max_steps=max_steps,
                        replan_every=5,
                        record_frames=rec_gif,
                    )
                    task_hits.append(float(ep_out["success"]))
                    suite_lat[variant].append(ep_out["mean_latency_ms"])
                    if rec_gif:
                        ep0_runs_for_gif[variant] = ep_out

                sr = float(np.mean(task_hits))
                suite_hits[variant].extend(task_hits)
                results[variant]["per_task"].append(
                    {"suite": suite, "task_id": tid, "language": task.language, "sr": sr}
                )

            # Save a side-by-side comparison GIF on the first libero_10 task where memory wins (or task 0)
            if ep0_runs_for_gif and gif_out_dir is not None and not gif_saved:
                v_names = list(ep0_runs_for_gif.keys())
                v0_ok = ep0_runs_for_gif.get("v0_markov", {}).get("success", False)
                any_mem_ok = any(ep0_runs_for_gif[k]["success"] for k in v_names if k != "v0_markov")
                if (any_mem_ok and not v0_ok) or tid == 9:
                    save_side_by_side_gif(
                        panel_runs=[ep0_runs_for_gif[k] for k in v_names],
                        titles=v_names,
                        subtitles=[task.language[:36] for _ in v_names],
                        out_gif=gif_out_dir / f"pomdp_compare_{suite}_task{tid}.gif",
                    )
                    gif_saved = True

            print(
                f"[{suite} task {tid}/9] "
                + " | ".join(
                    f"{v}: {results[v]['per_task'][-1]['sr']*100:.0f}%"
                    for v in models_by_variant
                )
                + f" ({task.language})",
                flush=True,
            )
            env.close()

        for variant in models_by_variant:
            results[variant]["suites"][suite] = {
                "sr": float(np.mean(suite_hits[variant])),
                "n_episodes": len(suite_hits[variant]),
                "mean_plan_latency_ms": float(np.mean(suite_lat[variant])),
            }
        print(
            f"=== SUITE SUMMARY {suite} === "
            + " | ".join(
                f"{v}: {results[v]['suites'][suite]['sr']*100:.1f}% ({results[v]['suites'][suite]['mean_plan_latency_ms']:.2f}ms)"
                for v in models_by_variant
            ),
            flush=True,
        )

    for variant in models_by_variant:
        results[variant]["overall_macro_sr"] = float(
            np.mean([results[variant]["suites"][s]["sr"] for s in suites])
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="./runs_pomdp")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument(
        "--variants",
        type=str,
        default="v0_markov,temporal_res_skip,temporal_transformer,temporal_hybrid",
    )
    parser.add_argument("--suites", type=str, default="libero_10")
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--eval-demo-start", type=int, default=20)
    parser.add_argument("--num-eval-workers", type=int, default=5)
    parser.add_argument("--surprise-filter", action="store_true")
    parser.add_argument("--out-suffix", type=str, default="")
    parser.add_argument("--skip-mujoco", action="store_true")
    parser.add_argument("--skip-offline", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = Path(args.runs_dir)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    siglip = SigLIPEmbedder(device=str(device))
    models_by_variant: dict[str, tuple[ContextPlatonicJEPA, dict[str, Any]]] = {}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        ckpt = runs_dir / f"{variant}.pt"
        if ckpt.exists():
            models_by_variant[variant] = load_pomdp_checkpoint(ckpt, device=device)

    if not models_by_variant:
        raise FileNotFoundError(f"No variant checkpoints found under {runs_dir}")

    if not args.skip_offline:
        # Strictly evaluate on held-out demos starting at eval_demo_start (validation starts may be reused)
        corpus = load_selected_suites_corpus(
            siglip=siglip,
            suites=suites,
            train_demos_per_task=args.eval_demo_start,
            val_demos_per_task=5,
            extra_data_root=args.data_root,
        )
        # Drop train split immediately to save RAM during offline audit
        corpus["train_episodes"] = []
        offline_report = {}
        for variant, (model, payload) in models_by_variant.items():
            print(f"=== Offline POMDP Audit: {variant} ===", flush=True)
            res = eval_offline_pomdp_audit(model, payload, corpus, siglip, device)
            print(json.dumps(res, indent=2), flush=True)
            offline_report[variant] = res
        with open(runs_dir / "pomdp_offline_audit.json", "w") as f:
            json.dump(offline_report, f, indent=2)

    if not args.skip_mujoco:
        by_suite_files = discover_libero_hdf5s(extra_data_root=args.data_root)
        cl_report = evaluate_mujoco_variants(
            models_by_variant=models_by_variant,
            siglip=siglip,
            by_suite_files=by_suite_files,
            suites=suites,
            episodes_per_task=args.episodes_per_task,
            device=device,
            gif_out_dir=(runs_dir / f"gifs{args.out_suffix}"),
            runs_dir=runs_dir,
            eval_demo_start=args.eval_demo_start,
            num_workers=args.num_eval_workers,
            surprise_filter=args.surprise_filter,
        )
        sfx = args.out_suffix
        with open(runs_dir / f"pomdp_mujoco_closedloop{sfx}.json", "w") as f:
            json.dump(cl_report, f, indent=2)
        with open(runs_dir / f"r3_surprise_statistics{sfx}.json", "w") as f:
            json.dump({v: d.get("surprise_stats", {}) for v, d in cl_report.items()}, f, indent=2)
        with open(runs_dir / f"r3_memory_admission{sfx}.json", "w") as f:
            json.dump({v: d.get("memory_admission", {}) for v, d in cl_report.items()}, f, indent=2)
        print(f"Saved closed-loop, surprise & admission JSONs (suffix={sfx!r}) to {runs_dir}", flush=True)


if __name__ == "__main__":
    main()
