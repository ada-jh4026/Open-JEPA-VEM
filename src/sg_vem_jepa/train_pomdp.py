"""Controlled POMDP Ablation Trainer: V0 Markov vs Temporal ResNet Skip vs Causal Transformer vs Hybrid.

Key features for Google Colab (T4 / L4 / A100):
  - Auto-selects bfloat16 (L4/A100) or float16 + GradScaler (T4).
  - Supports `--suites libero_10` (fits comfortably in 12 GB Colab RAM) or full 40 tasks.
  - Supports `--projector-norm layer|batch` to isolate BN collapse from POMDP memory gains.
  - Logs Stage-1 vs Stage-2 MAE, causal memory-blanking ablation gain, and anti-collapse ranks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sg_vem_jepa.cka_losses import (
    OfficialSADLRegularizer,
    effective_rank,
    linear_cka,
    tangent_hybrid_loss,
)
from sg_vem_jepa.dataset import SUITES, SigLIPEmbedder
from sg_vem_jepa.dataset_pomdp import LiberoEpisodicDataset, load_selected_suites_corpus
from sg_vem_jepa.models_pomdp import SGVEM_TYPES, ContextPlatonicJEPA

VARIANT_TO_MEMORY: dict[str, str] = {
    "v0_markov": "none",
    "temporal_res_skip": "res_skip",
    "temporal_transformer": "transformer",
    "temporal_hybrid": "hybrid",
    "local_visual_hybrid": "local_visual",
    "local_prefix_hybrid": "local_prefix",
    "sg_vem_hybrid": "sg_vem",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 60) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def get_amp_dtype(device: torch.device) -> tuple[torch.dtype, bool]:
    if device.type != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


@torch.no_grad()
def evaluate_pomdp_validation(
    model: ContextPlatonicJEPA,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate overall, Stage-1 vs Stage-2 POMDP accuracy, and real-vs-blank prefix ablation."""
    model.eval()
    amp_dtype, _ = get_amp_dtype(device)

    h_samples, z_samples, m_preds, dz_targets = [], [], [], []
    all_mae, stage1_mae, stage2_mae = [], [], []
    stage2_cos_list = []
    stage2_blank_prefix_mae = []
    stage2_no_history_mae = []
    stage2_gate_zero_mae = []
    progress_errs = []
    delta_rms_list = []
    g_loc_list = []
    g_pre_A_list, g_pre_B_list, g_pre_C_list, g_pre_D_list = [], [], [], []
    val_rhos: list[float] = []
    is_sgvem = model.memory_type in SGVEM_TYPES

    for batch in val_loader:
        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)
        p_av = batch["prefix_agentview"].to(device, non_blocking=True)
        p_wr = batch["prefix_wrist"].to(device, non_blocking=True)
        p_pr = batch["prefix_proprio"].to(device, non_blocking=True)
        p_pa = batch["prefix_prev_action"].to(device, non_blocking=True)
        p_ticks = batch["prefix_ticks"].to(device, non_blocking=True)
        p_mask = batch["prefix_mask"].to(device, non_blocking=True)
        l_ticks = batch["local_ticks"].to(device, non_blocking=True)
        l_prog = batch["local_progress"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            h_seq, z_seq = model.encode_sequence(av, wr, pr)
            z_prefix = model.encode_prefix_detached(p_av, p_wr, p_pr, p_mask)
            _, e_local, has_pred = model.compute_jepa_residuals(z_seq, act)

        # Track exact relative surprise quantiles rho_t = ||z_t - z_hat_t|| / ||z_t|| across validation
        t_idx = z_seq.shape[1] - 2
        z_t = z_seq[:, t_idx].float()
        dz_t = (z_seq[:, t_idx + 1] - z_seq[:, t_idx]).float()
        rho_t_vec = (e_local[:, t_idx].norm(dim=-1) / z_t.norm(dim=-1).clamp_min(1e-4)).cpu().tolist()
        val_rhos.extend(rho_t_vec)

        mem_out = model.compute_belief_states(
            z_local=z_seq[:, :-1],
            prev_act_local=prev_act[:, :-1],
            ticks_local=l_ticks[:, :-1],
            z_prefix=z_prefix,
            prev_act_prefix=p_pa,
            ticks_prefix=p_ticks,
            prefix_mask=p_mask,
            e_siglip=txt,
            e_pred_local=e_local if is_sgvem else None,
            has_pred_local=has_pred if is_sgvem else None,
            hist_drop_prob=0.0,
            mem_drop_prob=0.0,
        )
        s_t = mem_out["s_local"][:, t_idx].float()
        delta_rms_list.append(float(mem_out["mem_delta"][:, t_idx].pow(2).mean().sqrt().item()))
        if is_sgvem:
            g_loc_list.append(float(mem_out["g_loc"][:, t_idx].mean().item()))
            if model.memory_type in {"local_prefix", "sg_vem"} and bool(p_mask.any()):
                has_p = p_mask.any(dim=1)
                g_pre_A_list.append(float(mem_out["g_pre"][has_p, t_idx].mean().item()))
                b_cur = z_seq.shape[0]
                if model.memory_type == "sg_vem" and b_cur >= 2:
                    z_pre_bad = torch.roll(z_prefix, shifts=1, dims=0)
                    z_norm = z_seq[:, :-1].float().norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    e_bad = e_local + 0.45 * z_norm * F.normalize(torch.ones_like(e_local), dim=-1)
                    hp_one = torch.ones_like(has_pred)
                    # Condition B: Corrupted History + NORMAL Surprise (tests genuine visual compatibility!)
                    out_B = model.compute_belief_states(
                        z_local=z_seq[:, :-1], ticks_local=l_ticks[:, :-1], z_prefix=z_pre_bad,
                        ticks_prefix=p_ticks, prefix_mask=p_mask, e_siglip=txt,
                        e_pred_local=e_local, has_pred_local=has_pred, hist_drop_prob=0.0, mem_drop_prob=0.0,
                    )
                    # Condition C: Clean History + HIGH Surprise (tests monotonic surprise damping!)
                    out_C = model.compute_belief_states(
                        z_local=z_seq[:, :-1], ticks_local=l_ticks[:, :-1], z_prefix=z_prefix,
                        ticks_prefix=p_ticks, prefix_mask=p_mask, e_siglip=txt,
                        e_pred_local=e_bad, has_pred_local=hp_one, hist_drop_prob=0.0, mem_drop_prob=0.0,
                    )
                    # Condition D: Corrupted History + HIGH Surprise
                    out_D = model.compute_belief_states(
                        z_local=z_seq[:, :-1], ticks_local=l_ticks[:, :-1], z_prefix=z_pre_bad,
                        ticks_prefix=p_ticks, prefix_mask=p_mask, e_siglip=txt,
                        e_pred_local=e_bad, has_pred_local=hp_one, hist_drop_prob=0.0, mem_drop_prob=0.0,
                    )
                    g_pre_B_list.append(float(out_B["g_pre"][has_p, t_idx].mean().item()))
                    g_pre_C_list.append(float(out_C["g_pre"][has_p, t_idx].mean().item()))
                    g_pre_D_list.append(float(out_D["g_pre"][has_p, t_idx].mean().item()))
        if model.memory_type != "none":
            progress_errs.append(float((mem_out["progress_pred"][:, t_idx] - l_prog[:, t_idx]).abs().mean().item()))

        m_t, _ = model.tangent_head(s_t, txt, detach_state=True)
        prev_emb = model.action_encoder(prev_act[:, t_idx : t_idx + 1].float())[:, 0]
        actor_state = s_t if (model.actor_use_belief and model.memory_type != "none") else z_t
        pred_act = model.intent_actor.action_mean(actor_state, m_t, prev_emb)
        per_sample_mae = (pred_act - act[:, t_idx].float()).abs().mean(dim=-1)  # [B]

        prog_t = l_prog[:, t_idx]
        s1_mask = prog_t < 0.40
        s2_mask = prog_t >= 0.40

        all_mae.extend(per_sample_mae.cpu().tolist())
        if s1_mask.any():
            stage1_mae.extend(per_sample_mae[s1_mask].cpu().tolist())
        if s2_mask.any():
            stage2_mae.extend(per_sample_mae[s2_mask].cpu().tolist())
            dz_s2 = dz_t[s2_mask]
            m_s2 = m_t[s2_mask]
            v2 = dz_s2.norm(dim=-1) > 1e-4
            if v2.any():
                stage2_cos_list.extend(F.cosine_similarity(m_s2[v2], dz_s2[v2], dim=-1).cpu().tolist())

            # Pure-vision graceful-fallback check (`s_t = z_t`, gate = 0): verifies zero co-adaptation!
            m_g0, _ = model.tangent_head(z_t, txt, detach_state=True)
            pred_g0 = model.intent_actor.action_mean(z_t, m_g0, prev_emb)
            g0_mae_vec = (pred_g0 - act[:, t_idx].float()).abs().mean(dim=-1)
            stage2_gate_zero_mae.extend(g0_mae_vec[s2_mask].cpu().tolist())

            # Causal memory ablation (unconfounded decomposition!):
            # (a) Blank LONG-TERM prefix ONLY (keep local window intact!)
            blank_mask = torch.zeros_like(p_mask)
            mem_blank_pre = model.compute_belief_states(
                z_local=z_seq[:, :-1],
                prev_act_local=prev_act[:, :-1],
                ticks_local=l_ticks[:, :-1],
                z_prefix=torch.zeros_like(z_prefix),
                prev_act_prefix=torch.zeros_like(p_pa),
                ticks_prefix=torch.zeros_like(p_ticks),
                prefix_mask=blank_mask,
                e_siglip=txt,
                e_pred_local=e_local,
                has_pred_local=has_pred,
                hist_drop_prob=0.0,
                mem_drop_prob=0.0,
            )
            s_bp = mem_blank_pre["s_local"][:, t_idx].float()
            m_bp, _ = model.tangent_head(s_bp, txt, detach_state=True)
            a_st_bp = s_bp if (model.actor_use_belief and model.memory_type != "none") else z_t
            pred_bp = model.intent_actor.action_mean(a_st_bp, m_bp, prev_emb)
            bp_mae_vec = (pred_bp - act[:, t_idx].float()).abs().mean(dim=-1)
            stage2_blank_prefix_mae.extend(bp_mae_vec[s2_mask].cpu().tolist())

            # (b) Blank ALL history (both long-term prefix AND short-term local window -> single frame)
            mem_no_hist = model.compute_belief_states(
                z_local=z_seq[:, t_idx : t_idx + 1],
                prev_act_local=prev_act[:, t_idx : t_idx + 1],
                ticks_local=l_ticks[:, t_idx : t_idx + 1],
                z_prefix=torch.zeros_like(z_prefix),
                prev_act_prefix=torch.zeros_like(p_pa),
                ticks_prefix=torch.zeros_like(p_ticks),
                prefix_mask=blank_mask,
                e_siglip=txt,
                e_pred_local=e_local[:, t_idx : t_idx + 1] if e_local is not None else None,
                has_pred_local=has_pred[:, t_idx : t_idx + 1] if has_pred is not None else None,
                hist_drop_prob=0.0,
                mem_drop_prob=0.0,
            )
            s_nh = mem_no_hist["s_local"][:, 0].float()
            m_nh, _ = model.tangent_head(s_nh, txt, detach_state=True)
            a_st_nh = s_nh if (model.actor_use_belief and model.memory_type != "none") else z_t
            pred_nh = model.intent_actor.action_mean(a_st_nh, m_nh, prev_emb)
            nh_mae_vec = (pred_nh - act[:, t_idx].float()).abs().mean(dim=-1)
            stage2_no_history_mae.extend(nh_mae_vec[s2_mask].cpu().tolist())

        h_samples.append(h_seq[:, t_idx].float().cpu())
        z_samples.append(z_t.cpu())
        m_preds.append(m_t.float().cpu())
        dz_targets.append(dz_t.cpu())

    H = torch.cat(h_samples, dim=0)
    Z = torch.cat(z_samples, dim=0)
    M = torch.cat(m_preds, dim=0)
    DZ = torch.cat(dz_targets, dim=0)

    valid = DZ.norm(dim=-1) > 1e-4
    val_cos = float(F.cosine_similarity(M[valid], DZ[valid], dim=-1).mean().item()) if valid.any() else 0.0
    val_cka = float(linear_cka(M, DZ).item())
    s2_real = float(np.mean(stage2_mae)) if stage2_mae else 0.0
    s2_bp = float(np.mean(stage2_blank_prefix_mae)) if stage2_blank_prefix_mae else s2_real
    s2_nh = float(np.mean(stage2_no_history_mae)) if stage2_no_history_mae else s2_real

    rho_arr = np.asarray(val_rhos, dtype=np.float32) if val_rhos else np.zeros(1, dtype=np.float32)
    return {
        "val_action_mae": float(np.mean(all_mae)),
        "val_stage1_mae": float(np.mean(stage1_mae)) if stage1_mae else 0.0,
        "val_stage2_mae": s2_real,
        "val_stage2_blank_prefix_mae": s2_bp,
        "val_stage2_no_history_mae": s2_nh,
        "val_stage2_gate_zero_mae": float(np.mean(stage2_gate_zero_mae)) if stage2_gate_zero_mae else s2_real,
        "val_memory_ablation_mae_drop": float(s2_bp - s2_real),
        "val_total_history_mae_drop": float(s2_nh - s2_real),
        "val_tangent_cos": val_cos,
        "val_stage2_cos": float(np.mean(stage2_cos_list)) if stage2_cos_list else 0.0,
        "val_tangent_cka": val_cka,
        "val_progress_mae": float(np.mean(progress_errs)) if progress_errs else 0.0,
        "mem_delta_rms": float(np.mean(delta_rms_list)) if delta_rms_list else 0.0,
        "val_g_loc": float(np.mean(g_loc_list)) if g_loc_list else 0.0,
        "val_g_pre_A_clean": float(np.mean(g_pre_A_list)) if g_pre_A_list else 0.0,
        "val_g_pre_B_bad_hist_norm_surp": float(np.mean(g_pre_B_list)) if g_pre_B_list else 0.0,
        "val_g_pre_C_clean_hi_surp": float(np.mean(g_pre_C_list)) if g_pre_C_list else 0.0,
        "val_g_pre_D_bad_hist_hi_surp": float(np.mean(g_pre_D_list)) if g_pre_D_list else 0.0,
        "val_rho_mean": float(np.mean(rho_arr)),
        "val_rho_p50": float(np.percentile(rho_arr, 50)),
        "val_rho_p90": float(np.percentile(rho_arr, 90)),
        "val_rho_p99": float(np.percentile(rho_arr, 99)),
        "encoder_eff_rank": effective_rank(H),
        "projector_eff_rank": effective_rank(Z),
        "temporal_delta_energy_ratio": float((DZ.pow(2).mean() / Z.pow(2).mean().clamp_min(1e-6)).item()),
    }


def train_variant(
    variant: str,
    corpus: dict[str, Any],
    out_dir: Path,
    steps: int = 2200,
    batch_size: int = 64,
    base_lr: float = 6e-4,
    seed: int = 3072,
    num_prefix: int = 8,
    window_frames: int = 6,
    projector_norm: str = "layer",
    use_locus_film: bool = True,
    actor_use_belief: bool = True,
    use_abs_time: bool = True,
    progress_weight: float = 0.15,
    delta_reg: float = 0.02,
    hist_drop: float = 0.10,
    mem_drop: float = 0.20,
    gate_warmup_steps: int = 800,
    num_workers: int = 2,
    device_str: str = "cuda",
) -> dict[str, Any]:
    if variant not in VARIANT_TO_MEMORY:
        raise ValueError(f"Unknown variant {variant}; expected one of {list(VARIANT_TO_MEMORY)}")
    memory_type = VARIANT_TO_MEMORY[variant]
    is_sgvem = memory_type in SGVEM_TYPES
    # SG-VEM variants always decouple Cerebellum (`IntentActionActor` sees pure z_t) and stay clock-free!
    eff_actor_use_belief = False if is_sgvem else actor_use_belief
    eff_use_abs_time = False if is_sgvem else use_abs_time
    eff_num_prefix = num_prefix if memory_type not in {"none", "local_visual"} else 0
    eff_hist_drop = max(hist_drop, 0.20) if memory_type in {"local_prefix", "sg_vem"} else hist_drop
    eff_prog_weight = min(progress_weight, 0.08) if is_sgvem else progress_weight

    seed_everything(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = get_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_ds = LiberoEpisodicDataset(
        episodes=corpus["train_episodes"],
        text_emb_map=corpus["text_emb_map"],
        window_frames=window_frames,
        num_prefix=eff_num_prefix,
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=True,
        samples_per_epoch=steps * batch_size,
        is_val=False,
    )
    val_ds = LiberoEpisodicDataset(
        episodes=corpus["val_episodes"],
        text_emb_map=corpus["text_emb_map"],
        window_frames=window_frames,
        num_prefix=eff_num_prefix,
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=False,
        is_val=True,
        val_samples_per_ep=10,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = ContextPlatonicJEPA(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        w_lex=corpus["w_lex"],
        u_act=corpus["u_act"],
        pretrained_backbone=True,
        memory_type=memory_type,
        projector_norm=projector_norm,
        use_locus_film=use_locus_film,
        actor_use_belief=eff_actor_use_belief,
        use_abs_time=eff_use_abs_time,
        mem_drop_prob=mem_drop,
    ).to(device)

    param_counts = model.count_params()
    print(
        f"[{variant}] memory={memory_type} proj_norm={projector_norm} actor_belief={eff_actor_use_belief} "
        f"abs_time={eff_use_abs_time} prefix={eff_num_prefix} amp={amp_dtype} params={param_counts}",
        flush=True,
    )

    sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-3)

    history: list[dict[str, Any]] = []
    t_start = time.time()
    model.train()
    train_iter = iter(train_loader)

    for step in range(steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = cosine_lr(step, steps, base_lr, warmup_steps=max(40, int(0.03 * steps)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        gav = batch["goal_agentview"].to(device, non_blocking=True)
        gwr = batch["goal_wrist"].to(device, non_blocking=True)
        gpr = batch["goal_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        rev_act = batch["rev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)

        p_av = batch["prefix_agentview"].to(device, non_blocking=True)
        p_wr = batch["prefix_wrist"].to(device, non_blocking=True)
        p_pr = batch["prefix_proprio"].to(device, non_blocking=True)
        p_pa = batch["prefix_prev_action"].to(device, non_blocking=True)
        p_ticks = batch["prefix_ticks"].to(device, non_blocking=True)
        p_mask = batch["prefix_mask"].to(device, non_blocking=True)
        l_ticks = batch["local_ticks"].to(device, non_blocking=True)
        l_prog = batch["local_progress"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            # 1. Pure physical visual-motor manifold (identical to V0!)
            h_seq, z_seq = model.encode_sequence(av, wr, pr)
            _, z_goal = model.encode_single(gav, gwr, gpr)
            if is_sgvem:
                z_pred, e_local, has_pred = model.compute_jepa_residuals(z_seq, act)
            else:
                z_pred = model.forward_predict(z_seq, act)
                e_local, has_pred = None, None

            loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()
            loss_reg = sadl_reg(h_seq, z_seq)["loss"]

            b_sz, t_len, d_dim = z_seq.shape
            tm1 = t_len - 1
            z_curr = z_seq[:, :-1].reshape(b_sz * tm1, d_dim)
            z_next = z_seq[:, 1:].reshape(b_sz * tm1, d_dim)
            a_curr = act[:, :-1].reshape(b_sz * tm1, -1)
            a_prev = prev_act[:, :-1].reshape(b_sz * tm1, -1)
            a_rev = rev_act[:, :-1].reshape(b_sz * tm1, -1)

            m_local = z_next - z_curr
            m_goal = (
                z_goal.detach()[:, None, :].expand(b_sz, tm1, d_dim).reshape(b_sz * tm1, d_dim) - z_curr
            ) / 5.0
            m_rev = z_curr.detach() - z_next.detach()

            # Physical inverse dynamics & bidirectional physics (pure instantaneous z_curr!)
            nll_local, mae_local = model.action_nll(z_curr, m_local, a_prev, a_curr)
            nll_goal, _ = model.action_nll(z_curr, m_goal, a_prev, a_curr)
            nll_rev, _ = model.action_nll(z_next.detach(), m_rev, a_curr, a_rev)

            # 2. Detached episodic prefix encoding + Causal Temporal Memory -> belief states s_t
            z_prefix = model.encode_prefix_detached(p_av, p_wr, p_pr, p_mask)

            # Mild anti-stall visual jitter on PAST local frames ONLY (never corrupt current z_t at index -1!)
            z_loc_in = z_seq[:, :-1]
            if is_sgvem and tm1 > 2:
                z_loc_det = z_loc_in.detach().float().clone()
                jitter_b = torch.rand(b_sz, device=device) < 0.20
                if bool(jitter_b.any()):
                    # Add tiny latent noise to past frames 0..tm1-2 to simulate closed-loop drift/hesitation
                    z_loc_det[jitter_b, :-1] = z_loc_det[jitter_b, :-1] + 0.04 * torch.randn_like(z_loc_det[jitter_b, :-1])
                z_loc_in = z_loc_det

            # Two-phase SG-VEM curriculum to prevent dead-gate collapse:
            # Phase 1 (`step < eff_gate_warmup`): keep `g_pre = 1.0` while `prefix_out_proj` warms up from 0!
            # Phase 2 (`step >= eff_gate_warmup`): release monotonic gate + ramp 2x2 A/B/C/D + margin separation.
            eff_gate_warmup = min(gate_warmup_steps, max(0, steps // 3))
            in_gate_warmup = (memory_type == "sg_vem") and (step < eff_gate_warmup)

            # Apply history dropout outside SGVEMMemory so A/B/C/D share identical active prefix mask `p_mask_eff`!
            if is_sgvem and eff_hist_drop > 0.0 and p_mask.shape[1] > 0:
                drop_pre = torch.rand(b_sz, 1, device=device) < eff_hist_drop
                p_mask_eff = p_mask & (~drop_pre)
                mem_hist_drop = 0.0
            else:
                p_mask_eff = p_mask
                mem_hist_drop = eff_hist_drop

            mem_out = model.compute_belief_states(
                z_local=z_loc_in,
                prev_act_local=prev_act[:, :-1],
                ticks_local=l_ticks[:, :-1],
                z_prefix=z_prefix,
                prev_act_prefix=p_pa,
                ticks_prefix=p_ticks,
                prefix_mask=p_mask_eff,
                e_siglip=txt,
                e_pred_local=e_local,
                has_pred_local=has_pred,
                hist_drop_prob=mem_hist_drop,
                mem_drop_prob=mem_drop if is_sgvem else None,
                force_prefix_gate=1.0 if in_gate_warmup else None,
            )
            s_curr = mem_out["s_local"].reshape(b_sz * tm1, d_dim)
            mem_delta = mem_out["mem_delta"]

            # 3. Tangent-Bundle Morphism conditioned on contextual belief state s_t
            txt_rep = txt[:, None, :].expand(b_sz, tm1, -1).reshape(b_sz * tm1, -1)
            m_hat, v_sem = model.tangent_head(s_curr, txt_rep, detach_state=False)
            t_dict = tangent_hybrid_loss(
                pred_m=m_hat,
                target_dz=m_local.detach(),
                sem_fiber=v_sem,
                w_cos=1.0,
                w_l1=2.0,
                w_norm=1.0,
                w_cka=0.6,
                w_pair=0.5,
            )

            # 4. Conditional Action Quotient coupling (Cerebellum sees pure z_curr when decoupled!)
            actor_state = s_curr if (eff_actor_use_belief and memory_type != "none") else z_curr.detach()
            nll_tan, mae_goal = model.action_nll(actor_state, m_hat, a_prev, a_curr)

            # 5. Auxiliary progress + tether + Full 2x2 A/B/C/D Counterfactual Gate Training (`sg_vem`)!
            loss_gate_safe = z_curr.sum() * 0.0
            loss_gate_sparse = z_curr.sum() * 0.0
            g_loc_mean = 0.0
            g_pre_A_mean = g_pre_B_mean = g_pre_C_mean = g_pre_D_mean = 0.0
            rho_p50_step = rho_p90_step = 0.0

            if e_local is not None:
                z_norm_step = z_seq[:, :-1].detach().float().norm(dim=-1, keepdim=True).clamp_min(1e-4)
                rho_step = (e_local[:, 1:].norm(dim=-1, keepdim=True) / z_norm_step[:, 1:]).reshape(-1)
                if rho_step.numel() > 0:
                    rho_p50_step = float(torch.quantile(rho_step, 0.50).item())
                    rho_p90_step = float(torch.quantile(rho_step, 0.90).item())

            if memory_type != "none":
                loss_prog = F.smooth_l1_loss(mem_out["progress_pred"], l_prog[:, :-1].float(), beta=0.05)
                loss_tether = mem_delta.float().square().mean()
            else:
                loss_prog = z_curr.sum() * 0.0
                loss_tether = z_curr.sum() * 0.0

            if is_sgvem:
                g_loc_mean = float(mem_out["g_loc"].detach().mean().item())
                if memory_type == "sg_vem":
                    if bool(p_mask_eff.any()) and b_sz >= 2:
                        has_p = p_mask_eff.any(dim=1)
                        # Condition A: Clean History + Normal Surprise (from main pass, exact same active mask!)
                        g_pre_A = mem_out["g_pre"][has_p]
                        g_pre_A_mean = float(g_pre_A.detach().mean().item())

                        if not in_gate_warmup:
                            ramp = min(1.0, float(step - eff_gate_warmup + 1) / float(max(1, min(200, steps // 10))))
                            # Only lightly regularize excessive gate > 0.65 (never drives gate to 0!)
                            loss_gate_sparse = ramp * (
                                0.005 * F.relu(mem_out["g_loc"].float() - 0.65).mean()
                                + 0.010 * F.relu(g_pre_A.float() - 0.65).mean()
                            )

                            # Construct corrupted prefix (50% wrong-episode, 50% stalled/noisy repeat)
                            z_pre_rolled = torch.roll(z_prefix, shifts=1, dims=0)
                            z_pre_stalled = z_prefix[:, 0:1].expand_as(z_prefix) + 0.25 * torch.randn_like(z_prefix)
                            use_stall = (torch.rand(b_sz, 1, 1, device=device) < 0.5)
                            z_pre_bad = torch.where(use_stall, z_pre_stalled, z_pre_rolled)

                            # Construct high-surprise residual (relative surprise U[0.30, 0.75])
                            z_norm = z_seq[:, :-1].detach().float().norm(dim=-1, keepdim=True).clamp_min(1e-4)
                            surp_mag = torch.empty(b_sz, tm1, 1, device=device).uniform_(0.30, 0.75)
                            e_bad = e_local + surp_mag * z_norm * F.normalize(torch.randn_like(e_local), dim=-1)
                            hp_one = torch.ones_like(has_pred)

                            # Condition B: Corrupted History + NORMAL Surprise (same z_loc_in -> ZERO jitter confounder!)
                            out_B = model.compute_belief_states(
                                z_local=z_loc_in.detach(), ticks_local=l_ticks[:, :-1], z_prefix=z_pre_bad,
                                ticks_prefix=p_ticks, prefix_mask=p_mask_eff, e_siglip=txt,
                                e_pred_local=e_local, has_pred_local=has_pred, hist_drop_prob=0.0, mem_drop_prob=0.0,
                            )
                            # Condition C: Clean History + HIGH Surprise (calibrates monotonic surprise fallback!)
                            out_C = model.compute_belief_states(
                                z_local=z_loc_in.detach(), ticks_local=l_ticks[:, :-1], z_prefix=z_prefix,
                                ticks_prefix=p_ticks, prefix_mask=p_mask_eff, e_siglip=txt,
                                e_pred_local=e_bad, has_pred_local=hp_one, hist_drop_prob=0.0, mem_drop_prob=0.0,
                            )
                            # Condition D: Corrupted History + HIGH Surprise
                            out_D = model.compute_belief_states(
                                z_local=z_loc_in.detach(), ticks_local=l_ticks[:, :-1], z_prefix=z_pre_bad,
                                ticks_prefix=p_ticks, prefix_mask=p_mask_eff, e_siglip=txt,
                                e_pred_local=e_bad, has_pred_local=hp_one, hist_drop_prob=0.0, mem_drop_prob=0.0,
                            )
                            g_pre_B = out_B["g_pre"][has_p]
                            g_pre_C = out_C["g_pre"][has_p]
                            g_pre_D = out_D["g_pre"][has_p]
                            g_pre_B_mean = float(g_pre_B.detach().mean().item())
                            g_pre_C_mean = float(g_pre_C.detach().mean().item())
                            g_pre_D_mean = float(g_pre_D.detach().mean().item())

                            # Balanced BCE on 2x2 counterfactual matrix (non-vanishing gradient, forbids dead-gate collapse!):
                            # Target g_A -> 0.75 (open yet responsive to surprise), g_B/C/D -> 0.0!
                            def _soft_bce(p: torch.Tensor, tgt: float) -> torch.Tensor:
                                pc = p.float().clamp(1e-5, 1.0 - 1e-5)
                                return -(tgt * pc.log() + (1.0 - tgt) * (1.0 - pc).log()).mean()

                            loss_gate_safe = ramp * 0.25 * (
                                1.00 * _soft_bce(g_pre_A, 0.75)
                                + 0.50 * _soft_bce(g_pre_B, 0.0)
                                + 0.25 * _soft_bce(g_pre_C, 0.0)
                                + 0.25 * _soft_bce(g_pre_D, 0.0)
                            )
                elif memory_type == "local_prefix" and bool(p_mask_eff.any()):
                    g_pre_A_mean = float(mem_out["g_pre"][p_mask_eff.any(dim=1)].detach().mean().item())

            loss = (
                loss_fwd
                + loss_reg
                + 1.0 * nll_local
                + 0.6 * nll_goal
                + 0.4 * nll_rev
                + 1.0 * t_dict["loss"]
                + 1.0 * nll_tan
                + eff_prog_weight * loss_prog
                + delta_reg * loss_tether
                + loss_gate_safe
                + loss_gate_sparse
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 0 or (step + 1) % 100 == 0 or step == steps - 1:
            elapsed = time.time() - t_start
            rec = {
                "step": step + 1,
                "loss": float(loss.detach().item()),
                "loss_fwd": float(loss_fwd.detach().item()),
                "loss_reg": float(loss_reg.detach().item()),
                "loss_prog": float(loss_prog.detach().item()),
                "mem_delta_rms": float(mem_delta.detach().float().pow(2).mean().sqrt().item()),
                "mae_local": float(mae_local.item()),
                "mae_tan": float(mae_goal.item()),
                "train_cos": float(t_dict["cos"].item()),
                "train_cka": float(t_dict["cka"].item()),
                "g_loc": round(g_loc_mean, 3),
                "g_pre_A": round(g_pre_A_mean, 3),
                "g_pre_B": round(g_pre_B_mean, 3),
                "g_pre_C": round(g_pre_C_mean, 3),
                "g_pre_D": round(g_pre_D_mean, 3),
                "rho_p50": round(rho_p50_step, 3),
                "rho_p90": round(rho_p90_step, 3),
                "lr": lr,
                "elapsed_sec": round(elapsed, 1),
            }
            history.append(rec)
            if memory_type == "sg_vem":
                gate_str = f" gL={rec['g_loc']:.2f} gP(A/B/C/D)={rec['g_pre_A']:.2f}/{rec['g_pre_B']:.2f}/{rec['g_pre_C']:.2f}/{rec['g_pre_D']:.2f} rho50/90={rec['rho_p50']:.2f}/{rec['rho_p90']:.2f}"
            elif is_sgvem:
                gate_str = f" gL={rec['g_loc']:.2f} gP={rec['g_pre_A']:.2f}"
            else:
                gate_str = ""
            print(
                f"[{variant}] step {step+1:4d}/{steps} | loss={rec['loss']:.4f} "
                f"fwd={rec['loss_fwd']:.4f} mae={rec['mae_tan']:.4f} "
                f"cos={rec['train_cos']:.3f} cka={rec['train_cka']:.3f} "
                f"prog={rec['loss_prog']:.3f} dmem={rec['mem_delta_rms']:.3f}{gate_str} ({elapsed:.1f}s)",
                flush=True,
            )

    val_metrics = evaluate_pomdp_validation(model, val_loader, device=device)
    print(f"[{variant}] VALIDATION: {json.dumps(val_metrics, indent=2)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{variant}.pt"
    config = {
        "variant": variant,
        "memory_type": memory_type,
        "projector_norm": projector_norm,
        "use_locus_film": use_locus_film,
        "actor_use_belief": eff_actor_use_belief,
        "use_abs_time": eff_use_abs_time,
        "mem_drop_prob": mem_drop,
        "num_prefix": eff_num_prefix,
        "window_frames": window_frames,
        "suites": corpus["suites"],
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "param_counts": param_counts,
    }
    torch.save(
        {
            "config": config,
            "model_state": model.state_dict(),
            "proprio_mean": corpus["proprio_mean"],
            "proprio_std": corpus["proprio_std"],
            "w_lex": corpus["w_lex"],
            "u_act": corpus["u_act"],
            "val_metrics": val_metrics,
            "history": history,
        },
        ckpt_path,
    )
    return {
        "config": config,
        "checkpoint": str(ckpt_path),
        "val_metrics": val_metrics,
        "history": history,
        "train_time_sec": round(time.time() - t_start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        type=str,
        default="v0_markov,temporal_res_skip,temporal_transformer,temporal_hybrid",
    )
    parser.add_argument("--suites", type=str, default="libero_10")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--train-demos", type=int, default=20)
    parser.add_argument("--val-demos", type=int, default=4)
    parser.add_argument("--num-prefix", type=int, default=8)
    parser.add_argument("--window-frames", type=int, default=6)
    parser.add_argument("--projector-norm", type=str, choices=["layer", "batch"], default="layer")
    parser.add_argument("--no-locus-film", action="store_true")
    parser.add_argument("--no-actor-belief", action="store_true")
    parser.add_argument("--no-abs-time", action="store_true")
    parser.add_argument("--progress-weight", type=float, default=0.15)
    parser.add_argument("--delta-reg", type=float, default=0.02)
    parser.add_argument("--hist-drop", type=float, default=0.10)
    parser.add_argument("--mem-drop", type=float, default=0.20)
    parser.add_argument("--gate-warmup-steps", type=int, default=800)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--out-dir", type=str, default="./runs_pomdp")
    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in SUITES:
            raise ValueError(f"Unknown suite {s}; expected subset of {SUITES}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen SigLIP & LIBERO suites {suites} from {args.data_root}...", flush=True)
    t0 = time.time()
    siglip = SigLIPEmbedder(device=device_str)
    corpus = load_selected_suites_corpus(
        siglip=siglip,
        suites=suites,
        train_demos_per_task=args.train_demos,
        val_demos_per_task=args.val_demos,
        extra_data_root=args.data_root,
    )
    del siglip
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"Loaded {len(corpus['train_episodes'])} train + {len(corpus['val_episodes'])} val episodes "
        f"across {len(corpus['task_catalog'])} tasks in {time.time() - t0:.1f}s",
        flush=True,
    )

    summary = {}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        res = train_variant(
            variant=variant,
            corpus=corpus,
            out_dir=out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            base_lr=args.lr,
            seed=args.seed,
            num_prefix=args.num_prefix,
            window_frames=args.window_frames,
            projector_norm=args.projector_norm,
            use_locus_film=(not args.no_locus_film),
            actor_use_belief=(not args.no_actor_belief),
            use_abs_time=(not args.no_abs_time),
            progress_weight=args.progress_weight,
            delta_reg=args.delta_reg,
            hist_drop=args.hist_drop,
            mem_drop=args.mem_drop,
            gate_warmup_steps=args.gate_warmup_steps,
            num_workers=args.num_workers,
            device_str=device_str,
        )
        summary[variant] = res
        with open(out_dir / f"train_summary_{variant}.json", "w") as f:
            json.dump({variant: res}, f, indent=2)

    with open(out_dir / "train_summary_all.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved combined summary to {out_dir / 'train_summary_all.json'}", flush=True)


if __name__ == "__main__":
    main()
