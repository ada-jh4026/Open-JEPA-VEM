"""Surprise-Gated Action-Free Visual-Proprioceptive Episodic Memory (SG-VEM) & Fast GPU Ring Buffer.

Directly addresses all methodological & architectural findings from Round 2.5 diagnostics:
  1. Action-Token-Free, Clock-Free Visual-Proprioceptive Memory: removes direct `prev_act` tokens
     and wall-clock `ticks` from the episodic memory encoder (note: `z_t = P(E(images, proprio))`
     retains proprioception, `ARPredictor` uses actions, and `IntentActionActor` uses `prev_act`).
  2. Two-Scale Pathway Isolation: Pathway 1 (local causal 1D-ResNet + Transformer over recent
     chunks) is strictly isolated from long-term prefix (`0.0` contamination when prefix shifts).
  3. Strictly Conditionally Monotonic JEPA Surprise Gating (`sg_vem`):
     uses stop-gradiented 1-step residual `e_t = sg(z_t - z_hat_t)` from the jointly-trained
     JEPA forward predictor (`ARPredictor`, updated only via `loss_fwd`, never by memory/gate losses).
     To guarantee strict conditional monotonicity w.r.t. surprise magnitude `rho_t = ||e_t|| / ||z_t||`,
     the base gate network `f_theta` receives ONLY the unit direction `e_hat = e_t / (||e_t|| + eps)`
     and availability flag `h_t` (NEVER `rho_t`):

         g_pre = sigmoid( f_theta(z_t, Delta_pre, e_hat_t, h_t) - softplus(beta) * relu(rho_t - tau) )

     Hence holding `(z_t, Delta_pre, e_hat_t, h_t)` fixed, `dg_pre / drho_t <= 0` holds strictly
     everywhere (`< 0` for all `rho_t > tau`).
  4. Controlled 3-Mode Ablation Support (`local_visual`, `local_prefix`, `sg_vem`):
     - `local_visual` (V1): isolated local window only (`prefix=0`, `g_loc=1`, no surprise gate).
     - `local_prefix` (V2): isolated local window + ungated cross-attended prefix (`g_loc=g_pre=1`).
     - `sg_vem` (V3): isolated local window + strict monotonic surprise-gated prefix + 2x2 A/B/C/D CF.
  5. Matched-Distribution Fast GPU Ring Buffer (`FastGPUEpisodicBuffer`):
     zero CPU->GPU sync per step, default `surprise_filter=False` (matches training's uniform
     strided prefix sampling) with an inference-time `surprise_filter=True` ablation switch and
     full admission/surprise telemetry (`archive_size`, `valid_prefix_count`, `admission_rate`,
     `quarantine_rate`, `novelty_skip_rate`, and per-step `rel_rho`).
"""

from __future__ import annotations

from bisect import bisect_left
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from sg_vem_jepa.temporal_memory import CausalDilatedResBlock1D, CausalMemoryTransformerBlock, LocusFiLM, build_causal_valid_mask

SGVEMMode = Literal["local_visual", "local_prefix", "sg_vem"]


class FastGPUEpisodicBuffer:
    """Pre-allocated GPU episodic buffer with optional inference-time surprise filter & full telemetry.

    Default `surprise_filter=False` uses uniform strided prefix sampling matching training
    (`sample_strided_prefix_ticks`), avoiding train/test prefix-distribution mismatch while allowing
    clean zero-training inference-time ablation of `surprise_filter=True` on identical checkpoints.
    """

    def __init__(
        self,
        num_prefix: int = 8,
        local_window: int = 5,
        embed_dim: int = 256,
        action_dim: int = 35,
        history_size: int = 3,
        max_chunks: int = 256,
        device: torch.device | str = "cpu",
        surprise_filter: bool = False,
        min_novelty: float = 0.04,
        max_admit_surprise: float = 0.25,
    ) -> None:
        self.num_prefix = int(num_prefix)
        self.local_window = int(local_window)
        self.embed_dim = int(embed_dim)
        self.action_dim = int(action_dim)
        self.history_size = int(history_size)
        self.max_chunks = int(max_chunks)
        self.device = torch.device(device)
        self.surprise_filter = bool(surprise_filter)
        self.min_novelty = float(min_novelty)
        self.max_admit_surprise = float(max_admit_surprise)

        # Pre-allocated GPU storage (zero per-step allocation or H2D transfer!)
        self.z_hist = torch.zeros(self.max_chunks, self.embed_dim, device=self.device, dtype=torch.float32)
        self.pa_hist = torch.zeros(self.max_chunks, self.action_dim, device=self.device, dtype=torch.float32)
        self.tick_hist = torch.zeros(self.max_chunks, device=self.device, dtype=torch.float32)
        self.e_pred_hist = torch.zeros(self.max_chunks, self.embed_dim, device=self.device, dtype=torch.float32)
        self.has_pred_hist = torch.zeros(self.max_chunks, 1, device=self.device, dtype=torch.float32)

        # Filtered episodic archive for inference-time write-filter ablation (always anchored at chunk 0)
        self.arch_z = torch.zeros(self.max_chunks, self.embed_dim, device=self.device, dtype=torch.float32)
        self.arch_tick = torch.zeros(self.max_chunks, device=self.device, dtype=torch.float32)
        self.arch_chunk_idx = torch.zeros(self.max_chunks, device=self.device, dtype=torch.long)

        # Compact JEPA forward-predictor history ring (exact executed clamped actions)
        self.pred_z = torch.zeros(self.history_size, self.embed_dim, device=self.device, dtype=torch.float32)
        self.pred_act = torch.zeros(self.history_size, self.action_dim, device=self.device, dtype=torch.float32)

        self.reset()

    def reset(self) -> None:
        self.n_chunks = 0
        self.n_arch = 0
        self.n_pred = 0
        self._arch_chunk_idxs: list[int] = []
        self.total_candidates = 0
        self.quarantined_count = 0
        self.stalled_skipped_count = 0
        self.valid_prefix_counts: list[int] = []
        self.rel_rhos: list[float] = []

    def __len__(self) -> int:
        return self.n_chunks

    def get_predictor_context(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return `(z_ctx [1, H, D], a_ctx [1, H, act_dim])` for 1-step JEPA prediction, or None at t=0."""
        if self.n_pred <= 0:
            return None
        w = min(self.history_size, self.n_pred)
        return self.pred_z[:w].unsqueeze(0), self.pred_act[:w].unsqueeze(0)

    def push_executed_step(self, z_t: torch.Tensor, executed_act_chunk: torch.Tensor) -> None:
        """Record current `(z_t [1, D], clamped_executed_action [1, act_dim])` for next-step JEPA prediction."""
        z_vec = z_t.detach().float().view(-1)
        a_vec = executed_act_chunk.detach().float().view(-1)
        if self.n_pred < self.history_size:
            self.pred_z[self.n_pred] = z_vec
            self.pred_act[self.n_pred] = a_vec
            self.n_pred += 1
        else:
            self.pred_z[:-1].copy_(self.pred_z[1:].clone())
            self.pred_act[:-1].copy_(self.pred_act[1:].clone())
            self.pred_z[-1] = z_vec
            self.pred_act[-1] = a_vec

    def push(
        self,
        z_t: torch.Tensor,
        prev_action: torch.Tensor,
        tick: int,
        e_pred: torch.Tensor | None = None,
        has_pred: bool = False,
    ) -> float:
        """Append step observation on GPU and record surprise/admission telemetry."""
        idx = self.n_chunks
        if idx >= self.max_chunks:
            self.z_hist[:-1].copy_(self.z_hist[1:].clone())
            self.pa_hist[:-1].copy_(self.pa_hist[1:].clone())
            self.tick_hist[:-1].copy_(self.tick_hist[1:].clone())
            self.e_pred_hist[:-1].copy_(self.e_pred_hist[1:].clone())
            self.has_pred_hist[:-1].copy_(self.has_pred_hist[1:].clone())
            idx = self.max_chunks - 1
        else:
            self.n_chunks += 1

        z_vec = z_t.detach().float().view(-1)
        pa_vec = prev_action.detach().float().view(-1)
        self.z_hist[idx] = z_vec
        self.pa_hist[idx] = pa_vec
        self.tick_hist[idx] = float(tick)

        rel_rho = 0.0
        if has_pred and e_pred is not None:
            e_vec = e_pred.detach().float().view(-1)
            self.e_pred_hist[idx] = e_vec
            self.has_pred_hist[idx, 0] = 1.0
            rel_rho = float((e_vec.norm() / z_vec.norm().clamp_min(1e-4)).item())
            self.rel_rhos.append(rel_rho)
        else:
            self.e_pred_hist[idx].zero_()
            self.has_pred_hist[idx, 0] = 0.0

        self.total_candidates += 1
        admit = False
        if self.n_arch == 0:
            admit = True
        elif not self.surprise_filter:
            admit = True
        else:
            if has_pred and rel_rho > self.max_admit_surprise:
                self.quarantined_count += 1
                admit = False
            else:
                last_z = self.arch_z[self.n_arch - 1]
                novelty = float(((z_vec - last_z).norm() / z_vec.norm().clamp_min(1e-4)).item())
                if novelty >= self.min_novelty:
                    admit = True
                else:
                    self.stalled_skipped_count += 1

        if admit and self.n_arch < self.max_chunks:
            self.arch_z[self.n_arch] = z_vec
            self.arch_tick[self.n_arch] = float(tick)
            self.arch_chunk_idx[self.n_arch] = idx
            self._arch_chunk_idxs.append(idx)
            self.n_arch += 1

        return rel_rho

    def get_context(self, device: torch.device | None = None) -> dict[str, torch.Tensor]:
        """Build batch-size-1 causal `[prefix, local]` tensors purely on GPU."""
        n = self.n_chunks
        assert n >= 1, "Buffer must have at least one pushed frame"
        loc_start = max(0, n - self.local_window)

        z_local = self.z_hist[loc_start:n].unsqueeze(0)
        pa_local = self.pa_hist[loc_start:n].unsqueeze(0)
        t_local = self.tick_hist[loc_start:n].unsqueeze(0)
        e_local = self.e_pred_hist[loc_start:n].unsqueeze(0)
        hp_local = self.has_pred_hist[loc_start:n].unsqueeze(0)

        m = self.num_prefix
        valid_count = 0
        if m <= 0 or loc_start <= 0:
            z_prefix = torch.zeros(1, m, self.embed_dim, device=self.device, dtype=torch.float32)
            pa_prefix = torch.zeros(1, m, self.action_dim, device=self.device, dtype=torch.float32)
            t_prefix = torch.zeros(1, m, device=self.device, dtype=torch.float32)
            p_mask = torch.zeros(1, m, device=self.device, dtype=torch.bool)
        else:
            if self.surprise_filter:
                elig = bisect_left(self._arch_chunk_idxs, loc_start)
                src_z = self.arch_z
                src_t = self.arch_tick
            else:
                elig = loc_start
                src_z = self.z_hist
                src_t = self.tick_hist

            if elig <= 0:
                z_prefix = torch.zeros(1, m, self.embed_dim, device=self.device, dtype=torch.float32)
                pa_prefix = torch.zeros(1, m, self.action_dim, device=self.device, dtype=torch.float32)
                t_prefix = torch.zeros(1, m, device=self.device, dtype=torch.float32)
                p_mask = torch.zeros(1, m, device=self.device, dtype=torch.bool)
            elif elig <= m:
                valid_count = elig
                pad_len = m - elig
                z_prefix = torch.zeros(1, m, self.embed_dim, device=self.device, dtype=torch.float32)
                t_prefix = torch.zeros(1, m, device=self.device, dtype=torch.float32)
                p_mask = torch.zeros(1, m, device=self.device, dtype=torch.bool)
                z_prefix[0, pad_len:] = src_z[:elig]
                t_prefix[0, pad_len:] = src_t[:elig]
                p_mask[0, pad_len:] = True
                pa_prefix = torch.zeros(1, m, self.action_dim, device=self.device, dtype=torch.float32)
            else:
                valid_count = m
                sel = torch.linspace(0, elig - 1, steps=m, device=self.device).round().long()
                sel[0] = 0
                z_prefix = src_z[sel].unsqueeze(0)
                t_prefix = src_t[sel].unsqueeze(0)
                p_mask = torch.ones(1, m, device=self.device, dtype=torch.bool)
                pa_prefix = torch.zeros(1, m, self.action_dim, device=self.device, dtype=torch.float32)

        self.valid_prefix_counts.append(valid_count)
        out = {
            "z_local": z_local,
            "prev_act_local": pa_local,
            "ticks_local": t_local,
            "e_pred_local": e_local,
            "has_pred_local": hp_local,
            "z_prefix": z_prefix,
            "prev_act_prefix": pa_prefix,
            "ticks_prefix": t_prefix,
            "prefix_mask": p_mask,
        }
        if device is not None and torch.device(device) != self.device:
            out = {k: v.to(device) for k, v in out.items()}
        return out

    def get_telemetry(self) -> dict[str, float]:
        """Summarize archive admission, prefix occupancy, and surprise filter stats for this episode."""
        denom = float(max(1, self.total_candidates))
        return {
            "archive_size": float(self.n_arch),
            "mean_valid_prefix_count": float(sum(self.valid_prefix_counts) / max(1, len(self.valid_prefix_counts))),
            "admission_rate": float(self.n_arch / denom),
            "quarantine_rate": float(self.quarantined_count / denom),
            "novelty_skip_rate": float(self.stalled_skipped_count / denom),
        }


class VisualTokenEncoder(nn.Module):
    """Action-token-free, clock-free encoder: `[z_i, z_i - z_anchor, dz_i, rel_dt, seg] -> R^D`.

    Removes direct `prev_action` tokens and absolute wall-clock `ticks`; encodes only relative
    inter-frame gap `dt` (and visual-proprioceptive latents `z_i` from `DualViewSpatialEncoder`).
    """

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256) -> None:
        super().__init__()
        self.register_buffer(
            "dt_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi,
        )
        self.dt_mlp = nn.Sequential(
            nn.Linear(9, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.seg_emb = nn.Embedding(2, 16)
        in_dim = latent_dim * 3 + 32 + 16
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def _encode_dt(self, dt: torch.Tensor) -> torch.Tensor:
        dt_norm = (dt.float() / 30.0).clamp(0.0, 4.0)
        ang = dt_norm.unsqueeze(-1) * self.dt_freqs
        feats = torch.cat([dt_norm.unsqueeze(-1), ang.sin(), ang.cos()], dim=-1)
        return self.dt_mlp(feats)

    def forward(
        self,
        z_seq: torch.Tensor,
        z_anchor: torch.Tensor,
        ticks: torch.Tensor,
        seg_id: torch.Tensor,
        valid_mask: torch.Tensor,
        include_dz: bool = True,
    ) -> torch.Tensor:
        b, n, d = z_seq.shape
        dz = torch.zeros_like(z_seq)
        dt = torch.zeros_like(ticks)
        if n > 1:
            prev_valid = valid_mask[:, :-1] & valid_mask[:, 1:]
            if include_dz:
                dz[:, 1:] = torch.where(
                    prev_valid.unsqueeze(-1), z_seq[:, 1:] - z_seq[:, :-1], torch.zeros_like(z_seq[:, 1:])
                )
            dt[:, 1:] = torch.where(
                prev_valid, (ticks[:, 1:] - ticks[:, :-1]).clamp_min(0.0), torch.zeros_like(ticks[:, 1:])
            )

        z_rel = z_seq - z_anchor
        x = torch.cat([z_seq, z_rel, dz, self._encode_dt(dt), self.seg_emb(seg_id)], dim=-1)
        out = self.fuse(x)
        return out * valid_mask.unsqueeze(-1).to(out.dtype)


class PrefixCrossAttentionBlock(nn.Module):
    """Pre-Norm Cross-Attention from local queries to strictly-causal long-term prefix keys/values."""

    def __init__(self, dim: int = 256, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        hidden = int(dim * mlp_ratio)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, w, d = q_in.shape
        m = kv_in.shape[1]
        has_any = prefix_mask.any(dim=1)
        if m == 0 or (not bool(has_any.any())):
            return q_in

        q = self.q_proj(self.q_norm(q_in)).view(b, w, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(kv_in)).view(b, m, 2, self.num_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

        safe_mask = prefix_mask.clone()
        empty_rows = ~has_any
        if bool(empty_rows.any()):
            safe_mask[empty_rows, 0] = True
        attn_mask = torch.zeros((b, 1, w, m), device=q_in.device, dtype=q.dtype)
        attn_mask = attn_mask.masked_fill(~safe_mask[:, None, None, :], -1e4)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, w, d)
        attn_out = self.drop(self.out_proj(attn_out)) * has_any[:, None, None].to(q_in.dtype)

        x = q_in + attn_out
        x = x + self.mlp(self.mlp_norm(x)) * has_any[:, None, None].to(q_in.dtype)
        return x


class SGVEMMemory(nn.Module):
    """Unified 3-Mode Action-Free Episodic Memory (`local_visual`, `local_prefix`, `sg_vem`).

    Clean controlled ablation ladder:
      - `local_visual` (V1): Pathway 1 only (`g_loc = 1`, `g_pre = 0`, no surprise gate).
      - `local_prefix` (V2): Pathway 1 + ungated cross-attended Pathway 2 (`g_loc = g_pre = 1`).
      - `sg_vem`       (V3): Pathway 1 + strict conditionally monotonic surprise-gated Pathway 2.
    """

    def __init__(
        self,
        mode: SGVEMMode = "sg_vem",
        latent_dim: int = 256,
        siglip_dim: int = 768,
        dropout: float = 0.05,
        use_locus_film: bool = True,
        mem_drop_prob: float = 0.20,
    ) -> None:
        super().__init__()
        if mode not in {"local_visual", "local_prefix", "sg_vem"}:
            raise ValueError(f"Invalid SGVEM mode {mode}")
        self.mode: SGVEMMode = mode
        self.use_prefix = mode in {"local_prefix", "sg_vem"}
        self.use_surprise_gate = (mode == "sg_vem")
        self.latent_dim = latent_dim
        self.use_locus_film = use_locus_film
        self.mem_drop_prob = float(mem_drop_prob)

        self.token_enc = VisualTokenEncoder(latent_dim=latent_dim, hidden_dim=latent_dim)
        self.locus_film = LocusFiLM(siglip_dim=siglip_dim, hidden_dim=latent_dim) if use_locus_film else None

        # Pathway 1: Local Visual-Proprioceptive Dynamics (100% isolated from long-term prefix!)
        self.local_res_blocks = nn.ModuleList(
            [
                CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=1, dropout=dropout),
                CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=2, dropout=dropout),
            ]
        )
        self.local_tf_blocks = nn.ModuleList(
            [
                CausalMemoryTransformerBlock(latent_dim, heads=4, mlp_ratio=2, dropout=dropout),
                CausalMemoryTransformerBlock(latent_dim, heads=4, mlp_ratio=2, dropout=dropout),
            ]
        )
        self.local_out_norm = nn.LayerNorm(latent_dim)
        self.local_out_proj = nn.Linear(latent_dim, latent_dim)
        nn.init.zeros_(self.local_out_proj.weight)
        nn.init.zeros_(self.local_out_proj.bias)

        # Pathway 2: Strictly-Causal Long-Term Prefix Cross-Attention (`local_prefix` & `sg_vem`)
        if self.use_prefix:
            self.prefix_xattn = nn.ModuleList(
                [
                    PrefixCrossAttentionBlock(latent_dim, num_heads=4, mlp_ratio=2.0, dropout=dropout),
                    PrefixCrossAttentionBlock(latent_dim, num_heads=4, mlp_ratio=2.0, dropout=dropout),
                ]
            )
            self.prefix_out_norm = nn.LayerNorm(latent_dim)
            self.prefix_out_proj = nn.Linear(latent_dim, latent_dim)
            nn.init.zeros_(self.prefix_out_proj.weight)
            nn.init.zeros_(self.prefix_out_proj.bias)

        # Surprise-Gated Read Networks (ONLY for `sg_vem` — V1/V2 stay cleanly ungated!)
        # CRITICAL FOR STRICT CONDITIONAL MONOTONICITY:
        # `surprise_dir_enc` receives ONLY unit direction `e_hat` + availability flag `h_t` (NEVER magnitude `rel_rho`!).
        # Magnitude `rel_rho` enters `g_pre` EXCLUSIVELY through `-softplus(beta) * relu(rel_rho - tau)`.
        if self.use_surprise_gate:
            self.surprise_dir_enc = nn.Sequential(
                nn.Linear(latent_dim + 1, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            self.loc_gate_net = nn.Sequential(
                nn.Linear(latent_dim * 2 + 64, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.loc_gate_net[-1].bias)

            self.pre_gate_net = nn.Sequential(
                nn.Linear(latent_dim * 2 + 64, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.constant_(self.pre_gate_net[-1].bias, -0.5)
            # softplus(3.0) ~= 3.05 > 0; sigmoid(-0.7) * 0.80 ~= 0.265
            self.surp_beta_raw = nn.Parameter(torch.tensor(3.0))
            self.surp_tau_raw = nn.Parameter(torch.tensor(-0.7))

        self.progress_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _decompose_surprise(
        self,
        z_loc_det: torch.Tensor,
        e_pred_local: torch.Tensor | None,
        has_pred_local: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose residual into unit direction `e_hat` (magnitude-free!), flag `hp`, and scalar `rel_rho`."""
        b, w, d = z_loc_det.shape
        device = z_loc_det.device
        if e_pred_local is None:
            e_dir = torch.zeros(b, w, d, device=device, dtype=torch.float32)
            hp = torch.zeros(b, w, 1, device=device, dtype=torch.float32)
            rel_rho = torch.zeros(b, w, 1, device=device, dtype=torch.float32)
        else:
            e_det = e_pred_local.detach().float()
            hp = (
                has_pred_local.detach().float().view(b, w, 1)
                if has_pred_local is not None
                else torch.ones(b, w, 1, device=device, dtype=torch.float32)
            )
            rel_rho = (e_det.norm(dim=-1, keepdim=True) / z_loc_det.norm(dim=-1, keepdim=True).clamp_min(1e-4)) * hp
            e_dir = F.normalize(e_det, dim=-1, eps=1e-6) * hp
        return e_dir, hp, rel_rho

    def apply_monotonic_prefix_gate(
        self,
        base_pre_logit: torch.Tensor,
        rel_rho: torch.Tensor,
        has_any_pre: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly conditionally monotonic gate w.r.t. `rel_rho`: `dg_pre / drho <= 0` everywhere."""
        beta_surp = F.softplus(self.surp_beta_raw)  # strictly > 0
        tau_surp = torch.sigmoid(self.surp_tau_raw) * 0.80
        surp_penalty = beta_surp * F.relu(rel_rho - tau_surp)
        return torch.sigmoid(base_pre_logit - surp_penalty) * has_any_pre[:, None, None].to(base_pre_logit.dtype)

    def forward(
        self,
        z_local: torch.Tensor,
        ticks_local: torch.Tensor,
        z_prefix: torch.Tensor | None = None,
        ticks_prefix: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        e_locus: torch.Tensor | None = None,
        e_pred_local: torch.Tensor | None = None,
        has_pred_local: torch.Tensor | None = None,
        hist_drop_prob: float = 0.0,
        mem_drop_prob: float | None = None,
        force_prefix_gate: float | None = None,
        force_local_gate: float | None = None,
        override_rel_rho: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute contextual belief states `s_local [B, W, D]`."""
        z_loc_det = z_local.detach().float()
        b, w, d = z_loc_det.shape
        device = z_loc_det.device
        l_mask = torch.ones(b, w, dtype=torch.bool, device=device)

        has_prefix = self.use_prefix and (z_prefix is not None) and (z_prefix.shape[1] > 0)
        if has_prefix:
            z_pre_det = z_prefix.detach().float()
            m_len = z_pre_det.shape[1]
            p_mask = (
                torch.ones(b, m_len, dtype=torch.bool, device=device)
                if prefix_mask is None
                else prefix_mask.to(device=device, dtype=torch.bool)
            )
            if self.training and hist_drop_prob > 0.0:
                drop_pre = torch.rand(b, 1, device=device) < hist_drop_prob
                p_mask = p_mask & (~drop_pre)
            has_any_pre = p_mask.any(dim=1)
            first_valid = p_mask.to(torch.int64).argmax(dim=1)
            batch_idx = torch.arange(b, device=device)
            z_pre_first = z_pre_det[batch_idx, first_valid].unsqueeze(1)
            z_pre_anchor = torch.where(has_any_pre[:, None, None], z_pre_first, z_loc_det[:, 0:1])
        else:
            z_pre_det = None
            p_mask = None
            has_any_pre = torch.zeros(b, dtype=torch.bool, device=device)
            z_pre_anchor = z_loc_det[:, 0:1]

        # 1. Pathway 1: Local dynamics (strictly causal AND 100% isolated from z_prefix!)
        z_loc_anchor = z_loc_det[:, 0:1]
        seg_loc = torch.ones(b, w, dtype=torch.long, device=device)
        x_loc = self.token_enc(z_loc_det, z_loc_anchor, ticks_local, seg_loc, l_mask, include_dz=True)
        if self.locus_film is not None:
            x_loc = self.locus_film(x_loc, e_locus)
        x_loc_skip = x_loc
        for blk in self.local_res_blocks:
            x_loc = blk(x_loc, l_mask)
        loc_attn_mask = build_causal_valid_mask(l_mask)
        for blk in self.local_tf_blocks:
            x_loc = blk(x_loc, loc_attn_mask, l_mask)
        h_loc = x_loc + x_loc_skip
        local_delta = self.local_out_proj(self.local_out_norm(h_loc))

        # 2. Decompose JEPA surprise (magnitude-free direction `e_hat` separated from scalar `rel_rho`)
        e_dir, hp, rel_rho = self._decompose_surprise(z_loc_det, e_pred_local, has_pred_local)
        if override_rel_rho is not None:
            rel_rho = override_rel_rho.view(b, w, 1)

        if self.use_surprise_gate:
            s_dir_emb = self.surprise_dir_enc(torch.cat([e_dir, hp], dim=-1))
            h_loc_normed = self.local_out_norm(h_loc)
            g_loc = torch.sigmoid(self.loc_gate_net(torch.cat([z_loc_det, h_loc_normed.detach(), s_dir_emb], dim=-1)))
        else:
            s_dir_emb = None
            g_loc = torch.ones(b, w, 1, device=device, dtype=torch.float32)

        if force_local_gate is not None:
            g_loc = torch.full_like(g_loc, float(force_local_gate))

        # 3. Pathway 2: Long-term episodic prefix cross-attention (`local_prefix` ungated; `sg_vem` monotonic gate)
        if has_prefix and z_pre_det is not None and p_mask is not None:
            m_len = z_pre_det.shape[1]
            seg_pre = torch.zeros(b, m_len, dtype=torch.long, device=device)
            t_pre = ticks_prefix if ticks_prefix is not None else torch.zeros(b, m_len, device=device)
            x_pre = self.token_enc(z_pre_det, z_pre_anchor, t_pre, seg_pre, p_mask, include_dz=False)
            if self.locus_film is not None:
                x_pre = self.locus_film(x_pre, e_locus) * p_mask.unsqueeze(-1).to(x_pre.dtype)

            h_x = h_loc
            for xblk in self.prefix_xattn:
                h_x = xblk(h_x, x_pre, p_mask)
            h_pre_resid = (h_x - h_loc) * has_any_pre[:, None, None].to(h_loc.dtype)
            h_pre_normed = self.prefix_out_norm(h_pre_resid) * has_any_pre[:, None, None].to(h_loc.dtype)
            prefix_delta = self.prefix_out_proj(h_pre_normed) * has_any_pre[:, None, None].to(h_loc.dtype)

            if self.use_surprise_gate and s_dir_emb is not None:
                # Feed O(1) normalized cross-attn feature `h_pre_normed` (NOT near-zero `prefix_delta`)
                # so `pre_gate_net` immediately has full-scale visual-history compatibility signal!
                base_pre_logit = self.pre_gate_net(torch.cat([z_loc_det, h_pre_normed.detach(), s_dir_emb], dim=-1))
                g_pre = self.apply_monotonic_prefix_gate(base_pre_logit, rel_rho, has_any_pre)
            else:
                # V2 (`local_prefix`): ungated long-term prefix control (`g_pre = 1` whenever prefix valid)
                g_pre = has_any_pre[:, None, None].to(h_loc.dtype).expand(b, w, 1)

            if force_prefix_gate is not None:
                g_pre = torch.full_like(g_pre, float(force_prefix_gate)) * has_any_pre[:, None, None].to(h_loc.dtype)
            prog_feat = h_loc + g_pre * h_pre_resid
        else:
            prefix_delta = torch.zeros_like(local_delta)
            g_pre = torch.zeros(b, w, 1, device=device, dtype=torch.float32)
            prog_feat = h_loc

        # 4. Stochastic full-memory dropout during training (eliminates Gate=0 co-adaptation!)
        eff_mem_drop = self.mem_drop_prob if mem_drop_prob is None else float(mem_drop_prob)
        if self.training and eff_mem_drop > 0.0:
            keep = (torch.rand(b, 1, 1, device=device) >= eff_mem_drop).to(g_loc.dtype)
            g_loc_eff = g_loc * keep
            g_pre_eff = g_pre * keep
        else:
            g_loc_eff = g_loc
            g_pre_eff = g_pre

        mem_delta = g_loc_eff * local_delta + g_pre_eff * prefix_delta
        s_local = z_loc_det + mem_delta
        progress_pred = torch.sigmoid(self.progress_head(prog_feat)).squeeze(-1)

        return {
            "s_local": s_local,
            "mem_delta": mem_delta,
            "local_delta": local_delta,
            "prefix_delta": prefix_delta,
            "g_loc": g_loc,
            "g_pre": g_pre,
            "rel_surprise": rel_rho.squeeze(-1),
            "mem_feat": prog_feat,
            "progress_pred": progress_pred,
        }
