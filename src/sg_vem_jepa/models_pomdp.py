"""Context-Aware Platonic INTACT (`ContextPlatonicJEPA`) for POMDP / Long-Horizon Manipulation.

Extends `UnifiedPlatonicJEPA` with:
  1. Plug-in `EpisodicTemporalMemory` (`none`, `res_skip`, `transformer`, `hybrid`) that maps
     pure instantaneous physical states z_t -> contextual belief states s_t = sg(z_t) + Delta_mem.
  2. Configurable projector normalization (`layer` vs `batch`) addressing the multi-task
     BatchNorm1d single-channel running_var spike documented in `shot_ablation_bn_forensics.json`.
  3. Zero-re-encoding online episodic rollout (`act_direct_contextual`) preserving ~2 ms latency.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


from sg_vem_jepa.sadl_module import ARPredictor, Embedder, IntentActionActor, MLP  # type: ignore

from sg_vem_jepa.models import DualViewSpatialEncoder, StaticFrameAlignHead, TangentBundleMorphism
from sg_vem_jepa.sg_vem import FastGPUEpisodicBuffer, SGVEMMemory
from sg_vem_jepa.temporal_memory import EpisodicTemporalMemory, MemoryType, OnlineEpisodicMemoryBuffer

ExtendedMemoryType = str  # "none" | "res_skip" | "transformer" | "hybrid" | "local_visual" | "local_prefix" | "sg_vem"
SGVEM_TYPES = {"local_visual", "local_prefix", "sg_vem"}


class ContextPlatonicJEPA(nn.Module):
    """Platonic INTACT with pluggable Causal Temporal ResNet / Transformer Episodic Memory."""

    def __init__(
        self,
        proprio_dim: int = 12,
        embed_dim: int = 256,
        chunk_steps: int = 5,
        single_act_dim: int = 7,
        history_size: int = 3,
        siglip_dim: int = 768,
        fiber_rank: int = 16,
        w_lex: torch.Tensor | None = None,
        u_act: torch.Tensor | None = None,
        pretrained_backbone: bool = True,
        memory_type: ExtendedMemoryType = "transformer",
        projector_norm: str = "layer",
        use_locus_film: bool = True,
        actor_use_belief: bool = True,
        use_abs_time: bool = True,
        mem_drop_prob: float = 0.20,
    ) -> None:
        super().__init__()
        if projector_norm not in {"batch", "layer"}:
            raise ValueError(f"projector_norm must be 'batch' or 'layer', got {projector_norm}")

        self.embed_dim = embed_dim
        self.chunk_steps = chunk_steps
        self.single_act_dim = single_act_dim
        self.action_dim = chunk_steps * single_act_dim
        self.history_size = history_size
        self.memory_type = memory_type
        self.projector_norm = projector_norm
        self.actor_use_belief = actor_use_belief
        self.mem_drop_prob = float(mem_drop_prob)
        self._e_locus_cache_ref: tuple[int, torch.device] | None = None
        self._e_locus_cache_val: torch.Tensor | None = None

        norm_cls = nn.BatchNorm1d if projector_norm == "batch" else nn.LayerNorm

        self.encoder = DualViewSpatialEncoder(
            proprio_dim=proprio_dim,
            embed_dim=embed_dim,
            pretrained=pretrained_backbone,
        )
        self.projector = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=norm_cls,
        )
        self.action_encoder = Embedder(
            input_dim=self.action_dim,
            emb_dim=embed_dim,
        )
        self.predictor = ARPredictor(
            num_frames=history_size,
            depth=4,
            heads=8,
            mlp_dim=1024,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=32,
            dropout=0.05,
        )
        self.pred_proj = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=norm_cls,
        )
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=self.action_dim,
            hidden_dim=1024,
            depth=3,
            dropout=0.0,
            feature_layout="four_slot",
        )
        self.tangent_head = TangentBundleMorphism(
            siglip_dim=siglip_dim,
            latent_dim=embed_dim,
            fiber_rank=fiber_rank,
            w_lex=w_lex,
            u_act=u_act,
        )
        self.frame_head = StaticFrameAlignHead(
            siglip_dim=siglip_dim,
            latent_dim=embed_dim,
        )
        if memory_type in SGVEM_TYPES:
            self.temporal_memory: nn.Module = SGVEMMemory(
                mode=memory_type,  # type: ignore[arg-type]
                latent_dim=embed_dim,
                siglip_dim=siglip_dim,
                dropout=0.05,
                use_locus_film=use_locus_film,
                mem_drop_prob=mem_drop_prob,
            )
        else:
            self.temporal_memory = EpisodicTemporalMemory(
                memory_type=memory_type,  # type: ignore[arg-type]
                latent_dim=embed_dim,
                action_dim=self.action_dim,
                siglip_dim=siglip_dim,
                dropout=0.05,
                use_locus_film=use_locus_film,
                use_abs_time=use_abs_time,
            )

    def encode_sequence(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, T, ...] -> (h_seq [B, T, D], z_seq [B, T, D])."""
        h_seq = self.encoder(agentview, wrist, proprio)
        b, t, d = h_seq.shape
        z_seq = self.projector(h_seq.reshape(b * t, d)).reshape(b, t, d)
        return h_seq, z_seq

    def encode_single(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, ...] -> (h [B, D], z [B, D])."""
        h = self.encoder(agentview, wrist, proprio)
        z = self.projector(h)
        return h, z

    @torch.no_grad()
    def encode_prefix_detached(
        self,
        prefix_av: torch.Tensor,
        prefix_wr: torch.Tensor,
        prefix_pr: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode ONLY valid episodic prefix frames under no_grad (zero backward VRAM overhead!).

        Args:
            prefix_av, prefix_wr: [B, M, 3, H, W]
            prefix_pr: [B, M, 12]
            prefix_mask: [B, M] bool
        Returns:
            z_prefix: [B, M, D] float32 (zeros at masked positions)
        """
        b, m = prefix_mask.shape
        device = prefix_av.device
        z_out = torch.zeros(b, m, self.embed_dim, device=device, dtype=torch.float32)
        if self.memory_type == "none" or m == 0 or (not bool(prefix_mask.any())):
            return z_out

        # Only encode valid frames in eval-safe mode (avoid corrupting BN stats on prefix frames!)
        flat_mask = prefix_mask.reshape(-1)
        valid_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
        av_v = prefix_av.reshape(b * m, *prefix_av.shape[2:])[valid_idx]
        wr_v = prefix_wr.reshape(b * m, *prefix_wr.shape[2:])[valid_idx]
        pr_v = prefix_pr.reshape(b * m, prefix_pr.shape[2])[valid_idx]

        was_training = self.training
        # Keep BN in eval mode during detached prefix encoding so running stats track only active windows
        if self.projector_norm == "batch" and was_training:
            self.encoder.eval()
            self.projector.eval()
        try:
            # Chunk encoding to stay VRAM-friendly on Colab T4 (16 GB)
            chunks = []
            chunk_sz = 256
            for i in range(0, av_v.shape[0], chunk_sz):
                _, zc = self.encode_single(
                    av_v[i : i + chunk_sz],
                    wr_v[i : i + chunk_sz],
                    pr_v[i : i + chunk_sz],
                )
                chunks.append(zc.float())
            z_valid = torch.cat(chunks, dim=0)
        finally:
            if self.projector_norm == "batch" and was_training:
                self.encoder.train()
                self.projector.train()

        z_flat = z_out.view(b * m, self.embed_dim)
        z_flat[valid_idx] = z_valid
        return z_flat.view(b, m, self.embed_dim)

    def forward_predict(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Predict z_{1..T-1} from causal sliding windows of length <= history_size."""
        b, t, d = z_seq.shape
        act_emb = self.action_encoder(act_seq)
        prefix = min(self.history_size, t - 1)
        starts = list(range(t - prefix))
        contexts = torch.cat([z_seq[:, i : i + prefix] for i in starts], dim=0)
        actions = torch.cat([act_emb[:, i : i + prefix] for i in starts], dim=0)
        raw = self.predictor(contexts, actions)
        proj = self.pred_proj(raw.reshape(-1, d)).reshape_as(raw)
        windows = proj.split(b, dim=0)
        pred = torch.cat([windows[0]] + [w[:, -1:] for w in windows[1:]], dim=1)
        return pred

    def compute_jepa_residuals(
        self, z_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward predictor and return `(z_pred [B, T-1, D], e_local [B, T-1, D], has_pred [B, T-1, 1])`.

        Strictly causal alignment for `z_local = z_seq[:, :-1]`:
          - index 0: no prior step -> `e_local[:, 0] = 0`, `has_pred[:, 0] = 0`
          - indices 1..T-2: `e_local[:, t] = (z_seq[:, t] - z_pred[:, t-1]).detach()`
        """
        z_pred = self.forward_predict(z_seq, act_seq)
        b, t, d = z_seq.shape
        tm1 = t - 1
        e_local = torch.zeros(b, tm1, d, device=z_seq.device, dtype=torch.float32)
        has_pred = torch.zeros(b, tm1, 1, device=z_seq.device, dtype=torch.float32)
        if tm1 > 1:
            e_local[:, 1:] = (z_seq[:, 1:-1].float() - z_pred[:, :-1].float()).detach()
            has_pred[:, 1:] = 1.0
        return z_pred, e_local, has_pred

    def _get_e_locus(self, e_siglip: torch.Tensor | None) -> torch.Tensor | None:
        if e_siglip is None or self.memory_type == "none":
            return None
        # Fast-path cache for batch-size-1 episode rollout (avoids redundant SigLIP projection every step!)
        if (not self.training) and e_siglip.shape[0] == 1:
            key = (e_siglip.data_ptr(), e_siglip.device)
            if self._e_locus_cache_ref == key and self._e_locus_cache_val is not None:
                return self._e_locus_cache_val
            with torch.no_grad():
                e_locus, _, _ = self.tangent_head.decompose_siglip(e_siglip)
            self._e_locus_cache_ref = key
            self._e_locus_cache_val = e_locus
            return e_locus
        with torch.no_grad():
            e_locus, _, _ = self.tangent_head.decompose_siglip(e_siglip)
        return e_locus

    def make_online_buffer(
        self,
        num_prefix: int = 8,
        window_frames: int = 6,
        device: torch.device | str = "cpu",
        surprise_filter: bool = False,
    ) -> OnlineEpisodicMemoryBuffer | FastGPUEpisodicBuffer:
        """Create matching online rollout buffer (`FastGPUEpisodicBuffer` for SG-VEM family).

        Default `surprise_filter=False` matches training's uniform strided prefix sampling;
        set `surprise_filter=True` for the inference-time write-filter ablation.
        """
        if self.memory_type in SGVEM_TYPES:
            eff_prefix = num_prefix if self.memory_type in {"local_prefix", "sg_vem"} else 0
            return FastGPUEpisodicBuffer(
                num_prefix=eff_prefix,
                local_window=max(1, window_frames - 1),
                embed_dim=self.embed_dim,
                action_dim=self.action_dim,
                history_size=self.history_size,
                max_chunks=256,
                device=device,
                surprise_filter=bool(surprise_filter) and (self.memory_type in {"local_prefix", "sg_vem"}),
            )
        return OnlineEpisodicMemoryBuffer(num_prefix=num_prefix, local_window=window_frames)

    def compute_belief_states(
        self,
        z_local: torch.Tensor,
        prev_act_local: torch.Tensor | None = None,
        ticks_local: torch.Tensor | None = None,
        z_prefix: torch.Tensor | None = None,
        prev_act_prefix: torch.Tensor | None = None,
        ticks_prefix: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        e_siglip: torch.Tensor | None = None,
        hist_drop_prob: float = 0.0,
        e_pred_local: torch.Tensor | None = None,
        has_pred_local: torch.Tensor | None = None,
        mem_drop_prob: float | None = None,
        force_prefix_gate: float | None = None,
        force_local_gate: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute contextual belief states s_local [B, W, D] with polarity-invariant e_locus."""
        e_locus = self._get_e_locus(e_siglip)
        if self.memory_type in SGVEM_TYPES:
            t_loc = (
                ticks_local
                if ticks_local is not None
                else torch.arange(z_local.shape[1], device=z_local.device, dtype=torch.float32).unsqueeze(0).expand(z_local.shape[0], -1) * 5.0
            )
            return self.temporal_memory(
                z_local=z_local,
                ticks_local=t_loc,
                z_prefix=z_prefix,
                ticks_prefix=ticks_prefix,
                prefix_mask=prefix_mask,
                e_locus=e_locus,
                e_pred_local=e_pred_local,
                has_pred_local=has_pred_local,
                hist_drop_prob=hist_drop_prob,
                mem_drop_prob=mem_drop_prob,
                force_prefix_gate=force_prefix_gate,
                force_local_gate=force_local_gate,
            )
        return self.temporal_memory(
            z_local=z_local,
            prev_act_local=prev_act_local,
            ticks_local=ticks_local,
            z_prefix=z_prefix,
            prev_act_prefix=prev_act_prefix,
            ticks_prefix=ticks_prefix,
            prefix_mask=prefix_mask,
            e_locus=e_locus,
            hist_drop_prob=hist_drop_prob,
        )

    def action_nll(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        target_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_emb = self.action_encoder(prev_action[:, None, :])[:, 0]
        mean, log_std = self.intent_actor(z.float(), intent.float(), prev_emb.float())
        mean, log_std = mean.float(), log_std.float()
        tgt = target_action.float()
        gauss_nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1_term = F.smooth_l1_loss(mean, tgt, beta=0.02)
        nll = 0.25 * gauss_nll + 2.5 * l1_term
        mae = (mean - tgt).abs().mean().detach()
        return nll, mae

    @torch.inference_mode()
    def act_direct_contextual(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
        prev_action: torch.Tensor,
        e_siglip: torch.Tensor,
        memory_buffer: OnlineEpisodicMemoryBuffer | FastGPUEpisodicBuffer | None = None,
        tick: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-search contextual Direct action prediction [1, K, 7].

        Updates `memory_buffer` in-place with `(z_t, prev_action, tick)` (and JEPA forward-prediction
        surprise + clamped executed action for `FastGPUEpisodicBuffer`) so no historical image is
        ever re-encoded. Returns `(act_chunk, z_t, s_t, m_t)`.
        """
        _, z_t = self.encode_single(agentview, wrist, proprio)
        z_t = z_t.float()

        if self.memory_type == "none" or memory_buffer is None:
            s_t = z_t
        elif isinstance(memory_buffer, FastGPUEpisodicBuffer):
            # 1-step JEPA forward prediction surprise (jointly trained predictor, stop-gradiented residual!)
            if self.memory_type == "sg_vem" or memory_buffer.surprise_filter:
                pred_ctx = memory_buffer.get_predictor_context()
                if pred_ctx is not None:
                    z_ctx, a_ctx = pred_ctx
                    raw_pred = self.predictor(z_ctx, self.action_encoder(a_ctx))
                    z_hat = self.pred_proj(raw_pred[:, -1]).float()
                    e_pred = (z_t - z_hat).detach()
                    has_pred = True
                else:
                    e_pred = None
                    has_pred = False
            else:
                e_pred = None
                has_pred = False

            memory_buffer.push(z_t, prev_action, tick=tick, e_pred=e_pred, has_pred=has_pred)
            ctx = memory_buffer.get_context(device=z_t.device)
            mem_out = self.compute_belief_states(
                z_local=ctx["z_local"],
                prev_act_local=ctx["prev_act_local"],
                ticks_local=ctx["ticks_local"],
                z_prefix=ctx["z_prefix"],
                prev_act_prefix=ctx["prev_act_prefix"],
                ticks_prefix=ctx["ticks_prefix"],
                prefix_mask=ctx["prefix_mask"],
                e_siglip=e_siglip,
                e_pred_local=ctx["e_pred_local"],
                has_pred_local=ctx["has_pred_local"],
                hist_drop_prob=0.0,
                mem_drop_prob=0.0,
            )
            s_t = mem_out["s_local"][:, -1]
        else:
            memory_buffer.push(z_t, prev_action, tick=tick)
            ctx = memory_buffer.get_context(device=z_t.device)
            mem_out = self.compute_belief_states(
                z_local=ctx["z_local"],
                prev_act_local=ctx["prev_act_local"],
                ticks_local=ctx["ticks_local"],
                z_prefix=ctx["z_prefix"],
                prev_act_prefix=ctx["prev_act_prefix"],
                ticks_prefix=ctx["ticks_prefix"],
                prefix_mask=ctx["prefix_mask"],
                e_siglip=e_siglip,
                hist_drop_prob=0.0,
            )
            s_t = mem_out["s_local"][:, -1]  # Latest step contextual belief state [1, D]

        m_t, _ = self.tangent_head(s_t, e_siglip, detach_state=True)
        prev_emb = self.action_encoder(prev_action[:, None, :].float())[:, 0]
        actor_state = s_t if (self.actor_use_belief and self.memory_type != "none") else z_t
        act_flat = self.intent_actor.action_mean(actor_state.float(), m_t.float(), prev_emb.float())
        act_chunk = act_flat.view(-1, self.chunk_steps, self.single_act_dim).clamp(-1.0, 1.0)

        if isinstance(memory_buffer, FastGPUEpisodicBuffer):
            memory_buffer.push_executed_step(z_t, act_chunk.reshape(1, -1))

        return act_chunk, z_t, s_t, m_t

    def count_params(self) -> dict[str, float]:
        total = sum(p.numel() for p in self.parameters()) / 1e6
        mem = sum(p.numel() for p in self.temporal_memory.parameters()) / 1e6
        active = (
            sum(p.numel() for p in self.encoder.parameters())
            + sum(p.numel() for p in self.projector.parameters())
            + sum(p.numel() for p in self.action_encoder.parameters())
            + sum(p.numel() for p in self.intent_actor.parameters())
            + sum(p.numel() for p in self.tangent_head.parameters())
            + sum(p.numel() for p in self.temporal_memory.parameters())
        ) / 1e6
        return {
            "total_m": round(total, 3),
            "memory_m": round(mem, 3),
            "active_inference_m": round(active, 3),
        }
