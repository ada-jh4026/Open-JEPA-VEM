"""Temporal Memory Modules for Solving POMDP Subgoal Aliasing in Platonic INTACT.

Provides four strictly causal, drop-in episodic memory heads that turn instantaneous
visual-motor JEPA latents z_t in M_z into contextual belief states:

    s_t = sg(z_t) + Delta_mem(sg(z_{<=t}), a_{<t}, e_locus(u))

Key invariants preserved by construction:
  1. Pure Physical Manifold: z_t is stop-gradiented before entering temporal memory,
     preventing language/task-stage losses from collapsing visual geometry.
  2. Exact Zero-Init Residual Skip: Final projection is zero-initialized (ControlNet /
     DiT style), so at step 0 s_t == z_t identically while receiving immediate nonzero
     per-dimension gradients on step 1.
  3. Exact Odd-Symmetry Preservation: Optional language conditioning uses ONLY the
     polarity-invariant object/spatial locus e_locus(u) = (I - Pi_A) e(u), never v_dir
     or gamma_tempo, keeping verb reversal m(-v_dir) == -m(v_dir) algebraically exact.
  4. Strict Training/Online Consistency: Shared deterministic episodic keyframe indexing
     ensures online MuJoCo rollouts construct the exact same prefix + local sequence
     without re-encoding historical RGB frames.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MemoryType = Literal["none", "res_skip", "transformer", "hybrid"]


def sample_episodic_prefix_indices(
    t0: int,
    num_prefix: int,
    jitter: bool = False,
    rng: np.random.RandomState | np.random.Generator | None = None,
) -> tuple[list[int], list[bool]]:
    """Deterministically (or with bounded causal jitter) sample up to `num_prefix`
    historical frame indices strictly before `t0`, always anchored at tick 0.

    Returns:
        indices: length `num_prefix` list of valid non-decreasing frame ticks in [0, max(0, t0-1)].
        valid_mask: length `num_prefix` list of bools (True for active prefix slots).
    """
    if num_prefix <= 0:
        return [], []
    if t0 <= 0:
        return [0] * num_prefix, [False] * num_prefix

    if t0 <= num_prefix:
        # Fewer historical frames than slots: LEFT-pad False slots so valid prefix tokens
        # sit contiguously right before the local window (crucial for causal 1D ResNet convs!).
        pad_len = num_prefix - t0
        raw = list(range(t0))
        valid = [False] * pad_len + [True] * t0
        padded = [0] * pad_len + raw
        return padded, valid

    # Evenly spaced keyframes across [0, t0 - 1], always anchored at frame 0
    base = np.linspace(0, t0 - 1, num=num_prefix)
    idxs = np.round(base).astype(int)
    idxs[0] = 0

    if jitter and num_prefix > 2:
        if rng is None:
            rng = np.random
        max_gap = max(1, (t0 - 1) // max(1, num_prefix - 1))
        radius = min(3, max(1, max_gap // 2))
        for k in range(1, num_prefix):
            lo = int(idxs[k - 1])
            hi = int(idxs[k + 1]) if k + 1 < num_prefix else (t0 - 1)
            delta = int(rng.randint(-radius, radius + 1)) if hasattr(rng, "randint") else int(rng.integers(-radius, radius + 1))
            idxs[k] = int(np.clip(idxs[k] + delta, lo, hi))

    # Enforce strict non-decreasing causal order inside [0, t0 - 1]
    idxs = np.maximum.accumulate(np.clip(idxs, 0, t0 - 1))
    return [int(x) for x in idxs], [True] * num_prefix


def sample_strided_prefix_ticks(
    t0: int,
    stride: int,
    num_prefix: int,
    jitter: bool = False,
    rng: np.random.RandomState | np.random.Generator | None = None,
) -> tuple[list[int], list[bool]]:
    """Sample up to `num_prefix` chunk-aligned historical ticks strictly before `t0`.

    Matches `OnlineEpisodicMemoryBuffer` bit-for-bit: online rollout caches one latent
    per replanning chunk (every `stride` ticks starting at tick 0), so sampling from
    `hist_ticks = range(0, t0, stride)` guarantees zero train/eval spacing mismatch.
    """
    if num_prefix <= 0 or t0 <= 0:
        return [0] * max(0, num_prefix), [False] * max(0, num_prefix)
    hist_ticks = list(range(0, t0, max(1, stride)))
    rel_idxs, valid = sample_episodic_prefix_indices(
        len(hist_ticks), num_prefix=num_prefix, jitter=jitter, rng=rng
    )
    ticks = [hist_ticks[i] if v else 0 for i, v in zip(rel_idxs, valid)]
    return ticks, valid


def build_online_context_indices(
    total_chunks: int,
    num_prefix: int,
    local_window: int,
) -> tuple[list[int], list[bool], list[int]]:
    """Mirror `sample_episodic_prefix_indices` on an online episodic chunk buffer of length `total_chunks`.

    The latest decision chunk is `total_chunks - 1`.
    - `local_idxs`: up to `local_window` most recent chunk indices (ordered oldest -> current).
    - `prefix_idxs` / `prefix_mask`: up to `num_prefix` keyframes from chunks strictly before `local_idxs[0]`,
      always anchored at chunk 0 (episode start).
    """
    assert total_chunks >= 1, "Online buffer must have at least the current observation"
    local_start = max(0, total_chunks - local_window)
    local_idxs = list(range(local_start, total_chunks))

    if num_prefix <= 0 or local_start <= 0:
        return [0] * num_prefix, [False] * num_prefix, local_idxs

    if local_start <= num_prefix:
        # LEFT-pad False slots to match `sample_episodic_prefix_indices` identically
        pad_len = num_prefix - local_start
        prefix_idxs = [0] * pad_len + list(range(local_start))
        valid = [False] * pad_len + [True] * local_start
        return prefix_idxs, valid, local_idxs

    base = np.linspace(0, local_start - 1, num=num_prefix)
    idxs = np.maximum.accumulate(np.round(base).astype(int))
    idxs[0] = 0
    return [int(x) for x in idxs], [True] * num_prefix, local_idxs


class OnlineEpisodicMemoryBuffer:
    """Zero-re-encoding latent cache for closed-loop MuJoCo rollout.

    Stores already-encoded 256-D latents `z_t`, previous action chunks, and tick timestamps
    so full 320-tick episodic memory adds zero ResNet-18 forward passes (<1 ms overhead).
    """

    def __init__(self, num_prefix: int = 8, local_window: int = 6) -> None:
        self.num_prefix = num_prefix
        self.local_window = local_window
        self.reset()

    def reset(self) -> None:
        self.z_list: list[torch.Tensor] = []
        self.prev_act_list: list[torch.Tensor] = []
        self.ticks: list[int] = []

    def push(self, z_t: torch.Tensor, prev_action: torch.Tensor, tick: int) -> None:
        """Append current step latent `z_t [1, D]` and `prev_action [1, act_dim]`."""
        self.z_list.append(z_t.detach().float().clone())
        self.prev_act_list.append(prev_action.detach().float().clone())
        self.ticks.append(int(tick))

    def __len__(self) -> int:
        return len(self.z_list)

    def get_context(self, device: torch.device) -> dict[str, torch.Tensor]:
        """Build batch-size-1 causal `[prefix, local]` tensors matching training layout."""
        n = len(self.z_list)
        p_idxs, p_valid, l_idxs = build_online_context_indices(
            total_chunks=n,
            num_prefix=self.num_prefix,
            local_window=self.local_window,
        )

        z_local = torch.cat([self.z_list[i] for i in l_idxs], dim=0).unsqueeze(0).to(device)
        pa_local = torch.cat([self.prev_act_list[i] for i in l_idxs], dim=0).unsqueeze(0).to(device)
        t_local = torch.tensor([[self.ticks[i] for i in l_idxs]], dtype=torch.float32, device=device)

        if self.num_prefix > 0:
            z_prefix = torch.cat([self.z_list[i] for i in p_idxs], dim=0).unsqueeze(0).to(device)
            pa_prefix = torch.cat([self.prev_act_list[i] for i in p_idxs], dim=0).unsqueeze(0).to(device)
            t_prefix = torch.tensor([[self.ticks[i] for i in p_idxs]], dtype=torch.float32, device=device)
            p_mask = torch.tensor([p_valid], dtype=torch.bool, device=device)
        else:
            d = z_local.shape[-1]
            ad = pa_local.shape[-1]
            z_prefix = torch.zeros(1, 0, d, device=device)
            pa_prefix = torch.zeros(1, 0, ad, device=device)
            t_prefix = torch.zeros(1, 0, device=device)
            p_mask = torch.zeros(1, 0, dtype=torch.bool, device=device)

        return {
            "z_local": z_local,
            "prev_act_local": pa_local,
            "ticks_local": t_local,
            "z_prefix": z_prefix,
            "prev_act_prefix": pa_prefix,
            "ticks_prefix": t_prefix,
            "prefix_mask": p_mask,
        }


class EpisodicTokenEncoder(nn.Module):
    """Fuses [z_i, z_i - z_0, dz_local_i, prev_action_i, causal_time_i, segment_id] -> R^D.

    Including `z_i - z_0` gives an explicit episode-origin skip connection ("what changed
    since t=0?"), while `dz_local` captures instantaneous state velocity.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 35,
        hidden_dim: int = 256,
        max_ticks_scale: float = 300.0,
        use_abs_time: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.max_ticks_scale = float(max_ticks_scale)
        self.use_abs_time = use_abs_time

        self.act_proj = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        # 4 Fourier frequencies for tick_norm & dt_norm -> 16 + 2 raw = 18 -> 32
        self.time_mlp = nn.Sequential(
            nn.Linear(18, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.seg_emb = nn.Embedding(2, 16)  # 0 = episodic prefix, 1 = local window

        in_dim = latent_dim * 3 + 64 + 32 + 16
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def _encode_time(self, ticks: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if self.use_abs_time:
            t_norm = (ticks.float() / self.max_ticks_scale).clamp(0.0, 2.0)
        else:
            # Clock-free mode: zero out wall-clock ticks so memory cannot take timestamp shortcuts!
            t_norm = torch.zeros_like(ticks, dtype=torch.float32)
        dt_norm = (dt.float() / 30.0).clamp(0.0, 4.0)
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], device=ticks.device, dtype=torch.float32) * math.pi
        t_ang = t_norm.unsqueeze(-1) * freqs
        dt_ang = dt_norm.unsqueeze(-1) * freqs
        feats = torch.cat(
            [
                t_norm.unsqueeze(-1),
                dt_norm.unsqueeze(-1),
                t_ang.sin(),
                t_ang.cos(),
                dt_ang.sin(),
                dt_ang.cos(),
            ],
            dim=-1,
        )
        return self.time_mlp(feats)

    def forward(
        self,
        z_full: torch.Tensor,
        z_anchor: torch.Tensor,
        prev_act_full: torch.Tensor,
        ticks_full: torch.Tensor,
        is_local_seg: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            z_full: [B, K, D] (already detached from encoder/projector!)
            z_anchor: [B, 1, D] episode starting state z_0 (detached)
            prev_act_full: [B, K, action_dim]
            ticks_full: [B, K] float tick timestamps
            is_local_seg: [B, K] long (0=prefix, 1=local)
            valid_mask: [B, K] bool
        """
        b, k, d = z_full.shape
        zf = z_full.float()
        za = z_anchor.float()

        delta_anchor = zf - za  # Explicit t=0 -> t episodic skip signal!

        # Causal step-to-step delta inside valid timeline (zero at index 0 or after padding)
        dz_local = torch.zeros_like(zf)
        dt = torch.zeros_like(ticks_full, dtype=torch.float32)
        if k > 1:
            prev_valid = valid_mask[:, :-1] & valid_mask[:, 1:]
            dz_local[:, 1:] = torch.where(prev_valid.unsqueeze(-1), zf[:, 1:] - zf[:, :-1], dz_local[:, 1:])
            dt[:, 1:] = torch.where(prev_valid, (ticks_full[:, 1:] - ticks_full[:, :-1]).clamp_min(0.0), dt[:, 1:])

        act_f = self.act_proj(prev_act_full.float())
        time_f = self._encode_time(ticks_full, dt)
        seg_f = self.seg_emb(is_local_seg)

        tokens = self.fuse(torch.cat([zf, delta_anchor, dz_local, act_f, time_f, seg_f], dim=-1))
        return tokens * valid_mask.unsqueeze(-1).to(tokens.dtype)


class LocusFiLM(nn.Module):
    """Polarity-invariant task-locus FiLM conditioning using ONLY e_locus(u) = (I - Pi_A) e(u).

    Zero-initialized so conditioning begins as an identity pass-through.
    """

    def __init__(self, siglip_dim: int = 768, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(siglip_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, e_locus: torch.Tensor | None) -> torch.Tensor:
        if e_locus is None:
            return x
        # e_locus: [B, 768] -> broadcast across time dim [B, 1, D]
        gamma, beta = self.net(e_locus.float()).chunk(2, dim=-1)
        return x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class CausalDilatedResBlock1D(nn.Module):
    """Strict causal 1D temporal residual block with left-only dilation padding & skip connection."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.norm1 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim * 2, kernel_size=kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], valid_mask: [B, K]
        m = valid_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x) * m
        # Transpose to [B, D, K], strict causal left-pad only -> zero future leakage!
        h_t = F.pad(h.transpose(1, 2), (self.left_pad, 0))
        u, v = self.conv1(h_t).transpose(1, 2).chunk(2, dim=-1)
        # Gated Linear Unit (GLU) temporal activation + temporal ResNet skip connection
        h = self.proj(self.drop(u * torch.sigmoid(v)))
        x = (x + h) * m
        x = (x + self.ffn(self.norm2(x))) * m
        return x


class CausalMemoryTransformerBlock(nn.Module):
    """Pre-Norm causal self-attention Transformer block with explicit causal + valid-key mask."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        mlp_ratio: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.dim_head = dim // heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_allow_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, K, D]
            attn_allow_mask: [B, 1, K, K] bool (True = allowed to attend; diagonal always True to avoid NaN)
            valid_mask: [B, K] bool
        """
        b, k, d = x.shape
        m = valid_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x)
        q, k_t, v = self.to_qkv(h).chunk(3, dim=-1)
        q = q.view(b, k, self.heads, self.dim_head).transpose(1, 2)
        k_t = k_t.view(b, k, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, k, self.heads, self.dim_head).transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        # Use explicit boolean mask (True = attend) with safe diagonal so padded queries never NaN
        out = F.scaled_dot_product_attention(q, k_t, v, attn_mask=attn_allow_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(b, k, d)
        x = (x + self.to_out(out)) * m
        x = (x + self.mlp(self.norm2(x))) * m
        return x


def build_causal_valid_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Build [B, 1, K, K] boolean mask where query i can attend to key j iff j <= i and valid[j].

    Always enables self-attention on diagonal (i == j) so even padded query rows stay finite.
    """
    b, k = valid_mask.shape
    causal = torch.tril(torch.ones(k, k, dtype=torch.bool, device=valid_mask.device))  # [K, K]
    key_valid = valid_mask[:, None, None, :]  # [B, 1, 1, K]
    allow = causal[None, None, :, :] & key_valid
    eye = torch.eye(k, dtype=torch.bool, device=valid_mask.device)[None, None, :, :]
    return allow | eye


class EpisodicTemporalMemory(nn.Module):
    """Unified episodic temporal memory wrapper supporting:
      - `none`: V0 memoryless Markov baseline (s_t = z_t)
      - `res_skip`: Multi-scale Causal Dilated 1D-ResNet with temporal skip connections
      - `transformer`: Causal Episodic Memory Transformer with ResNet residual skip
      - `hybrid`: Local Causal Temporal ResNet + Global Causal Transformer Memory

    All non-trivial variants compute:
        s_local = z_local + W_out(LN(mem_feat_local))
    with W_out zero-initialized so optimization starts smoothly from V0.
    """

    def __init__(
        self,
        memory_type: MemoryType = "transformer",
        latent_dim: int = 256,
        action_dim: int = 35,
        siglip_dim: int = 768,
        dropout: float = 0.05,
        use_locus_film: bool = True,
        use_abs_time: bool = True,
    ) -> None:
        super().__init__()
        if memory_type not in {"none", "res_skip", "transformer", "hybrid"}:
            raise ValueError(f"Unknown memory_type: {memory_type}")
        self.memory_type = memory_type
        self.latent_dim = latent_dim
        self.use_locus_film = use_locus_film
        self.use_abs_time = use_abs_time

        if memory_type == "none":
            return

        self.token_enc = EpisodicTokenEncoder(
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=latent_dim,
            use_abs_time=use_abs_time,
        )
        self.locus_film = LocusFiLM(siglip_dim=siglip_dim, hidden_dim=latent_dim) if use_locus_film else None

        if memory_type == "res_skip":
            # 3-scale dilated causal ResNet covering prefix + local window with dense skip fusion
            self.res_blocks = nn.ModuleList(
                [
                    CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=1, dropout=dropout),
                    CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=2, dropout=dropout),
                    CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=4, dropout=dropout),
                ]
            )
            self.dense_skip = nn.Linear(latent_dim * 3, latent_dim)
            self.tf_blocks = nn.ModuleList()
        elif memory_type == "transformer":
            self.res_blocks = nn.ModuleList()
            self.dense_skip = None
            self.tf_blocks = nn.ModuleList(
                [
                    CausalMemoryTransformerBlock(latent_dim, heads=8, mlp_ratio=2, dropout=dropout)
                    for _ in range(3)
                ]
            )
        elif memory_type == "hybrid":
            # Local temporal skip ResNet + global causal episodic Transformer
            self.res_blocks = nn.ModuleList(
                [
                    CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=1, dropout=dropout),
                    CausalDilatedResBlock1D(latent_dim, kernel_size=3, dilation=2, dropout=dropout),
                ]
            )
            self.dense_skip = None
            self.tf_blocks = nn.ModuleList(
                [
                    CausalMemoryTransformerBlock(latent_dim, heads=8, mlp_ratio=2, dropout=dropout)
                    for _ in range(2)
                ]
            )

        self.out_norm = nn.LayerNorm(latent_dim)
        # Zero-init residual skip onto instantaneous z_t (ControlNet / DiT style)
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Auxiliary episode-progress predictor forcing memory to encode task stage
        self.progress_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        z_local: torch.Tensor,
        prev_act_local: torch.Tensor,
        ticks_local: torch.Tensor,
        z_prefix: torch.Tensor | None = None,
        prev_act_prefix: torch.Tensor | None = None,
        ticks_prefix: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        e_locus: torch.Tensor | None = None,
        hist_drop_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Compute contextual belief state `s_local [B, W, D]` from causal episode history.

        Note: `z_local` and `z_prefix` are detached inside this module so memory learning
        never distorts the pure visual-motor JEPA manifold M_z.
        """
        z_loc_det = z_local.detach().float()
        b, w, d = z_loc_det.shape

        if self.memory_type == "none":
            zeros = torch.zeros_like(z_loc_det)
            return {
                "s_local": z_loc_det,
                "mem_delta": zeros,
                "mem_feat": zeros,
                "progress_pred": torch.zeros(b, w, device=z_loc_det.device, dtype=torch.float32),
            }

        has_prefix = (z_prefix is not None) and (z_prefix.shape[1] > 0)
        if has_prefix:
            z_pre_det = z_prefix.detach().float()
            m_len = z_pre_det.shape[1]
            if prefix_mask is None:
                p_mask = torch.ones(b, m_len, dtype=torch.bool, device=z_loc_det.device)
            else:
                p_mask = prefix_mask.to(device=z_loc_det.device, dtype=torch.bool)

            # Optional history-dropout during training so model remains robust at t=0 / perturbations
            if self.training and hist_drop_prob > 0.0:
                drop = torch.rand(b, 1, device=z_loc_det.device) < hist_drop_prob
                p_mask = p_mask & (~drop)

            z_full = torch.cat([z_pre_det, z_loc_det], dim=1)
            pa_full = torch.cat([prev_act_prefix.float(), prev_act_local.float()], dim=1)
            t_full = torch.cat([ticks_prefix.float(), ticks_local.float()], dim=1)
            l_mask = torch.ones(b, w, dtype=torch.bool, device=z_loc_det.device)
            valid_mask = torch.cat([p_mask, l_mask], dim=1)
            seg_id = torch.cat(
                [
                    torch.zeros(b, m_len, dtype=torch.long, device=z_loc_det.device),
                    torch.ones(b, w, dtype=torch.long, device=z_loc_det.device),
                ],
                dim=1,
            )
            # Episode anchor z_0: first valid prefix frame (always tick 0) when prefix exists,
            # else local[:, 0]. Works cleanly with left-padded prefix slots!
            has_any_prefix = p_mask.any(dim=1)  # [B]
            first_valid = p_mask.to(torch.int64).argmax(dim=1)  # [B], index of first True
            batch_idx = torch.arange(b, device=z_loc_det.device)
            z_pre_first = z_pre_det[batch_idx, first_valid].unsqueeze(1)  # [B, 1, D]
            z_anchor = torch.where(has_any_prefix[:, None, None], z_pre_first, z_loc_det[:, 0:1])
        else:
            m_len = 0
            z_full = z_loc_det
            pa_full = prev_act_local.float()
            t_full = ticks_local.float()
            valid_mask = torch.ones(b, w, dtype=torch.bool, device=z_loc_det.device)
            seg_id = torch.ones(b, w, dtype=torch.long, device=z_loc_det.device)
            z_anchor = z_loc_det[:, 0:1]

        x = self.token_enc(z_full, z_anchor, pa_full, t_full, seg_id, valid_mask)
        if self.locus_film is not None:
            x = self.locus_film(x, e_locus) * valid_mask.unsqueeze(-1).to(x.dtype)

        if self.memory_type == "res_skip":
            scales = []
            for blk in self.res_blocks:
                x = blk(x, valid_mask)
                scales.append(x)
            # Multi-scale temporal skip aggregation + outer residual skip
            x = (x + self.dense_skip(torch.cat(scales, dim=-1))) * valid_mask.unsqueeze(-1).to(x.dtype)
        elif self.memory_type == "transformer":
            attn_mask = build_causal_valid_mask(valid_mask)
            for blk in self.tf_blocks:
                x = blk(x, attn_mask, valid_mask)
        elif self.memory_type == "hybrid":
            x_skip = x
            for blk in self.res_blocks:
                x = blk(x, valid_mask)
            attn_mask = build_causal_valid_mask(valid_mask)
            for blk in self.tf_blocks:
                x = blk(x, attn_mask, valid_mask)
            # Cross-stage temporal skip from local ResNet input to Transformer output
            x = (x + x_skip) * valid_mask.unsqueeze(-1).to(x.dtype)

        mem_feat_local = x[:, m_len:]  # [B, W, D]
        mem_delta = self.out_proj(self.out_norm(mem_feat_local))
        s_local = z_loc_det + mem_delta
        progress_pred = torch.sigmoid(self.progress_head(mem_feat_local)).squeeze(-1)

        return {
            "s_local": s_local,
            "mem_delta": mem_delta,
            "mem_feat": mem_feat_local,
            "progress_pred": progress_pred,
        }
