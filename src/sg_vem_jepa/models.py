"""Unified JEPA + Official SADL + Tangent-Bundle Morphism (`t6_lr_siglip_cka_delta_hybrid`)."""

from __future__ import annotations

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


from sg_vem_jepa.sadl_module import ARPredictor, Embedder, IntentActionActor, MLP  # type: ignore


class SpatialSoftmax(nn.Module):
    """2D Spatial Softmax extracting exact (x, y) expected keypoint coordinates."""

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        exp_x = torch.sum(attn * self.pos_x[None, None, :], dim=-1)
        exp_y = torch.sum(attn * self.pos_y[None, None, :], dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class DualViewSpatialEncoder(nn.Module):
    """Encodes LIBERO agentview (128x128) + wrist (128x128) + 12-D proprio -> h_t in R^D."""

    def __init__(self, proprio_dim: int = 12, embed_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        self.trunk = timm.create_model(
            "resnet18",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3),  # stride 8 (128ch, 16x16) and stride 16 (256ch, 8x8)
        )
        self.kp_reduce = nn.Conv2d(128, 64, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(16, 16)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Per camera: 64*2 = 128 spatial keypoints + 256 global pooled context = 384
        # Two cameras: 768 + proprio 128 = 896
        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(384 * 2 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def _encode_single_cam(self, img_u8_or_f: torch.Tensor) -> torch.Tensor:
        if img_u8_or_f.dtype == torch.uint8:
            x = img_u8_or_f.float().div_(255.0)
        else:
            x = img_u8_or_f.float()
        x = (x - self.img_mean) / self.img_std
        f2, f3 = self.trunk(x)
        kp = self.spatial_softmax(self.kp_reduce(f2))  # [N, 128]
        ctx = f3.mean(dim=(-2, -1))  # [N, 256]
        return torch.cat([kp, ctx], dim=-1)  # [N, 384]

    def forward(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """Accepts [B, 3, H, W] or [B, T, 3, H, W] and returns [B, D] or [B, T, D]."""
        has_time = agentview.ndim == 5
        if has_time:
            b, t = agentview.shape[:2]
            av = agentview.flatten(0, 1)
            wr = wrist.flatten(0, 1)
            pr = proprio.flatten(0, 1)
        else:
            av, wr, pr = agentview, wrist, proprio

        # Stack both views into one trunk pass for 2x GPU throughput
        both = torch.cat([av, wr], dim=0)
        cam_feats = self._encode_single_cam(both)
        f_av, f_wr = cam_feats.chunk(2, dim=0)
        f_pr = self.proprio_mlp(pr.float())
        h = self.fuse(torch.cat([f_av, f_wr, f_pr], dim=-1))

        if has_time:
            return h.reshape(b, t, -1)
        return h


class TangentBundleMorphism(nn.Module):
    """Platonic INTACT Tangent-Bundle Grounding (`t6_lr_siglip_cka_delta_hybrid`).

    Orthogonally decomposes frozen SigLIP embedding `e(u)` via the 7-D generic lexical
    action-polarity & tempo subspace `A = span(U_act)`:
      - `e_locus = (I - U_act U_act^T) e(u)`: 761-D object & spatial-relation locus
        (invariant to verb reversal and tempo adverbs, preserving all 40 LIBERO tasks)
      - `c_lex = e(u) @ W_lex`: calibrated bias-free coordinates on generic English
        polarity axes (6 verb-direction axes + 1 tempo axis, with static nouns in ker(W_lex))

    Maps `(z_t, e(u))` to a physical tangent vector `m_hat in T_{z_t} M_z` via a
    strictly homogeneous vector-bundle morphism:

        m_hat(z_t, u) = gamma_tempo(u) * J_psi(sg(z_t), e_locus(u)) @ v_dir(u)
    """

    def __init__(
        self,
        siglip_dim: int = 768,
        latent_dim: int = 256,
        fiber_rank: int = 16,
        w_lex: torch.Tensor | None = None,
        u_act: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.siglip_dim = siglip_dim
        self.latent_dim = latent_dim
        self.fiber_rank = fiber_rank

        if w_lex is None:
            w_lex = torch.zeros(siglip_dim, 7)
        if u_act is None:
            u_act = torch.zeros(siglip_dim, 7)
        self.register_buffer("w_lex", w_lex.float())   # [768, 7]: cols 0..5 polarity, col 6 tempo
        self.register_buffer("u_act", u_act.float())   # [768, 7]: orthonormal basis of A

        # Strictly bias-free orthogonal linear fiber map from 6-D odd action polarity -> R^{fiber_rank}
        self.fiber_linear = nn.Linear(6, fiber_rank, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.fiber_linear.weight)

        # Learnable tempo gain beta calibrated ONLY by multi-stride physical tangent norms
        self.tempo_beta = nn.Parameter(torch.tensor(0.5))

        # Base locus conditioner on (sg(z_t), e_locus(u)) -> Jacobian frame J_psi in R^{latent_dim x fiber_rank}
        self.locus_proj = nn.Sequential(
            nn.Linear(siglip_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.jacobian_net = nn.Sequential(
            nn.Linear(latent_dim + 256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim * fiber_rank),
        )

    def decompose_siglip(
        self, e_siglip: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = F.normalize(e_siglip.float(), dim=-1)
        c_lex = e @ self.w_lex  # [B, 7]
        c_dir = c_lex[:, :6]    # [B, 6] odd-symmetric action polarity
        c_tempo = c_lex[:, 6]   # [B] signed tempo coordinate (0 for neutral)

        # Project out A so e_locus is invariant to verb reversal and adverb scaling
        proj_a = e @ self.u_act  # [B, 7]
        e_locus = F.normalize(e - proj_a @ self.u_act.T, dim=-1)

        # Odd cubic fiber sparsification f(c) = c * |c|^2 suppresses cross-axis noise while
        # preserving exact odd symmetry f(-c) == -f(c) for zero-shot verb reversal!
        sparse_dir = c_dir * c_dir.abs().square()  # [B, 6]
        sparse_dir = F.normalize(sparse_dir, dim=-1, eps=1e-6)
        v_dir = self.fiber_linear(sparse_dir)  # [B, fiber_rank], zero bias!
        v_dir = F.normalize(v_dir, dim=-1, eps=1e-6)

        # Tempo scaling factor > 0 (1.0 when c_tempo == 0)
        beta = self.tempo_beta.clamp(0.05, 2.0)
        gamma = torch.exp(beta * torch.tanh(2.5 * c_tempo)).unsqueeze(-1)  # [B, 1]
        return e_locus, v_dir, gamma

    def semantic_fiber(self, e_siglip: torch.Tensor) -> torch.Tensor:
        _, v_dir, gamma = self.decompose_siglip(e_siglip)
        return gamma * v_dir

    def forward(
        self,
        z_t: torch.Tensor,
        e_siglip: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_in = z_t.detach().float() if detach_state else z_t.float()
        e_locus, v_dir, gamma = self.decompose_siglip(e_siglip)
        v_scaled = gamma * v_dir  # [B, fiber_rank]

        base_cond = torch.cat([z_in, self.locus_proj(e_locus)], dim=-1)
        jac = self.jacobian_net(base_cond).view(-1, self.latent_dim, self.fiber_rank)
        m_hat = torch.bmm(jac, v_scaled.unsqueeze(-1)).squeeze(-1)  # [B, latent_dim]
        return m_hat, v_scaled


class StaticFrameAlignHead(nn.Module):
    """Baseline (`Endpoint/Frame Alignment`): aligns static frames z_t to SigLIP text e(u)
    and predicts a static virtual endpoint z_goal_txt = MLP(e(u)), m_t = z_goal_txt - z_t.
    """

    def __init__(self, siglip_dim: int = 768, latent_dim: int = 256) -> None:
        super().__init__()
        self.state_to_text = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, siglip_dim),
        )
        self.text_to_endpoint = nn.Sequential(
            nn.Linear(siglip_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

    def project_state(self, z_t: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.state_to_text(z_t.float()), dim=-1)

    def endpoint_intent(self, z_t: torch.Tensor, e_siglip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_goal_txt = self.text_to_endpoint(F.normalize(e_siglip.float(), dim=-1))
        return z_goal_txt - z_t.float(), z_goal_txt


class UnifiedPlatonicJEPA(nn.Module):
    """Unified model supporting `visual_intact`, `frame_align`, and `platonic_intact`."""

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
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.chunk_steps = chunk_steps
        self.single_act_dim = single_act_dim
        self.action_dim = chunk_steps * single_act_dim
        self.history_size = history_size

        self.encoder = DualViewSpatialEncoder(
            proprio_dim=proprio_dim,
            embed_dim=embed_dim,
            pretrained=pretrained_backbone,
        )
        # Official SADL / INTACT BatchNorm1d 2-layer MLP projector (h_t -> z_t)
        self.projector = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=nn.BatchNorm1d,
        )
        # Official SADL / INTACT Forward Predictor & Action Embedder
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
            norm_fn=nn.BatchNorm1d,
        )
        # Official SADL / INTACT shared 4-slot IntentActionActor: [z_t, m_t, z_t * m_t, A(a_{t-1})]
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=self.action_dim,
            hidden_dim=1024,
            depth=3,
            dropout=0.0,
            feature_layout="four_slot",
        )

        # Multimodal heads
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

    def forward_predict(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Predict z_{1..T-1} from causal sliding windows of length <= history_size."""
        b, t, d = z_seq.shape
        act_emb = self.action_encoder(act_seq)  # [B, T, D]
        prefix = min(self.history_size, t - 1)
        starts = list(range(t - prefix))
        contexts = torch.cat([z_seq[:, i : i + prefix] for i in starts], dim=0)
        actions = torch.cat([act_emb[:, i : i + prefix] for i in starts], dim=0)
        raw = self.predictor(contexts, actions)
        proj = self.pred_proj(raw.reshape(-1, d)).reshape_as(raw)
        windows = proj.split(b, dim=0)
        pred = torch.cat([windows[0]] + [w[:, -1:] for w in windows[1:]], dim=1)
        return pred  # [B, T-1, D]

    def action_nll(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        target_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gaussian NLL + L1 diagnostics using official 4-slot IntentActionActor."""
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
    def act_direct(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
        prev_action: torch.Tensor,
        mode: str,
        e_siglip: torch.Tensor | None = None,
        z_goal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-search Direct action chunk prediction [B, K, 7], returning (actions, z_t, m_t)."""
        _, z_t = self.encode_single(agentview, wrist, proprio)
        if mode == "visual_intact":
            assert z_goal is not None
            m_t = (z_goal.float() - z_t.float()) / 5.0
        elif mode == "frame_align":
            assert e_siglip is not None
            m_t, _ = self.frame_head.endpoint_intent(z_t, e_siglip)
            m_t = m_t / 5.0
        elif mode == "platonic_intact":
            assert e_siglip is not None
            m_t, _ = self.tangent_head(z_t, e_siglip, detach_state=True)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        prev_emb = self.action_encoder(prev_action[:, None, :].float())[:, 0]
        act_flat = self.intent_actor.action_mean(z_t.float(), m_t.float(), prev_emb.float())
        act_chunk = act_flat.view(-1, self.chunk_steps, self.single_act_dim).clamp(-1.0, 1.0)
        return act_chunk, z_t, m_t
