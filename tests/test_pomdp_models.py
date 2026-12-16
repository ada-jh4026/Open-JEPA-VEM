"""Unit & synthetic POMDP verification tests for Temporal ResNet Skip / Causal Transformer Memory.

Runs on pure CPU PyTorch (no timm/einops/MuJoCo required) to verify every mathematical
and systems invariant before launching GPU training on Google Colab:
  1. Zero-init residual skip equivalence (s_t == z_t at step 0, nonzero grad at step 1)
  2. Strict temporal causality (zero future leakage under full, partial, and empty prefix)
  3. Pure physical manifold isolation (stop-gradient shields z_local and z_prefix)
  4. OnlineEpisodicMemoryBuffer bit-for-bit consistency with strided training sampler
  5. Exact algebraic odd-symmetry preservation under e_locus FiLM conditioning
  6. Synthetic 2-subgoal POMDP disambiguation (V0 Markov fails ~0 cos; memory variants >0.95)
  7. Syntax compilation check across all new POMDP source files
"""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_DIR = SRC_DIR / "sg_vem_jepa"

from sg_vem_jepa.temporal_memory import (
    EpisodicTemporalMemory,
    OnlineEpisodicMemoryBuffer,
    sample_strided_prefix_ticks,
)


def test_syntax_all_new_files() -> None:
    files = [
        "temporal_memory.py",
        "models_pomdp.py",
        "dataset_pomdp.py",
        "train_pomdp.py",
        "eval_pomdp.py",
    ]
    for fn in files:
        py_compile.compile(str(SRC_DIR / fn), doraise=True)
    print("[PASS] 1. Syntax compilation verified for all 5 POMDP modules")


def test_zero_init_and_grad_isolation() -> None:
    torch.manual_seed(42)
    b, m, w, d, ad = 4, 8, 5, 64, 35
    for mtype in ["none", "res_skip", "transformer", "hybrid"]:
        mem = EpisodicTemporalMemory(memory_type=mtype, latent_dim=d, action_dim=ad, siglip_dim=32)
        z_loc = torch.randn(b, w, d, requires_grad=True)
        z_pre = torch.randn(b, m, d, requires_grad=True)
        pa_loc = torch.randn(b, w, ad)
        pa_pre = torch.randn(b, m, ad)
        t_loc = torch.arange(w).float().unsqueeze(0).expand(b, -1) * 5.0 + 40.0
        t_pre = torch.linspace(0, 35, m).unsqueeze(0).expand(b, -1)
        p_mask = torch.ones(b, m, dtype=torch.bool)
        p_mask[0, :5] = False  # partial left-padded prefix
        p_mask[1, :] = False   # empty prefix (t0 == 0)
        e_loc = F.normalize(torch.randn(b, 32), dim=-1)

        out = mem(z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=e_loc)
        s_loc = out["s_local"]
        max_diff = (s_loc - z_loc).abs().max().item()
        assert max_diff == 0.0, f"{mtype}: expected zero-init identity, got max_diff={max_diff}"
        assert torch.isfinite(out["progress_pred"]).all(), f"{mtype}: non-finite progress_pred"

        if mtype != "none":
            loss = (s_loc * torch.randn_like(s_loc)).sum() + out["progress_pred"].sum()
            loss.backward()
            assert z_loc.grad is None, f"{mtype}: gradient leaked into z_local!"
            assert z_pre.grad is None, f"{mtype}: gradient leaked into z_prefix!"
            assert mem.out_proj.weight.grad is not None
            assert mem.out_proj.weight.grad.norm().item() > 0.0, f"{mtype}: zero step-1 grad on out_proj"
            assert mem.out_proj.weight.grad.isfinite().all()
    print("[PASS] 2. Zero-init identity & stop-gradient manifold isolation verified")


def test_strict_causality() -> None:
    torch.manual_seed(7)
    b, m, w, d, ad = 3, 8, 6, 64, 35
    for mtype in ["res_skip", "transformer", "hybrid"]:
        mem = EpisodicTemporalMemory(memory_type=mtype, latent_dim=d, action_dim=ad, siglip_dim=32)
        # Randomize out_proj so mem_delta is active (non-zero!)
        nn.init.normal_(mem.out_proj.weight, std=0.2)
        nn.init.normal_(mem.out_proj.bias, std=0.1)
        mem.eval()

        z_loc = torch.randn(b, w, d)
        z_pre = torch.randn(b, m, d)
        pa_loc = torch.randn(b, w, ad)
        pa_pre = torch.randn(b, m, ad)
        t_loc = torch.arange(w).float().unsqueeze(0).expand(b, -1) * 5.0 + 50.0
        t_pre = torch.linspace(0, 45, m).unsqueeze(0).expand(b, -1)
        p_mask = torch.ones(b, m, dtype=torch.bool)
        p_mask[0, :4] = False
        p_mask[1, :] = False
        e_loc = F.normalize(torch.randn(b, 32), dim=-1)

        out1 = mem(z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=e_loc)

        # Perturb future positions k >= 3 massively
        z_loc2 = z_loc.clone()
        pa_loc2 = pa_loc.clone()
        z_loc2[:, 3:] += 50.0
        pa_loc2[:, 3:] -= 50.0
        out2 = mem(z_loc2, pa_loc2, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=e_loc)

        past_diff_s = (out1["s_local"][:, :3] - out2["s_local"][:, :3]).abs().max().item()
        past_diff_p = (out1["progress_pred"][:, :3] - out2["progress_pred"][:, :3]).abs().max().item()
        future_diff_s = (out1["s_local"][:, 3:] - out2["s_local"][:, 3:]).abs().max().item()

        assert past_diff_s < 1e-6, f"{mtype}: FUTURE LEAKAGE in s_local! diff={past_diff_s}"
        assert past_diff_p < 1e-6, f"{mtype}: FUTURE LEAKAGE in progress_pred! diff={past_diff_p}"
        assert future_diff_s > 1.0, f"{mtype}: future frames should differ!"
    print("[PASS] 3. Strict temporal causality (0.0 future leakage) verified for all memory types")


def test_online_buffer_matches_training_sampler() -> None:
    torch.manual_seed(11)
    d, ad = 64, 35
    num_prefix, local_w, stride = 8, 6, 5
    n_chunks = 32  # ticks 0, 5, 10, ..., 155
    z_ep = torch.randn(n_chunks, d)
    pa_ep = torch.randn(n_chunks, ad)

    buf = OnlineEpisodicMemoryBuffer(num_prefix=num_prefix, local_window=local_w)
    for ci in range(n_chunks):
        buf.push(z_ep[ci : ci + 1], pa_ep[ci : ci + 1], tick=ci * stride)

    # Check several checkpoints: early (ci=2), partial prefix (ci=8), full prefix (ci=31)
    for check_len in [3, 9, 32]:
        sub_buf = OnlineEpisodicMemoryBuffer(num_prefix=num_prefix, local_window=local_w)
        for ci in range(check_len):
            sub_buf.push(z_ep[ci : ci + 1], pa_ep[ci : ci + 1], tick=ci * stride)
        ctx = sub_buf.get_context(device=torch.device("cpu"))

        t0 = int(ctx["ticks_local"][0, 0].item())
        p_ticks_train, p_valid_train = sample_strided_prefix_ticks(
            t0=t0, stride=stride, num_prefix=num_prefix, jitter=False
        )
        assert ctx["ticks_prefix"][0].int().tolist() == p_ticks_train, (
            f"Mismatch at len={check_len}: online={ctx['ticks_prefix'][0].int().tolist()} vs train={p_ticks_train}"
        )
        assert ctx["prefix_mask"][0].bool().tolist() == p_valid_train, (
            f"Mask mismatch at len={check_len}"
        )

        # Verify actual belief state outputs match between online buffer and manually assembled batch
        for mtype in ["res_skip", "transformer", "hybrid"]:
            mem = EpisodicTemporalMemory(memory_type=mtype, latent_dim=d, action_dim=ad, siglip_dim=32)
            nn.init.normal_(mem.out_proj.weight, std=0.1)
            mem.eval()
            e_loc = F.normalize(torch.randn(1, 32), dim=-1)
            out_online = mem(
                ctx["z_local"], ctx["prev_act_local"], ctx["ticks_local"],
                ctx["z_prefix"], ctx["prev_act_prefix"], ctx["ticks_prefix"], ctx["prefix_mask"],
                e_locus=e_loc,
            )
            p_chunk_idxs = [tk // stride for tk in p_ticks_train]
            l_chunk_idxs = [int(tk.item()) // stride for tk in ctx["ticks_local"][0]]
            out_train = mem(
                z_ep[l_chunk_idxs].unsqueeze(0),
                pa_ep[l_chunk_idxs].unsqueeze(0),
                ctx["ticks_local"],
                z_ep[p_chunk_idxs].unsqueeze(0),
                pa_ep[p_chunk_idxs].unsqueeze(0),
                torch.tensor([p_ticks_train], dtype=torch.float32),
                torch.tensor([p_valid_train], dtype=torch.bool),
                e_locus=e_loc,
            )
            diff = (out_online["s_local"] - out_train["s_local"]).abs().max().item()
            assert diff < 1e-6, f"{mtype} len={check_len}: online vs train diff={diff}"
    print("[PASS] 4. OnlineEpisodicMemoryBuffer matches training sampler bit-for-bit")


def test_odd_symmetry_preservation() -> None:
    """Verify verb-polarity sign flip produces exact m(-v_dir) == -m(v_dir) with memory enabled."""
    torch.manual_seed(19)
    sig_dim, d, fiber_rank = 64, 48, 8
    # Construct orthonormal lexical subspace U_act (7 cols) and W_lex
    q, _ = torch.linalg.qr(torch.randn(sig_dim, 7))
    u_act = q  # [64, 7]
    w_lex = q  # aligned for clean synthetic test

    # Build two antonym embeddings sharing identical locus e_locus, opposite polarity c_dir
    raw_locus = torch.randn(4, sig_dim)
    raw_locus = raw_locus - (raw_locus @ u_act) @ u_act.T
    raw_locus = F.normalize(raw_locus, dim=-1) * 0.9

    c_dir_pos = F.normalize(torch.randn(4, 6), dim=-1) * 0.3
    c_tempo = torch.zeros(4, 1)
    c_pos = torch.cat([c_dir_pos, c_tempo], dim=-1)
    c_neg = torch.cat([-c_dir_pos, c_tempo], dim=-1)

    e_pos = F.normalize(raw_locus + c_pos @ u_act.T, dim=-1)
    e_neg = F.normalize(raw_locus + c_neg @ u_act.T, dim=-1)

    # Same decomposition math as TangentBundleMorphism.decompose_siglip
    def decompose(e):
        e = F.normalize(e, dim=-1)
        c = e @ w_lex
        e_loc = F.normalize(e - (e @ u_act) @ u_act.T, dim=-1)
        sd = c[:, :6] * c[:, :6].abs().square()
        sd = F.normalize(sd, dim=-1, eps=1e-6)
        return e_loc, sd

    el_pos, sd_pos = decompose(e_pos)
    el_neg, sd_neg = decompose(e_neg)
    assert (el_pos - el_neg).abs().max().item() < 1e-5
    assert (sd_pos + sd_neg).abs().max().item() < 1e-5

    fiber_lin = nn.Linear(6, fiber_rank, bias=False)
    jac_net = nn.Linear(d + sig_dim, d * fiber_rank)

    z_loc = torch.randn(4, 5, d)
    z_pre = torch.randn(4, 8, d)
    pa_loc = torch.randn(4, 5, 35)
    pa_pre = torch.randn(4, 8, 35)
    t_loc = torch.arange(5).float().unsqueeze(0).expand(4, -1) * 5.0 + 40.0
    t_pre = torch.linspace(0, 35, 8).unsqueeze(0).expand(4, -1)
    p_mask = torch.ones(4, 8, dtype=torch.bool)

    for mtype in ["res_skip", "transformer", "hybrid"]:
        mem = EpisodicTemporalMemory(memory_type=mtype, latent_dim=d, action_dim=35, siglip_dim=sig_dim)
        nn.init.normal_(mem.out_proj.weight, std=0.2)
        mem.eval()

        s_pos = mem(z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=el_pos)["s_local"][:, -1]
        s_neg = mem(z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=el_neg)["s_local"][:, -1]
        assert (s_pos - s_neg).abs().max().item() < 1e-5, f"{mtype}: s_t broke polarity invariance!"

        jac_pos = jac_net(torch.cat([s_pos, el_pos], dim=-1)).view(4, d, fiber_rank)
        jac_neg = jac_net(torch.cat([s_neg, el_neg], dim=-1)).view(4, d, fiber_rank)
        m_pos = torch.bmm(jac_pos, F.normalize(fiber_lin(sd_pos), dim=-1).unsqueeze(-1)).squeeze(-1)
        m_neg = torch.bmm(jac_neg, F.normalize(fiber_lin(sd_neg), dim=-1).unsqueeze(-1)).squeeze(-1)
        sym_err = (m_pos + m_neg).abs().max().item()
        assert sym_err < 1e-4, f"{mtype}: odd symmetry violated! err={sym_err}"
    print("[PASS] 5. Exact algebraic odd-symmetry verb reversal preserved under episodic memory")


def test_synthetic_two_subgoal_pomdp() -> None:
    """Toy 2-subgoal POMDP: identical current observation z_t in Stage 1 vs Stage 2!

    Only the historical prefix z_0 reveals whether subgoal A was already completed.
    Target tangent vector is +u_target in Stage 1 and -u_target in Stage 2.
    A memoryless Markov model (`none`) is mathematically bounded at 0.0 cosine / 50% sign acc;
    TemporalResSkip, CausalTransformer, and Hybrid must cleanly exceed 0.95 cosine!
    """
    torch.manual_seed(123)
    d, ad, sig_dim = 32, 8, 16
    b_train, m, w = 64, 6, 4

    # Fixed directions in latent space
    stage1_origin = F.normalize(torch.randn(1, 1, d), dim=-1)
    stage2_origin = -stage1_origin  # different episodic starting/early history
    target_vec = F.normalize(torch.randn(1, d), dim=-1) * 1.5
    e_locus_fixed = F.normalize(torch.randn(1, sig_dim), dim=-1)

    def make_batch(batch_size: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        # Binary stage label: 0 = subgoal 1 pending (+target), 1 = subgoal 1 done (-target)
        stage = torch.randint(0, 2, (batch_size,), generator=g)
        # IDENTICAL current local observation distribution regardless of stage!
        z_loc = torch.randn(batch_size, w, d, generator=g) * 0.25
        pa_loc = torch.zeros(batch_size, w, ad)
        t_loc = torch.arange(w).float().unsqueeze(0).expand(batch_size, -1) * 5.0 + 60.0

        # Episodic prefix encodes stage history at early keyframes (prefix[0..1])
        z_pre = torch.randn(batch_size, m, d, generator=g) * 0.25
        origin = torch.where(stage[:, None, None] == 0, stage1_origin, stage2_origin)
        z_pre[:, 0:2] = z_pre[:, 0:2] + origin * 1.2
        pa_pre = torch.zeros(batch_size, m, ad)
        t_pre = torch.linspace(0, 50, m).unsqueeze(0).expand(batch_size, -1)
        p_mask = torch.ones(batch_size, m, dtype=torch.bool)
        e_loc = e_locus_fixed.expand(batch_size, -1)
        tgt_m = torch.where(stage[:, None] == 0, target_vec, -target_vec)
        tgt_prog = torch.where(stage == 0, torch.full((batch_size,), 0.25), torch.full((batch_size,), 0.75))
        return z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_loc, tgt_m, tgt_prog

    val_batch = make_batch(128, seed=999)
    results = {}

    for mtype in ["none", "res_skip", "transformer", "hybrid"]:
        torch.manual_seed(42)
        mem = EpisodicTemporalMemory(memory_type=mtype, latent_dim=d, action_dim=ad, siglip_dim=sig_dim)
        head = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))
        opt = torch.optim.AdamW(list(mem.parameters()) + list(head.parameters()), lr=3e-3)

        for step in range(120):
            z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_loc, tgt_m, tgt_prog = make_batch(b_train, seed=step)
            out = mem(z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=e_loc)
            pred_m = head(out["s_local"][:, -1])
            loss = F.mse_loss(pred_m, tgt_m)
            if mtype != "none":
                loss = loss + 0.2 * F.smooth_l1_loss(out["progress_pred"][:, -1], tgt_prog)
            opt.zero_grad()
            loss.backward()
            opt.step()

        mem.eval()
        head.eval()
        with torch.no_grad():
            z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_loc, tgt_m, tgt_prog = val_batch
            out = mem(z_loc, pa_loc, t_loc, z_pre, pa_pre, t_pre, p_mask, e_locus=e_loc)
            pred_m = head(out["s_local"][:, -1])
            cos = float(F.cosine_similarity(pred_m, tgt_m, dim=-1).mean().item())
            sign_acc = float((F.cosine_similarity(pred_m, tgt_m, dim=-1) > 0).float().mean().item())
            prog_mae = float((out["progress_pred"][:, -1] - tgt_prog).abs().mean().item())
            vals=[]
            for zp,pm in [(z_pre,p_mask),(torch.zeros_like(z_pre),torch.zeros_like(p_mask)),(z_pre.roll(1,0),p_mask)]:
                alt=mem(z_loc,pa_loc,t_loc,zp,pa_pre,t_pre,pm,e_locus=e_loc)
                vals.append(int((F.cosine_similarity(head(alt["s_local"][:,-1]),tgt_m)>0).sum()))
            print(mtype,'correct out of 128 [real, blank, rolled]',vals)
            results[mtype] = (cos, sign_acc, prog_mae)

    print("[Synthetic 2-Subgoal POMDP Disambiguation Results]")
    for mtype, (cos, acc, pmae) in results.items():
        print(f"  {mtype:12s} | val_cos={cos:+.4f} | stage_disambig_acc={acc*100:5.1f}% | prog_mae={pmae:.4f}")

    assert abs(results["none"][0]) < 0.25, f"Expected Markov baseline to fail POMDP, got {results['none']}"
    for mtype in ["res_skip", "transformer", "hybrid"]:
        assert results[mtype][0] > 0.95, f"{mtype} failed synthetic POMDP! got {results[mtype]}"
        assert results[mtype][1] > 0.98, f"{mtype} low stage acc! got {results[mtype]}"
    print("[PASS] 6. Synthetic 2-subgoal POMDP disambiguation verified (V0 fails, all 3 memory variants >98%!)")



if __name__ == "__main__":
    test_syntax_all_new_files()
    test_zero_init_and_grad_isolation()
    test_strict_causality()
    test_online_buffer_matches_training_sampler()
    test_odd_symmetry_preservation()
    test_synthetic_two_subgoal_pomdp()
    print("\nALL POMDP UNIT TESTS PASSED!")
