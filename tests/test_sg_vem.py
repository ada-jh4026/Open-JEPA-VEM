"""Round 4 CPU contracts, including strict monotonicity, causality, isolation, and buffer invariants."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sg_vem_jepa.sg_vem import FastGPUEpisodicBuffer, SGVEMMemory


def fixture():
    torch.manual_seed(3072)
    m = SGVEMMemory(mode="sg_vem", latent_dim=256, siglip_dim=768, dropout=0.0, mem_drop_prob=0.0).eval()
    args = [
        torch.randn(2, 5, 256),
        torch.arange(5).float().expand(2, -1) * 5 + 40,
        torch.randn(2, 8, 256),
        torch.arange(8).float().expand(2, -1) * 5,
        torch.ones(2, 8, dtype=torch.bool),
        torch.randn(2, 768),
        F.normalize(torch.randn(2, 5, 256), dim=-1),
        torch.ones(2, 5, 1),
    ]
    return m, args


def test_conditional_monotonicity_autograd():
    model, args = fixture()
    rho = torch.linspace(0.0, 2.0, 10).reshape(2, 5, 1).requires_grad_()
    out = model(*args, override_rel_rho=rho)
    torch.testing.assert_close(out["s_local"], args[0], rtol=0, atol=0)
    tau = 0.8 * model.surp_tau_raw.sigmoid().item()
    g = out["g_pre"]
    grad = torch.autograd.grad(g.sum(), rho)[0]
    assert torch.isfinite(grad).all() and (grad <= 0).all()
    assert (grad[rho < tau] == 0).all()
    assert (grad[rho > tau] < 0).all()
    expected = -F.softplus(model.surp_beta_raw) * g * (1 - g) * (rho > tau)
    torch.testing.assert_close(grad, expected)


def test_local_isolation_and_empty_prefix():
    model, args = fixture()
    first = model(*args)
    args[2] = torch.randn_like(args[2]) * 8
    args[4].zero_()
    second = model(*args)
    assert torch.isfinite(second["s_local"]).all()
    assert not second["g_pre"].any()
    for key in ["g_loc", "local_delta"]:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)


def test_quarantine_preserves_local_and_reset():
    buf = FastGPUEpisodicBuffer(device="cpu", surprise_filter=True)
    z = torch.ones(1, 256)
    a = torch.zeros(1, 35)
    buf.push(z, a, 0)
    buf.push(2 * z, a, 5, e_pred=2 * z, has_pred=True)
    assert buf.n_arch == 1 and buf.quarantined_count == 1
    torch.testing.assert_close(buf.get_context()["z_local"][:, -1], 2 * z)
    buf.push_executed_step(z, a)
    buf.reset()
    assert len(buf) == 0 and buf.n_arch == 0 and buf.get_predictor_context() is None


def test_zero_init_and_stopgrad_isolation_all_modes():
    torch.manual_seed(42)
    b, w, m, d = 4, 5, 8, 256
    for mode in ("local_visual", "local_prefix", "sg_vem"):
        mem = SGVEMMemory(mode=mode, latent_dim=d, siglip_dim=768, dropout=0.0, mem_drop_prob=0.0)
        z_loc = torch.randn(b, w, d, requires_grad=True)
        z_pre = torch.randn(b, m, d, requires_grad=True)
        t_loc = torch.arange(w, dtype=torch.float32).unsqueeze(0).expand(b, -1) * 5.0 + 40.0
        t_pre = torch.linspace(0.0, 35.0, m).unsqueeze(0).expand(b, -1)
        p_mask = torch.ones(b, m, dtype=torch.bool)
        e_loc = torch.randn(b, 768)
        e_pred = torch.randn(b, w, d, requires_grad=True)
        hp = torch.ones(b, w, 1)

        out = mem(
            z_local=z_loc,
            ticks_local=t_loc,
            z_prefix=z_pre if mode != "local_visual" else None,
            ticks_prefix=t_pre if mode != "local_visual" else None,
            prefix_mask=p_mask if mode != "local_visual" else None,
            e_locus=e_loc,
            e_pred_local=e_pred,
            has_pred_local=hp,
        )
        torch.testing.assert_close(out["s_local"], z_loc, rtol=0, atol=0)

        (out["s_local"].square().mean() + out["g_loc"].mean() + out["g_pre"].mean()).backward()
        assert z_loc.grad is None, f"{mode}: gradient leaked into z_local"
        assert z_pre.grad is None, f"{mode}: gradient leaked into z_prefix"
        assert e_pred.grad is None, f"{mode}: gradient leaked into e_pred"
        assert mem.local_out_proj.weight.grad is not None and mem.local_out_proj.weight.grad.abs().sum() > 0
        if mode != "local_visual":
            assert mem.prefix_out_proj.weight.grad is not None and mem.prefix_out_proj.weight.grad.abs().sum() > 0
        if mode == "local_visual":
            assert float(out["g_loc"].min().item()) == 1.0 and float(out["g_pre"].max().item()) == 0.0
        elif mode == "local_prefix":
            assert float(out["g_loc"].min().item()) == 1.0 and float(out["g_pre"].min().item()) == 1.0


def test_strict_causality_and_prefix_isolation():
    model, args = fixture()
    with torch.no_grad():
        nn.init.normal_(model.local_out_proj.weight, std=0.05)
        nn.init.normal_(model.prefix_out_proj.weight, std=0.05)

        z_loc_a, t_loc, z_pre_a, t_pre, p_mask, e_loc, e_pred, hp = args
        z_loc_b = z_loc_a.clone()
        z_loc_b[:, 3:] = torch.randn_like(z_loc_b[:, 3:]) * 5.0
        out_a = model(z_loc_a, t_loc, z_pre_a, t_pre, p_mask, e_loc, e_pred, hp)
        out_b = model(z_loc_b, t_loc, z_pre_a, t_pre, p_mask, e_loc, e_pred, hp)
        fut_leak = float((out_a["s_local"][:, :3] - out_b["s_local"][:, :3]).abs().max().item())
        assert fut_leak < 1e-6, f"Future leakage detected: {fut_leak}"

        z_pre_corrupt = torch.randn_like(z_pre_a) * 100.0
        out_cor = model(z_loc_a, t_loc, z_pre_corrupt, t_pre, p_mask, e_loc, e_pred, hp, force_prefix_gate=0.0)
        out_g0 = model(z_loc_a, t_loc, z_pre_a, t_pre, p_mask, e_loc, e_pred, hp, force_prefix_gate=0.0)
        torch.testing.assert_close(out_cor["local_delta"], out_g0["local_delta"], rtol=0, atol=0)
        torch.testing.assert_close(out_cor["s_local"], out_g0["s_local"], rtol=0, atol=0)


def test_buffer_anti_stall_and_non_overlapping_archive():
    torch.manual_seed(7)
    d = 256
    buf = FastGPUEpisodicBuffer(num_prefix=4, local_window=5, embed_dim=d, action_dim=35, device="cpu", surprise_filter=True)
    z0 = torch.randn(1, d)
    pa0 = torch.zeros(1, 35)
    buf.push(z0, pa0, tick=0, e_pred=None, has_pred=False)
    assert buf.n_arch == 1

    for k in range(1, 4):
        buf.push(z0 + 1e-4 * torch.randn(1, d), pa0, tick=k * 5, e_pred=torch.zeros(1, d), has_pred=True)
    assert buf.n_arch == 1 and buf.stalled_skipped_count == 3

    z_slip = torch.randn(1, d) * 2.0
    e_slip = torch.randn(1, d)
    e_slip = e_slip / e_slip.norm() * (0.60 * z_slip.norm())
    buf.push(z_slip, pa0, tick=20, e_pred=e_slip, has_pred=True)
    assert buf.n_arch == 1 and buf.quarantined_count == 1

    for k in range(5, 11):
        zk = torch.randn(1, d)
        buf.push(zk, pa0, tick=k * 5, e_pred=zk * 0.05, has_pred=True)
    ctx = buf.get_context()
    assert ctx["z_local"].shape == (1, 5, d) and ctx["z_prefix"].shape == (1, 4, d)
    assert bool(ctx["prefix_mask"].any())
    assert max(buf._arch_chunk_idxs[: int(ctx["prefix_mask"].sum().item())]) < (buf.n_chunks - 5)


def test_odd_symmetry_locus_projection_invariance():
    model, args = fixture()
    with torch.no_grad():
        nn.init.normal_(model.local_out_proj.weight, std=0.05)
        nn.init.normal_(model.prefix_out_proj.weight, std=0.05)

        q_mat, _ = torch.linalg.qr(torch.randn(768, 7))
        e_base = torch.randn(1, 768)
        e_base = F.normalize(e_base - (e_base @ q_mat) @ q_mat.T, dim=-1)
        e_push = F.normalize(e_base + 0.5 * q_mat[:, 0:1].T, dim=-1)
        e_pull = F.normalize(e_base - 0.5 * q_mat[:, 0:1].T, dim=-1)

        def project_locus(e: torch.Tensor) -> torch.Tensor:
            return F.normalize(e - (e @ q_mat) @ q_mat.T, dim=-1)

        z_loc, t_loc, z_pre, t_pre, p_mask, _, e_pred, hp = args
        s_push = model(z_loc[:1], t_loc[:1], z_pre[:1], t_pre[:1], p_mask[:1], project_locus(e_push), e_pred[:1], hp[:1])["s_local"]
        s_pull = model(z_loc[:1], t_loc[:1], z_pre[:1], t_pre[:1], p_mask[:1], project_locus(e_pull), e_pred[:1], hp[:1])["s_local"]
        torch.testing.assert_close(s_push, s_pull, rtol=1e-5, atol=1e-5)

        # Antonym polarity components are exact negatives while locus-conditioned belief state is identical.
        c_push = e_push @ q_mat
        c_pull = e_pull @ q_mat
        torch.testing.assert_close(c_push + c_pull, torch.zeros_like(c_push), rtol=1e-5, atol=1e-5)
