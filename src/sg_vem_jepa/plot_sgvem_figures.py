"""Regenerate SG-VEM figures from archived measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1(r3_dir: Path, out_dir: Path) -> None:
    cl = _load_json(r3_dir / "pomdp_mujoco_closedloop.json")
    g0 = _load_json(r3_dir / "r3_gate_zero_closedloop.json")
    sg_sum = _load_json(r3_dir / "train_summary_sg_vem_hybrid.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    # Panel A: Gate-off diagnostics (Round 2 vs Round 3/4)
    ax = axes[0]
    labels = ["R2.5 Hybrid\n(coupled)", "R2.5 Transf.\n(coupled)", "R3 Local\n(decoupled)", "R3 Prefix\n(decoupled)", "R3 SG-VEM\n(decoupled)"]
    diag = _load_json(r3_dir / "r2/diag_r2_zero_training_v2.json")["closed_loop"]
    def disabled(name):
        hits = [e["success"] for task in diag[name].values() for e in task["scale_a0.0"]]
        return 100 * np.mean(hits)
    g0_vals = [
        disabled("temporal_hybrid"),
        disabled("temporal_transformer"),
        100.0 * g0["local_visual_hybrid"]["four_task_avg_sr"],
        100.0 * g0["local_prefix_hybrid"]["four_task_avg_sr"],
        100.0 * g0["sg_vem_hybrid"]["four_task_avg_sr"],
    ]
    colors = ["#c0392b", "#e74c3c", "#2980b9", "#16a085", "#27ae60"]
    bars = ax.bar(labels, g0_vals, color=colors, width=0.58, edgecolor="#222222", linewidth=0.8)
    for b, v in zip(bars, g0_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(50.0, max(g0_vals) + 12.0))
    ax.set_ylabel("Closed-Loop Success Rate (%) at Gate = 0", fontsize=10)
    ax.set_title("(a) Four-task fallback with memory disabled", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 2x2 Counterfactual Gate Matrix (A/B/C/D)
    ax = axes[1]
    vm = sg_sum["sg_vem_hybrid"]["val_metrics"]
    mat = np.array(
        [
            [vm["val_g_pre_A_clean"], vm["val_g_pre_C_clean_hi_surp"]],
            [vm["val_g_pre_B_bad_hist_norm_surp"], vm["val_g_pre_D_bad_hist_hi_surp"]],
        ],
        dtype=np.float32,
    )
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=max(0.8, float(mat.max()) + 0.05))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal Surprise\n(JEPA consistent)", "High Surprise\n(Injected error)"], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Clean Prefix\n(Matched history)", "Corrupted Prefix\n(Wrong / Stalled)"], fontsize=9)
    tags = [["A (Clean+Norm)", "C (Clean+High)"], ["B (Bad+Norm)", "D (Bad+High)"]]
    for r in range(2):
        for c in range(2):
            val = float(mat[r, c])
            txt_col = "white" if val > 0.45 else "#111111"
            ax.text(c, r, f"{tags[r][c]}\n$g_{{pre}}$ = {val:.3f}", ha="center", va="center", color=txt_col, fontsize=10, fontweight="bold")
    ax.set_title("(b) R4 SG-VEM Counterfactual Prefix Gate Response", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean Prefix Gate $g_{pre}$")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_ablation_and_gate_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2(r3_dir: Path, out_dir: Path) -> None:
    surp = _load_json(r3_dir / "r3_surprise_statistics.json")["sg_vem_hybrid"]
    adm = _load_json(r3_dir / "r3_memory_admission_surp_filter.json")["sg_vem_hybrid"]
    if not surp:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=300)

    # Panel A: Closed-Loop Surprise Quantiles (Succeeded vs Failed)
    ax = axes[0]
    metrics = ["mean", "p50", "p90", "p99"]
    x = np.arange(len(metrics))
    w = 0.35
    s_vals = [surp["succeeded"][k] for k in metrics]
    f_vals = [surp["failed"][k] for k in metrics]
    b1 = ax.bar(x - w / 2, s_vals, width=w, label=f"Succeeded (n={surp['succeeded']['n_steps']} steps)", color="#2ecc71", edgecolor="#222")
    b2 = ax.bar(x + w / 2, f_vals, width=w, label=f"Failed (n={surp['failed']['n_steps']} steps)", color="#e74c3c", edgecolor="#222")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(top=max(f_vals+s_vals)*1.16)
    ax.axhline(0.25, color="#34495e", linestyle="--", linewidth=1.2, label="Threshold $\\rho_{th}=0.25$")
    ax.set_xticks(x)
    ax.set_xticklabels(["Mean", "P50", "P90", "P99"], fontsize=10)
    ax.set_ylabel("Relative JEPA Surprise $\\rho_t = ||z_t - \\hat{z}_t|| / ||z_t||$", fontsize=9.5)
    ax.set_title("(a) Closed-Loop JEPA Surprise Separation (Succeeded vs Failed)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Admission Filter Rates (Quarantine & Stall Skip)
    ax = axes[1]
    if adm:
        cats = ["Quarantine Rate\n(High Surprise)", "Novelty Skip Rate\n(Stalled Frames)"]
        x2 = np.arange(len(cats))
        s_a = [100.0 * adm["succeeded"]["quarantine_rate"], 100.0 * adm["succeeded"]["novelty_skip_rate"]]
        f_a = [100.0 * adm["failed"]["quarantine_rate"], 100.0 * adm["failed"]["novelty_skip_rate"]]
        b1 = ax.bar(x2 - w / 2, s_a, width=w, label="Succeeded Episodes", color="#2ecc71", edgecolor="#222")
        b2 = ax.bar(x2 + w / 2, f_a, width=w, label="Failed Episodes", color="#e74c3c", edgecolor="#222")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(top=max(f_a+s_a)*1.16)
        ratio = f_a[0] / max(s_a[0], 1e-4)
        ax.set_xticks(x2)
        ax.set_xticklabels(cats, fontsize=10)
        ax.set_ylabel("Mean episode rate (%)", fontsize=10)
        ax.set_title(f"(b) Anomaly Filtering Telemetry ({ratio:.1f}x Fail/Success Quarantine Ratio)", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_jepa_surprise_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_and_fig4(r3_dir: Path, dyn_dir: Path, out_dir: Path) -> None:
    cl = _load_json(r3_dir / "pomdp_mujoco_closedloop.json")
    dyn = _load_json(dyn_dir / "dynamic_pomdp_results.json")
    if not dyn:
        return

    # Fig 3: Live Episode Trace under `object_slip_reset` (pick Task 9 or Task 2 trace)
    slip_pol = dyn["object_slip_reset"]["sg_vem"]
    traces = slip_pol["traces"]
    chosen_tid = next((t for t in ["9", "2", "3", "4"] if traces.get(t, {}).get("ticks")), None)
    if chosen_tid is None:
        raise ValueError("Missing slip trace")
    if chosen_tid is not None:
        tr = traces[chosen_tid]
        ticks = np.asarray(tr["ticks"])
        rho = np.asarray(tr["rel_rho"])
        g_pre = np.asarray(tr["g_pre"])
        g_loc = np.asarray(tr["g_loc"])

        fig, ax1 = plt.subplots(figsize=(10.5, 4.6), dpi=300)
        ax1.plot(ticks, rho, color="#e74c3c", linewidth=2.2, marker="o", markersize=3.5, label="JEPA Relative Surprise $\\rho_t$")
        ax1.axvline(80, color="#2c3e50", linestyle="--", linewidth=1.6, label="Physical Object Slip / Reset (tick 80)")
        ax1.axhline(0.24, color="#c0392b", linestyle=":", linewidth=1.2, label="Reset threshold (0.24)")
        ax1.set_xlabel("Environment Tick", fontsize=10)
        ax1.set_ylabel("Relative JEPA Surprise $\\rho_t$", color="#e74c3c", fontsize=10)
        ax1.tick_params(axis="y", labelcolor="#e74c3c")
        ax1.grid(alpha=0.3, linestyle="--")

        ax2 = ax1.twinx()
        ax2.plot(ticks, g_pre, color="#2980b9", linewidth=2.2, linestyle="-", marker="s", markersize=3.0, label="Long-Term Prefix Gate $g_{pre}$")
        ax2.plot(ticks, g_loc, color="#27ae60", linewidth=1.5, linestyle="--", alpha=0.8, label="Local Gate $g_{loc}$")
        ax2.set_ylabel("SG-VEM Gate Value $\\in [0, 1]$", color="#2980b9", fontsize=10)
        ax2.set_ylim(-0.05, 1.05)
        ax2.tick_params(axis="y", labelcolor="#2980b9")

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            fontsize=8.2,
            frameon=True,
        )
        ax1.set_title(
            f"Live Closed-Loop Physical Perturbation Telemetry (LIBERO-10 Task {chosen_tid})",
            fontsize=11,
            fontweight="bold",
            pad=48,
        )
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_live_perturbation_timeline.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 4: Clean vs Occlusion Blackout vs Physical Object Slip/Reset
    cl_sf_path = r3_dir / "pomdp_mujoco_closedloop_surp_filter.json"
    cl_sf = _load_json(cl_sf_path) if cl_sf_path.exists() else {}
    clean_scores = {
        "v0_markov": 100.0 * cl["v0_markov"]["overall_macro_sr"],
        "local_visual": 100.0 * cl["local_visual_hybrid"]["overall_macro_sr"],
        "local_prefix": 100.0 * cl["local_prefix_hybrid"]["overall_macro_sr"],
        "sg_vem": 100.0 * cl["sg_vem_hybrid"]["overall_macro_sr"],
    }
    if "sg_vem_hybrid" in cl_sf:
        clean_scores["sg_vem_adapt"] = 100.0 * cl_sf["sg_vem_hybrid"]["overall_macro_sr"]

    fig, ax = plt.subplots(figsize=(11.0, 4.8), dpi=300)
    scenarios = [
        ("Clean LIBERO-10\n(Standard)", clean_scores),
        ("Camera Blackout\n(20 ticks blind)", {
            "v0_markov": 100.0 * dyn["occlusion_blackout"]["v0_markov"]["overall_sr"],
            "local_visual": 100.0 * dyn["occlusion_blackout"]["local_visual"]["overall_sr"],
            "local_prefix": 100.0 * dyn["occlusion_blackout"]["local_prefix"]["overall_sr"],
            "sg_vem": 100.0 * dyn["occlusion_blackout"]["sg_vem"]["overall_sr"],
            "sg_vem_adapt": 100.0 * dyn["occlusion_blackout"]["sg_vem_wm_bridge"]["overall_sr"],
        }),
        ("Object Slip / Reset\n(tick 80 perturbation)", {
            "v0_markov": 100.0 * dyn["object_slip_reset"]["v0_markov"]["overall_sr"],
            "local_visual": 100.0 * dyn["object_slip_reset"]["local_visual"]["overall_sr"],
            "local_prefix": 100.0 * dyn["object_slip_reset"]["local_prefix"]["overall_sr"],
            "sg_vem": 100.0 * dyn["object_slip_reset"]["sg_vem"]["overall_sr"],
            "sg_vem_adapt": 100.0 * dyn["object_slip_reset"]["sg_vem_surp_reset"]["overall_sr"],
        }),
    ]
    series = [
        ("v0_markov", "V0 Markov (no memory)", "#7f8c8d"),
        ("local_visual", "V1 Local Window", "#3498db"),
        ("local_prefix", "V2 Local + Prefix (ungated)", "#9b59b6"),
        ("sg_vem", "V3 SG-VEM (uniform writes)", "#e67e22"),
        ("sg_vem_adapt", "SG-VEM + filter (clean) / bridge (dark) / reset (slip)", "#27ae60"),
    ]
    x = np.arange(len(scenarios))
    w = 0.15
    for idx, (key, label, col) in enumerate(series):
        valid = [j for j, sc in enumerate(scenarios) if key in sc[1]]
        vals = [scenarios[j][1][key] for j in valid]
        offset = (idx - 2) * w
        bars = ax.bar(x[valid] + offset, vals, width=w, label=label, color=col, edgecolor="#222", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([sc[0] for sc in scenarios], fontsize=10)
    ax.set_ylabel("Closed-Loop Success Rate (%) — 50 eps / bar", fontsize=10)
    ax.set_ylim(0, max(58.0, max(v for _, d in scenarios for v in d.values()) + 16.0))
    ax.set_title("Dynamic POMDP & Unexpected Perturbation Stress Tests (LIBERO-10)", fontsize=11.5, fontweight="bold")
    ax.legend(ncol=2, fontsize=8.3, loc="upper center", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_dynamic_pomdp_stress_tests.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5(r3_dir: Path, dyn_dir: Path, out_dir: Path) -> None:
    blind_dir = r3_dir / "blind_demo45_49"
    b_cl_p = blind_dir / "blind45_49_clean_closedloop.json"
    b_sf_p = blind_dir / "blind45_49_clean_surp_filter.json"
    b_dyn_p = blind_dir / "blind45_49_dynamic_results.json"
    if not (b_cl_p.exists() and b_sf_p.exists() and b_dyn_p.exists()):
        return

    d_cl = _load_json(r3_dir / "pomdp_mujoco_closedloop.json")
    d_sf = _load_json(r3_dir / "pomdp_mujoco_closedloop_surp_filter.json")
    d_dyn = _load_json(dyn_dir / "dynamic_pomdp_results.json")
    b_cl = _load_json(b_cl_p)
    b_sf = _load_json(b_sf_p)
    b_dyn = _load_json(b_dyn_p)

    panels = [
        (
            "(a) Clean LIBERO-10",
            ["Markov", "Local", "Prefix", "SG-VEM", "SG-VEM\n+filter"],
            [
                100.0 * d_cl["v0_markov"]["overall_macro_sr"],
                100.0 * d_cl["local_visual_hybrid"]["overall_macro_sr"],
                100.0 * d_cl["local_prefix_hybrid"]["overall_macro_sr"],
                100.0 * d_cl["sg_vem_hybrid"]["overall_macro_sr"],
                100.0 * d_sf["sg_vem_hybrid"]["overall_macro_sr"],
            ],
            [
                100.0 * b_cl["v0_markov"]["overall_macro_sr"],
                100.0 * b_cl["local_visual_hybrid"]["overall_macro_sr"],
                100.0 * b_cl["local_prefix_hybrid"]["overall_macro_sr"],
                100.0 * b_cl["sg_vem_hybrid"]["overall_macro_sr"],
                100.0 * b_sf["sg_vem_hybrid"]["overall_macro_sr"],
            ],
        ),
        (
            "(b) Camera Blackout (20 ticks)",
            ["Markov", "Local", "Prefix", "SG-VEM", "SG-VEM\n+bridge"],
            [
                100.0 * d_dyn["occlusion_blackout"]["v0_markov"]["overall_sr"],
                100.0 * d_dyn["occlusion_blackout"]["local_visual"]["overall_sr"],
                100.0 * d_dyn["occlusion_blackout"]["local_prefix"]["overall_sr"],
                100.0 * d_dyn["occlusion_blackout"]["sg_vem"]["overall_sr"],
                100.0 * d_dyn["occlusion_blackout"]["sg_vem_wm_bridge"]["overall_sr"],
            ],
            [
                100.0 * b_dyn["occlusion_blackout"]["v0_markov"]["overall_sr"],
                100.0 * b_dyn["occlusion_blackout"]["local_visual"]["overall_sr"],
                100.0 * b_dyn["occlusion_blackout"]["local_prefix"]["overall_sr"],
                100.0 * b_dyn["occlusion_blackout"]["sg_vem"]["overall_sr"],
                100.0 * b_dyn["occlusion_blackout"]["sg_vem_wm_bridge"]["overall_sr"],
            ],
        ),
        (
            "(c) Object Slip / Reset (tick 80)",
            ["Markov", "Local", "Prefix", "SG-VEM", "SG-VEM\n+reset"],
            [
                100.0 * d_dyn["object_slip_reset"]["v0_markov"]["overall_sr"],
                100.0 * d_dyn["object_slip_reset"]["local_visual"]["overall_sr"],
                100.0 * d_dyn["object_slip_reset"]["local_prefix"]["overall_sr"],
                100.0 * d_dyn["object_slip_reset"]["sg_vem"]["overall_sr"],
                100.0 * d_dyn["object_slip_reset"]["sg_vem_surp_reset"]["overall_sr"],
            ],
            [
                100.0 * b_dyn["object_slip_reset"]["v0_markov"]["overall_sr"],
                100.0 * b_dyn["object_slip_reset"]["local_visual"]["overall_sr"],
                100.0 * b_dyn["object_slip_reset"]["local_prefix"]["overall_sr"],
                100.0 * b_dyn["object_slip_reset"]["sg_vem"]["overall_sr"],
                100.0 * b_dyn["object_slip_reset"]["sg_vem_surp_reset"]["overall_sr"],
            ],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=300, sharey=True)
    x = np.arange(5)
    w = 0.34
    for idx, (ax, (title, labels, dev_vals, blind_vals)) in enumerate(zip(axes, panels)):
        b1 = ax.bar(x - w / 2, dev_vals, width=w, label="Dev split (starts 40–44, 50 eps)", color="#5dade2", edgecolor="#222", linewidth=0.7)
        b2 = ax.bar(x + w / 2, blind_vals, width=w, label="Blind split (starts 45–49, 50 eps)", color="#1e8449", edgecolor="#222", linewidth=0.7)
        pooled = [(a + b) / 2.0 for a, b in zip(dev_vals, blind_vals)]
        ax.plot(x, pooled, color="#d35400", marker="D", markersize=5.2, linewidth=0.0, markeredgecolor="#222", markeredgewidth=0.6, label="Combined 100-ep mean", zorder=5)
        for side_shift, bars in ((-0.03, b1), (0.03, b2)):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2 + side_shift, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_ylim(0, 56.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if idx == 0:
            ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=9.0, frameon=True)
    fig.suptitle("Development (40–44) vs. Strictly Held-Out Blind (45–49) Replication on LIBERO-10", fontsize=12, fontweight="bold", y=1.10)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_dev_vs_blind_replication.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", "--r3-dir", dest="r3_dir", default="results")
    parser.add_argument("--dyn-dir", type=str, default="")
    parser.add_argument("--out-dir", default="assets/figures")
    args = parser.parse_args()

    r3_dir = Path(args.r3_dir)
    dyn_dir = Path(args.dyn_dir) if args.dyn_dir else (r3_dir / "dynamic_pomdp")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for scenario, group in _load_json(dyn_dir / "dynamic_pomdp_results.json").items():
        for name, scores in group.items():
            if scores["total"] != 50 or abs(scores["overall_sr"] * 50 - scores["wins"]) > 1e-6:
                raise ValueError(f"Unexpected trial count or inconsistent SR for {scenario}/{name}")
    plot_fig1(r3_dir, out_dir)
    plot_fig2(r3_dir, out_dir)
    plot_fig3_and_fig4(r3_dir, dyn_dir, out_dir)
    plot_fig5(r3_dir, dyn_dir, out_dir)
    generated = sorted(p.name for p in out_dir.glob("*.png"))
    print(f"Generated {len(generated)} publication figures in {out_dir}: {generated}")


if __name__ == "__main__":
    main()
