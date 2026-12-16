"""Dynamic POMDP & Unexpected Physical Perturbation Stress-Test Suite (3D LIBERO MuJoCo).

Directly evaluates the two fundamental classes of real-world unexpected events:
  1. `occlusion_blackout` (Observation Unreliable):
     Temporary 20-tick camera blackout (`ticks 60..80`, 1.0 s) during active manipulation.
     Compares raw policies (`v0_markov`, `local_visual_hybrid`, `local_prefix_hybrid`, `sg_vem_hybrid`)
     against `sg_vem_wm_bridge` (substitutes JEPA forward-predicted latent `z_hat_t = P(z_{<t}, a_{<t})`
     across the blind window when both camera views are dark).
  2. `object_slip_reset` (Physical State Changed While Eyes Are Clean):
     At tick 80, any movable free-joint object shifted >2.5 cm from its t=0 pose physically slips
     back to its initial tabletop pose (or nearest movable object shifts +4/+3 cm if none
     moved yet). Compares all policies plus `sg_vem_surp_reset` (resets the memory buffer when
     clean-camera JEPA surprise `rel_rho > 0.24`, fixed intervention threshold).

Records step-by-step `(tick, rel_rho, g_loc, g_pre)` traces for publication-ready timeline figures
and side-by-side comparison GIFs for GitHub README visualization.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any


os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import h5py
import mujoco
import numpy as np
import torch

from sg_vem_jepa.dataset import SigLIPEmbedder, discover_libero_hdf5s, extract_proprio_from_env_obs
from sg_vem_jepa.eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done, save_side_by_side_gif
from sg_vem_jepa.eval_pomdp import load_pomdp_checkpoint
from sg_vem_jepa.sg_vem import FastGPUEpisodicBuffer


def _get_sim(env: Any) -> Any:
    cur = env
    for _ in range(6):
        if hasattr(cur, "sim"):
            return cur.sim
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            break
    raise AttributeError("Could not locate MuJoCo `sim` inside LIBERO environment wrapper")


def _snapshot_free_joints(sim: Any) -> list[tuple[int, int, np.ndarray]]:
    """Capture `(qpos_adr, dof_adr, init_qpos_7)` for all movable tabletop free joints."""
    model = sim.model._model if hasattr(sim.model, "_model") else sim.model
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)
    snaps: list[tuple[int, int, np.ndarray]] = []
    for jid in range(int(model.njnt)):
        if int(model.jnt_type[jid]) == free_type:
            qadr = int(model.jnt_qposadr[jid])
            vadr = int(model.jnt_dofadr[jid])
            snaps.append((qadr, vadr, sim.data.qpos[qadr : qadr + 7].copy()))
    return snaps


def _apply_object_slip_reset(
    env: Any,
    free_snaps: list[tuple[int, int, np.ndarray]],
    eef_pos: np.ndarray,
) -> dict[str, Any]:
    """Simulate a scripted slip/reset at mid-rollout.

    If any movable object moved > 2.5 cm from its t=0 pose (actively grasped or placed),
    snap it back to its exact initial tabletop pose. Otherwise nudge the
    object closest to the end-effector by (+4 cm, +3 cm) horizontally.
    """
    sim = _get_sim(env)
    qpos = sim.data.qpos
    qvel = sim.data.qvel
    moved_count = 0
    max_disp = 0.0

    for qadr, vadr, init_q in free_snaps:
        cur_xyz = qpos[qadr : qadr + 3]
        disp = float(np.linalg.norm(cur_xyz - init_q[:3]))
        if disp > 0.025:
            qpos[qadr : qadr + 7] = init_q
            qvel[vadr : vadr + 6] = 0.0
            moved_count += 1
            max_disp = max(max_disp, disp)

    mode_used = "slip_reset_to_start"
    if moved_count == 0 and free_snaps:
        # Nudge closest movable object to end-effector horizontally by (+4cm, +3cm)
        best = min(free_snaps, key=lambda item: float(np.linalg.norm(qpos[item[0] : item[0] + 3] - eef_pos)))
        qadr, vadr, _ = best
        qpos[qadr] += 0.04
        qpos[qadr + 1] += 0.03
        qpos[qadr + 2] += 0.005
        qvel[vadr : vadr + 6] = 0.0
        moved_count = 1
        max_disp = 0.05
        mode_used = "lateral_nudge"

    sim.forward()
    return {"mode": mode_used, "n_objects": moved_count, "max_disp_m": round(max_disp, 4)}


@torch.no_grad()
def run_dynamic_episode(
    env: Any,
    init_state: np.ndarray,
    model: Any,
    payload: dict[str, Any],
    e_siglip: torch.Tensor,
    device: torch.device,
    scenario: str,
    wm_occlusion_bridge: bool = False,
    surprise_prefix_reset: bool = False,
    reset_rho_thresh: float = 0.24,
    occ_start: int = 60,
    occ_end: int = 80,
    slip_tick: int = 80,
    max_steps: int = 320,
    replan_every: int = 5,
    record_frames: bool = False,
) -> dict[str, Any]:
    """Run one dynamic stress-test episode with full step-by-step surprise & gate telemetry."""
    cfg = payload["config"]
    p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]
    mem_buf = model.make_online_buffer(
        num_prefix=int(cfg.get("num_prefix", 8)),
        window_frames=int(cfg.get("window_frames", 6)),
        device=device,
        surprise_filter=False,
    )
    # Auxiliary predictor ring for models whose online buffer doesn't track predictor history (e.g. v0_markov)
    aux_z_pred: list[torch.Tensor] = []
    aux_a_pred: list[torch.Tensor] = []

    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(init_state)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    sim = _get_sim(env)
    free_snaps = _snapshot_free_joints(sim)

    prev_chunk = np.zeros((1, 35), dtype=np.float32)
    executed_buffer: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    trace_ticks: list[int] = []
    trace_rho: list[float] = []
    trace_g_loc: list[float] = []
    trace_g_pre: list[float] = []
    trace_bridged: list[int] = []
    trace_reset: list[int] = []

    succeeded = False
    success_step = max_steps
    slip_info: dict[str, Any] = {}
    rng = np.random.RandomState(1337)

    for step in range(max_steps):
        # Inject physical slip/reset perturbation right at `slip_tick`
        if scenario == "object_slip_reset" and step == slip_tick:
            eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            slip_info = _apply_object_slip_reset(env, free_snaps, eef_pos)
            reset_env_done(env)
            obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

        # Apply camera blackout occlusion during [occ_start, occ_end)
        is_occluded = (scenario == "occlusion_blackout") and (occ_start <= step < occ_end)
        av_img = obs["agentview_image"]
        wr_img = obs["robot0_eye_in_hand_image"]
        if is_occluded:
            av_img = rng.randint(0, 6, size=av_img.shape, dtype=np.uint8)
            wr_img = rng.randint(0, 6, size=wr_img.shape, dtype=np.uint8)

        if record_frames and (step % 2 == 0):
            fr = av_img[::-1].copy()
            frames.append(fr)

        if step % replan_every == 0:
            av = np.transpose(av_img, (2, 0, 1))[None]
            wr = np.transpose(wr_img, (2, 0, 1))[None]
            pr_norm = ((extract_proprio_from_env_obs(obs) - p_mean) / p_std)[None]
            if executed_buffer:
                recent = np.stack(executed_buffer[-5:], axis=0)
                pc = np.zeros((5, 7), dtype=np.float32)
                pc[-len(recent) :] = recent
                prev_chunk = pc.reshape(1, 35)

            _, z_obs = model.encode_single(
                torch.from_numpy(av).to(device),
                torch.from_numpy(wr).to(device),
                torch.from_numpy(pr_norm).to(device),
            )
            z_obs = z_obs.float()

            # Compute 1-step JEPA forward prediction `z_hat` (available for ALL variants!)
            z_hat: torch.Tensor | None = None
            if isinstance(mem_buf, FastGPUEpisodicBuffer):
                pctx = mem_buf.get_predictor_context()
                if pctx is not None:
                    z_hat = model.pred_proj(model.predictor(pctx[0], model.action_encoder(pctx[1]))[:, -1]).float()
            elif aux_z_pred:
                win = min(model.history_size, len(aux_z_pred))
                zc = torch.cat(aux_z_pred[-win:], dim=0).unsqueeze(0)
                ac = torch.cat(aux_a_pred[-win:], dim=0).unsqueeze(0)
                z_hat = model.pred_proj(model.predictor(zc, model.action_encoder(ac))[:, -1]).float()

            cam_dark = (float(av_img.std()) < 8.0) and (float(wr_img.std()) < 8.0)
            bridged = 0
            if wm_occlusion_bridge and cam_dark and (z_hat is not None):
                # Observation Fault Mode: substitute JEPA imagined state `z_hat` instead of corrupted black frame!
                z_t = z_hat.detach()
                e_pred = torch.zeros_like(z_t)
                has_pred = True
                rel_rho = 0.0
                bridged = 1
            else:
                z_t = z_obs
                if z_hat is not None:
                    e_pred = (z_t - z_hat).detach()
                    has_pred = True
                    rel_rho = float((e_pred.norm() / z_t.norm().clamp_min(1e-4)).item())
                else:
                    e_pred = None
                    has_pred = False
                    rel_rho = 0.0

            # Physical State Perturbation Mode: clean cameras + extreme JEPA surprise -> flush stale prefix!
            did_reset = 0
            if (
                surprise_prefix_reset
                and (not cam_dark)
                and has_pred
                and (rel_rho > reset_rho_thresh)
                and isinstance(mem_buf, FastGPUEpisodicBuffer)
                and (mem_buf.n_chunks >= mem_buf.local_window)
            ):
                mem_buf.reset()
                did_reset = 1

            pa_tensor = torch.from_numpy(prev_chunk).to(device)
            g_loc_val, g_pre_val = 0.0, 0.0

            if model.memory_type == "none":
                s_t = z_t
            elif isinstance(mem_buf, FastGPUEpisodicBuffer):
                mem_buf.push(z_t, pa_tensor, tick=step, e_pred=e_pred, has_pred=has_pred)
                ctx = mem_buf.get_context(device=device)
                mem_out = model.compute_belief_states(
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
                g_loc_val = float(mem_out["g_loc"][:, -1].mean().item())
                g_pre_val = float(mem_out["g_pre"][:, -1].mean().item())
            else:
                mem_buf.push(z_t, pa_tensor, tick=step)
                ctx = mem_buf.get_context(device=device)
                mem_out = model.compute_belief_states(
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
                s_t = mem_out["s_local"][:, -1]

            m_t, _ = model.tangent_head(s_t, e_siglip, detach_state=True)
            prev_emb = model.action_encoder(pa_tensor[:, None, :].float())[:, 0]
            actor_state = s_t if (getattr(model, "actor_use_belief", True) and model.memory_type != "none") else z_t
            act_clamped = model.intent_actor.action_mean(actor_state.float(), m_t.float(), prev_emb.float()).view(5, 7).clamp(-1.0, 1.0)
            cur_plan = act_clamped.cpu().numpy()

            # Feed exact executed clamped action chunk to predictor history
            if isinstance(mem_buf, FastGPUEpisodicBuffer):
                mem_buf.push_executed_step(z_t, act_clamped.reshape(1, -1))
            else:
                aux_z_pred.append(z_t.detach())
                aux_a_pred.append(act_clamped.detach().reshape(1, 35).float())

            trace_ticks.append(step)
            trace_rho.append(round(rel_rho, 4))
            trace_g_loc.append(round(g_loc_val, 4))
            trace_g_pre.append(round(g_pre_val, 4))
            trace_bridged.append(bridged)
            trace_reset.append(did_reset)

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

    return {
        "success": int(succeeded),
        "steps": int(success_step),
        "slip_info": slip_info,
        "trace": {
            "ticks": trace_ticks,
            "rel_rho": trace_rho,
            "g_loc": trace_g_loc,
            "g_pre": trace_g_pre,
            "bridged": trace_bridged,
            "reset": trace_reset,
        },
        "frames": frames,
    }


def _dyn_worker(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["LIBERO_CONFIG_PATH"] = job["libero_cfg"]
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from libero.libero import benchmark

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = benchmark.get_benchmark_dict()["libero_10"]().get_task(job["tid"])
    env = make_task_env(task, resolution=128)
    e_task = torch.from_numpy(job["e_task"]).to(device)
    runs_dir = Path(job["runs_dir"])
    gif_dir = Path(job["gif_dir"]) if job.get("gif_dir") else None

    with h5py.File(job["hdf"], "r") as hf:
        keys = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        init_states = [hf["data"][keys[i]]["states"][0] for i in range(job["demo_start"], job["demo_start"] + job["n_eps"])]

    results: dict[str, Any] = {}
    ep0_gif_runs: dict[str, dict[str, Any]] = {}
    rec_gif = bool(job.get("record_gif", False)) and (gif_dir is not None)

    # Group policies by checkpoint to avoid reloading `.pt` twice
    loaded_ckpt: dict[str, tuple[Any, dict[str, Any]]] = {}
    for pol in job["policies"]:
        ck_name = pol["ckpt"]
        if ck_name not in loaded_ckpt:
            loaded_ckpt[ck_name] = load_pomdp_checkpoint(runs_dir / f"{ck_name}.pt", device=device)
        model, payload = loaded_ckpt[ck_name]

        ep_hits, ep_steps, ep_traces = [], [], []
        for ei, st0 in enumerate(init_states):
            out = run_dynamic_episode(
                env=env,
                init_state=st0,
                model=model,
                payload=payload,
                e_siglip=e_task,
                device=device,
                scenario=job["scenario"],
                wm_occlusion_bridge=pol.get("wm_bridge", False),
                surprise_prefix_reset=pol.get("surp_reset", False),
                record_frames=(rec_gif and ei == 0),
            )
            ep_hits.append(out["success"])
            ep_steps.append(out["steps"])
            if ei == 0:
                ep_traces.append(out["trace"])
                if rec_gif:
                    ep0_gif_runs[pol["name"]] = {
                        "success": bool(out["success"]),
                        "steps": out["steps"],
                        "mean_speed_cms": 0.0,
                        "frames": out["frames"],
                    }
        results[pol["name"]] = {
            "hits": ep_hits,
            "sr": float(np.mean(ep_hits)),
            "mean_steps": float(np.mean(ep_steps)),
            "ep0_trace": ep_traces[0] if ep_traces else {},
        }

    if rec_gif and ep0_gif_runs and gif_dir is not None:
        gif_dir.mkdir(parents=True, exist_ok=True)
        # Render up to 4 clearest panels side-by-side for README GIF
        panel_keys = list(ep0_gif_runs.keys())[:4]
        save_side_by_side_gif(
            panel_runs=[ep0_gif_runs[k] for k in panel_keys],
            titles=panel_keys,
            subtitles=[f"{job['scenario']} | {task.language[:24]}" for _ in panel_keys],
            out_gif=gif_dir / f"dynamic_{job['scenario']}_task{job['tid']}.gif",
        )

    env.close()
    loaded_ckpt.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"scenario": job["scenario"], "tid": job["tid"], "language": task.language, "policies": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--demo-start", type=int, default=40)
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--scenarios", type=str, default="occlusion_blackout,object_slip_reset")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (runs_dir / "dynamic_pomdp")
    out_dir.mkdir(parents=True, exist_ok=True)
    libero_cfg = os.environ.get("LIBERO_CONFIG_PATH", str(runs_dir.parent / ".libero_cfg"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    siglip = SigLIPEmbedder(device=str(device))

    from libero.libero import benchmark
    b = benchmark.get_benchmark_dict()["libero_10"]()
    files = discover_libero_hdf5s(extra_data_root=args.data_root)["libero_10"]
    task_meta = {}
    for tid in range(10):
        t = b.get_task(tid)
        task_meta[tid] = {
            "hdf": match_hdf5_for_task(t, files),
            "e_task": siglip.encode_texts([t.language.strip()]).cpu().numpy(),
            "language": t.language,
        }
    del siglip
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    all_report: dict[str, Any] = {}

    for scen in scenarios:
        policies = [
            {"name": "v0_markov", "ckpt": "v0_markov"},
            {"name": "local_visual", "ckpt": "local_visual_hybrid"},
            {"name": "local_prefix", "ckpt": "local_prefix_hybrid"},
            {"name": "sg_vem", "ckpt": "sg_vem_hybrid"},
        ]
        if scen == "occlusion_blackout":
            policies.append({"name": "sg_vem_wm_bridge", "ckpt": "sg_vem_hybrid", "wm_bridge": True})
        elif scen == "object_slip_reset":
            policies.append({"name": "sg_vem_surp_reset", "ckpt": "sg_vem_hybrid", "surp_reset": True})

        # Keep only policies whose checkpoints exist
        policies = [p for p in policies if (runs_dir / f"{p['ckpt']}.pt").exists()]
        jobs = [
            {
                "scenario": scen,
                "tid": tid,
                "hdf": task_meta[tid]["hdf"],
                "e_task": task_meta[tid]["e_task"],
                "runs_dir": str(runs_dir),
                "gif_dir": str(out_dir / "gifs"),
                "libero_cfg": libero_cfg,
                "demo_start": args.demo_start,
                "n_eps": args.episodes_per_task,
                "policies": policies,
                "record_gif": tid in (2, 3, 4, 9),
            }
            for tid in range(10)
        ]

        print(f"\n=== Running Dynamic Stress Test: {scen} (10 tasks x {args.episodes_per_task} eps, demo_{args.demo_start}..{args.demo_start+args.episodes_per_task-1}) ===", flush=True)
        task_outs: dict[int, dict[str, Any]] = {}
        with cf.ProcessPoolExecutor(max_workers=min(args.num_workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            for fut in cf.as_completed([ex.submit(_dyn_worker, j) for j in jobs]):
                tout = fut.result()
                tid = tout["tid"]
                task_outs[tid] = tout
                s_str = " | ".join(f"{p['name']}: {100*tout['policies'][p['name']]['sr']:.0f}%" for p in policies)
                print(f"  [{scen} task {tid}/9] {s_str}", flush=True)

        scen_summary: dict[str, Any] = {}
        for p in policies:
            pn = p["name"]
            all_hits = [h for tid in range(10) for h in task_outs[tid]["policies"][pn]["hits"]]
            scen_summary[pn] = {
                "overall_sr": float(np.mean(all_hits)),
                "wins": int(sum(all_hits)),
                "total": len(all_hits),
                "per_task": {str(tid): task_outs[tid]["policies"][pn]["sr"] for tid in range(10)},
                "traces": {str(tid): task_outs[tid]["policies"][pn]["ep0_trace"] for tid in (2, 3, 4, 9)},
            }
        all_report[scen] = scen_summary
        print(f"=== SUMMARY [{scen}] ===", flush=True)
        for pn, d in scen_summary.items():
            print(f"  {pn:22s}: SR = {100*d['overall_sr']:5.1f}% ({d['wins']}/{d['total']})", flush=True)

    out_json = out_dir / "dynamic_pomdp_results.json"
    out_json.write_text(json.dumps(all_report, indent=2), encoding="utf-8")
    print(f"\nSaved dynamic stress-test results & live traces to {out_json}", flush=True)


if __name__ == "__main__":
    main()
