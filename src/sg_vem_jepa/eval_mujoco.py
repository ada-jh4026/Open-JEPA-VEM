"""Live 3D LIBERO MuJoCo Closed-Loop Evaluation (4 Suites) + 3-Screen & Speed/Reversal Demos."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Safe temp & headless EGL setup before importing robosuite / libero
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")


import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from sg_vem_jepa.dataset import (
    SUITES,
    SigLIPEmbedder,
    discover_libero_hdf5s,
    extract_proprio_from_env_obs,
    extract_proprio_from_hdf5_obs,
)
from sg_vem_jepa.eval_offline import load_trained_model


def make_task_env(task: Any, resolution: int = 128) -> OffScreenRenderEnv:
    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(0)
    env.reset()
    return env


def match_hdf5_for_task(task: Any, suite_files: list[str]) -> str:
    expected = f"{task.name}_demo.hdf5"
    for f in suite_files:
        if os.path.basename(f) == expected:
            return f
    t_lang = task.language.strip().lower()
    for f in suite_files:
        with h5py.File(f, "r") as hf:
            ins = json.loads(hf["data"].attrs["problem_info"])["language_instruction"].strip().lower()
            if ins == t_lang:
                return f
    raise FileNotFoundError(f"Could not find HDF5 for task {task.name} ({task.language})")


def reset_env_done(w_env: Any) -> None:
    cur = w_env
    for _ in range(6):
        if hasattr(cur, "timestep"):
            cur.timestep = 0
        if hasattr(cur, "done"):
            cur.done = False
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            break


@torch.no_grad()
def run_closed_loop_episode(
    env: OffScreenRenderEnv,
    init_state: np.ndarray,
    model: Any,
    mode: str,
    proprio_mean: np.ndarray,
    proprio_std: np.ndarray,
    device: torch.device,
    e_siglip: torch.Tensor | None = None,
    z_goal: torch.Tensor | None = None,
    z_goal_traj: torch.Tensor | None = None,
    max_steps: int = 240,
    replan_every: int = 5,
    record_frames: bool = False,
) -> dict[str, Any]:
    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(init_state)
    reset_env_done(env)
    # Settle physics for 3 zero-action steps as standard in LIBERO eval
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
            # Flip vertically for human-readable right-side-up display
            frames.append(obs["agentview_image"][::-1].copy())

        eef_positions.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy())

        if step % replan_every == 0:
            av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]  # [1, 3, 128, 128]
            wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
            pr_raw = extract_proprio_from_env_obs(obs)
            pr_norm = ((pr_raw - proprio_mean) / proprio_std)[None]

            if len(executed_buffer) > 0:
                recent = np.stack(executed_buffer[-5:], axis=0)
                prev_chunk = np.zeros((5, 7), dtype=np.float32)
                prev_chunk[-len(recent) :] = recent
                prev_chunk = prev_chunk.reshape(1, 35)

            cur_z_goal = z_goal
            if z_goal_traj is not None:
                g_idx = min(step + 25, z_goal_traj.shape[0] - 1)
                cur_z_goal = z_goal_traj[g_idx : g_idx + 1]

            t0 = time.perf_counter()
            act_chunk, _, _ = model.act_direct(
                torch.from_numpy(av).to(device),
                torch.from_numpy(wr).to(device),
                torch.from_numpy(pr_norm).to(device),
                torch.from_numpy(prev_chunk).to(device),
                mode=mode,
                e_siglip=e_siglip,
                z_goal=cur_z_goal,
            )
            torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cur_plan = act_chunk[0].cpu().numpy()  # [5, 7]

        sub_idx = step % replan_every
        action = cur_plan[sub_idx].astype(np.float64)
        executed_buffer.append(action.astype(np.float32))
        reset_env_done(env)
        obs, _, _, _ = env.step(action)

        if env.check_success():
            succeeded = True
            success_step = step + 1
            if record_frames:
                frames.append(obs["agentview_image"][::-1].copy())
            break

    eef_arr = np.stack(eef_positions, axis=0)  # [N, 3]
    if len(eef_arr) >= 4:
        vel = np.linalg.norm(np.diff(eef_arr, axis=0), axis=-1) * 100.0 * 20.0  # cm/s at 20Hz
        acc = np.diff(eef_arr, n=2, axis=0) * 100.0
        jerk = np.linalg.norm(np.diff(eef_arr, n=3, axis=0), axis=-1).mean() * 1000.0
        mean_speed_cms = float(vel.mean())
        mean_acc = float(np.linalg.norm(acc, axis=-1).mean())
    else:
        mean_speed_cms, mean_acc, jerk = 0.0, 0.0, 0.0

    return {
        "success": succeeded,
        "steps": int(success_step),
        "mean_speed_cms": mean_speed_cms,
        "mean_acc": mean_acc,
        "jerk": float(jerk),
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "frames": frames,
        "eef_traj": eef_arr,
    }


def annotate_panel_frame(
    img_rgb: np.ndarray,
    title: str,
    subtitle: str,
    status_text: str,
    status_color: tuple[int, int, int],
    panel_size: int = 256,
) -> Image.Image:
    pil_im = Image.fromarray(img_rgb).resize((panel_size, panel_size), Image.NEAREST)
    canvas = Image.new("RGB", (panel_size, panel_size + 58), (18, 22, 30))
    canvas.paste(pil_im, (0, 58))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(240, 245, 255))
    draw.text((8, 24), subtitle, fill=(170, 195, 235))
    draw.text((8, 40), status_text, fill=status_color)
    return canvas


def save_side_by_side_gif(
    panel_runs: list[dict[str, Any]],
    titles: list[str],
    subtitles: list[str],
    out_gif: Path,
    fps: int = 12,
) -> None:
    max_len = max(len(r["frames"]) for r in panel_runs)
    composed_frames: list[Image.Image] = []

    for fi in range(max_len):
        row_imgs = []
        for r, title, sub in zip(panel_runs, titles, subtitles):
            idx = min(fi, len(r["frames"]) - 1)
            done_now = r["success"] and (fi >= len(r["frames"]) - 1)
            st = (
                f"SUCCESS @ {r['steps']} ticks ({r['mean_speed_cms']:.1f} cm/s)"
                if done_now
                else f"tick {min(fi*2, r['steps'])} | {r['mean_speed_cms']:.1f} cm/s"
            )
            col = (80, 235, 130) if done_now else (245, 210, 95)
            row_imgs.append(annotate_panel_frame(r["frames"][idx], title, sub, st, col))

        total_w = sum(im.width for im in row_imgs) + 8 * (len(row_imgs) - 1)
        h = row_imgs[0].height
        merged = Image.new("RGB", (total_w, h), (10, 12, 16))
        x_off = 0
        for im in row_imgs:
            merged.paste(im, (x_off, 0))
            x_off += im.width + 8
        composed_frames.append(merged)

    # Hold final frame for 10 frames so viewer sees completion clearly
    for _ in range(10):
        composed_frames.append(composed_frames[-1])

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    composed_frames[0].save(
        out_gif,
        save_all=True,
        append_images=composed_frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )


def evaluate_four_suites(
    models_by_mode: dict[str, tuple[Any, dict[str, Any]]],
    siglip: SigLIPEmbedder,
    by_suite_files: dict[str, list[str]],
    episodes_per_task: int,
    device: torch.device,
    target_suites: list[str] | None = None,
) -> dict[str, Any]:
    """Panel B: Live 3D LIBERO MuJoCo Closed-Loop SR across Spatial, Object, Goal, 10."""
    suites_to_run = target_suites or SUITES
    results: dict[str, Any] = {m: {"suites": {}, "per_task": []} for m in models_by_mode}

    for suite in suites_to_run:
        b = benchmark.get_benchmark_dict()[suite]()
        max_steps = 320 if suite == "libero_10" else 230
        suite_hits = {m: [] for m in models_by_mode}
        suite_lat = {m: [] for m in models_by_mode}

        for tid in range(b.get_num_tasks()):
            task = b.get_task(tid)
            hdf_path = match_hdf5_for_task(task, by_suite_files[suite])
            env = make_task_env(task, resolution=128)
            e_task = siglip.encode_texts([task.language.strip()]).to(device)

            demo_records = []
            with h5py.File(hdf_path, "r") as hf:
                demo_keys = sorted(
                    list(hf["data"].keys()),
                    key=lambda k: int(k.split("_")[-1]),
                )
                # Evaluate on held-out demos 20..20+episodes_per_task-1
                eval_keys = demo_keys[20 : 20 + episodes_per_task]
                for dk in eval_keys:
                    d_grp = hf["data"][dk]
                    demo_records.append({
                        "init_state": d_grp["states"][0],
                        "av": np.transpose(d_grp["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy(),
                        "wr": np.transpose(d_grp["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy(),
                        "pr_raw": extract_proprio_from_hdf5_obs(d_grp["obs"]),
                    })

            for mode, (model, payload) in models_by_mode.items():
                p_mean = payload["proprio_mean"]
                p_std = payload["proprio_std"]

                task_hits = []
                for drec in demo_records:
                    z_goal_traj = None
                    if mode == "visual_intact":
                        d_pr = ((drec["pr_raw"] - p_mean) / p_std).astype(np.float32)
                        _, z_goal_traj = model.encode_single(
                            torch.from_numpy(drec["av"]).to(device),
                            torch.from_numpy(drec["wr"]).to(device),
                            torch.from_numpy(d_pr).to(device),
                        )
                    ep_out = run_closed_loop_episode(
                        env=env,
                        init_state=drec["init_state"],
                        model=model,
                        mode=mode,
                        proprio_mean=p_mean,
                        proprio_std=p_std,
                        device=device,
                        e_siglip=e_task,
                        z_goal_traj=z_goal_traj,
                        max_steps=max_steps,
                        replan_every=5,
                        record_frames=False,
                    )
                    task_hits.append(float(ep_out["success"]))
                    suite_lat[mode].append(ep_out["mean_latency_ms"])

                sr = float(np.mean(task_hits))
                suite_hits[mode].extend(task_hits)
                results[mode]["per_task"].append(
                    {"suite": suite, "task_id": tid, "language": task.language, "sr": sr}
                )

            print(
                f"[{suite} task {tid}/9] "
                + " | ".join(
                    f"{m}: {results[m]['per_task'][-1]['sr']*100:.0f}%"
                    for m in models_by_mode
                )
                + f" ({task.language})",
                flush=True,
            )
            env.close()

        for mode in models_by_mode:
            results[mode]["suites"][suite] = {
                "sr": float(np.mean(suite_hits[mode])),
                "n_episodes": len(suite_hits[mode]),
                "mean_plan_latency_ms": float(np.mean(suite_lat[mode])),
            }
        print(
            f"=== SUITE SUMMARY {suite} === "
            + " | ".join(
                f"{m}: {results[m]['suites'][suite]['sr']*100:.1f}%"
                for m in models_by_mode
            ),
            flush=True,
        )

    for mode in models_by_mode:
        macro = float(np.mean([results[mode]["suites"][s]["sr"] for s in suites_to_run]))
        results[mode]["overall_macro_sr"] = macro

    return results


@torch.no_grad()
def run_live_demos(
    platonic_model: Any,
    payload: dict[str, Any],
    siglip: SigLIPEmbedder,
    by_suite_files: dict[str, list[str]],
    demos_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Generate Demo 1 (Identical Frame -> 3 Trajectories) and Demo 2 (Unseen Adverb Speed & Live Reversal)."""
    demos_dir.mkdir(parents=True, exist_ok=True)
    p_mean = payload["proprio_mean"]
    p_std = payload["proprio_std"]

    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks_by_lang = {b_goal.get_task(i).language.strip(): b_goal.get_task(i) for i in range(b_goal.get_num_tasks())}

    target_langs = [
        "put the bowl on the stove",
        "turn on the stove",
        "put the bowl on the plate",
    ]
    # Load ONE SINGLE shared initial MuJoCo state st0 from held-out demo_20
    base_demo_task = tasks_by_lang[target_langs[0]]
    base_demo_hdf = match_hdf5_for_task(base_demo_task, by_suite_files["libero_goal"])
    with h5py.File(base_demo_hdf, "r") as hf:
        shared_st0 = hf["data/demo_20/states"][0]

    # --- DEMO 1: Pixel-Identical Starting Frame -> 3 Divergent 3D Trajectories ---
    branch_runs = []
    for lang in target_langs:
        t_obj = tasks_by_lang[lang]
        env = make_task_env(t_obj, resolution=128)
        e_txt = siglip.encode_texts([lang]).to(device)
        out = run_closed_loop_episode(
            env=env,
            init_state=shared_st0,
            model=platonic_model,
            mode="platonic_intact",
            proprio_mean=p_mean,
            proprio_std=p_std,
            device=device,
            e_siglip=e_txt,
            max_steps=220,
            replan_every=5,
            record_frames=True,
        )
        env.close()
        branch_runs.append(out)

    # Verify pixel-for-pixel identical frame 0 across all 3 rollouts!
    f0_diff_01 = float(np.abs(branch_runs[0]["frames"][0].astype(float) - branch_runs[1]["frames"][0].astype(float)).mean())
    f0_diff_02 = float(np.abs(branch_runs[0]["frames"][0].astype(float) - branch_runs[2]["frames"][0].astype(float)).mean())

    save_side_by_side_gif(
        panel_runs=branch_runs,
        titles=["Screen 1 (Identical I_0)", "Screen 2 (Identical I_0)", "Screen 3 (Identical I_0)"],
        subtitles=[
            '"put the bowl on the stove"',
            '"turn on the stove"',
            '"put the bowl on the plate"',
        ],
        out_gif=demos_dir / "demo1_identical_room_3branch.gif",
    )

    # --- DEMO 2A: Unseen Voice-Style Adverb Speed & Smoothness Control ---
    drawer_task = tasks_by_lang["open the middle drawer of the cabinet"]
    drawer_hdf = match_hdf5_for_task(drawer_task, by_suite_files["libero_goal"])
    with h5py.File(drawer_hdf, "r") as hf:
        drawer_st0 = hf["data/demo_20/states"][0]

    speed_prompts = [
        ("Slow / Gentle (Unseen)", "carefully and gently, open the middle drawer of the cabinet"),
        ("Steady / Normal (Unseen)", "steadily, not too slow, open the middle drawer of the cabinet"),
        ("Fast / Urgent (Unseen)", "hurry, rapidly open the middle drawer of the cabinet"),
    ]
    speed_runs = []
    for label, prompt in speed_prompts:
        env = make_task_env(drawer_task, resolution=128)
        e_txt = siglip.encode_texts([prompt]).to(device)
        out = run_closed_loop_episode(
            env=env,
            init_state=drawer_st0,
            model=platonic_model,
            mode="platonic_intact",
            proprio_mean=p_mean,
            proprio_std=p_std,
            device=device,
            e_siglip=e_txt,
            max_steps=340,
            replan_every=5,
            record_frames=True,
        )
        env.close()
        speed_runs.append(out)

    save_side_by_side_gif(
        panel_runs=speed_runs,
        titles=[p[0] for p in speed_prompts],
        subtitles=[
            '"carefully and gently..."',
            '"steadily, not too slow..."',
            '"hurry, rapidly..."',
        ],
        out_gif=demos_dir / "demo2_unseen_adverb_speed.gif",
    )

    # --- DEMO 2B: Continuous Live MuJoCo Push -> Unseen "pull the plate back from the stove" Reversal ---
    push_task = tasks_by_lang["push the plate to the front of the stove"]
    push_hdf = match_hdf5_for_task(push_task, by_suite_files["libero_goal"])
    with h5py.File(push_hdf, "r") as hf:
        push_st0 = hf["data/demo_20/states"][0]

    env = make_task_env(push_task, resolution=128)
    reset_env_done(env)
    obs = env.set_init_state(push_st0)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    e_fwd, e_rev = siglip.encode_texts([
        "push the plate to the front of the stove",
        "pull the plate back from the stove",
    ]).to(device)

    rev_frames = []
    eef_xy_trace = []
    plate_xy_trace = []
    phase_switch_step = None
    executed_buf: list[np.ndarray] = []
    prev_chunk = np.zeros((1, 35), dtype=np.float32)

    phase = "PUSH_FWD"
    post_switch_ticks = 0
    for step in range(200):
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        plate_pos = np.asarray(obs.get("plate_1_pos", eef_pos), dtype=np.float32)
        eef_xy_trace.append(eef_pos.tolist())
        plate_xy_trace.append(plate_pos.tolist())

        if step % 2 == 0:
            im = annotate_panel_frame(
                obs["agentview_image"][::-1].copy(),
                f"Live Counterfactual Switch ({phase})",
                '"push plate to stove"' if phase == "PUSH_FWD" else 'UNSEEN: "pull plate back..."',
                f"tick {step} | eef=({eef_pos[0]:+.2f},{eef_pos[1]:+.2f})",
                (110, 210, 255) if phase == "PUSH_FWD" else (255, 140, 110),
            )
            rev_frames.append(im)

        if step % 5 == 0:
            av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
            wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
            pr_norm = ((extract_proprio_from_env_obs(obs) - p_mean) / p_std)[None]
            if executed_buf:
                recent = np.stack(executed_buf[-5:], axis=0)
                pc = np.zeros((5, 7), dtype=np.float32)
                pc[-len(recent) :] = recent
                prev_chunk = pc.reshape(1, 35)
            cur_e = e_fwd[None] if phase == "PUSH_FWD" else e_rev[None]
            act_chunk, _, _ = platonic_model.act_direct(
                torch.from_numpy(av).to(device),
                torch.from_numpy(wr).to(device),
                torch.from_numpy(pr_norm).to(device),
                torch.from_numpy(prev_chunk).to(device),
                mode="platonic_intact",
                e_siglip=cur_e,
            )
            cur_plan = act_chunk[0].cpu().numpy()

        action = cur_plan[step % 5].astype(np.float64)
        executed_buf.append(action.astype(np.float32))
        reset_env_done(env)
        obs, _, _, _ = env.step(action)

        if phase == "PUSH_FWD" and (env.check_success() or step == 105):
            phase = "PULL_REVERSAL"
            phase_switch_step = step + 1
            reset_env_done(env)
        elif phase == "PULL_REVERSAL":
            post_switch_ticks += 1
            if post_switch_ticks >= 65:
                break

    env.close()
    if rev_frames:
        for _ in range(8):
            rev_frames.append(rev_frames[-1])
        rev_frames[0].save(
            demos_dir / "demo3_live_counterfactual_reversal.gif",
            save_all=True,
            append_images=rev_frames[1:],
            duration=85,
            loop=0,
        )

    eef_arr_rev = np.array(eef_xy_trace)
    sw = phase_switch_step or (len(eef_arr_rev) // 2)
    disp_fwd = (eef_arr_rev[min(sw, len(eef_arr_rev)-1)] - eef_arr_rev[0]).tolist()
    disp_rev = (eef_arr_rev[-1] - eef_arr_rev[min(sw, len(eef_arr_rev)-1)]).tolist()
    dot_3d = float(np.dot(disp_fwd, disp_rev))

    return {
        "demo1_identical_frame_branching": {
            "frame0_l1_diff_0_vs_1": f0_diff_01,
            "frame0_l1_diff_0_vs_2": f0_diff_02,
            "branches": [
                {
                    "instruction": lang,
                    "success": r["success"],
                    "steps": r["steps"],
                    "mean_speed_cms": round(r["mean_speed_cms"], 2),
                    "terminal_eef_pos": r["eef_traj"][-1].round(4).tolist(),
                }
                for lang, r in zip(target_langs, branch_runs)
            ],
        },
        "demo2_unseen_adverb_speed": [
            {
                "label": lbl,
                "prompt": prm,
                "success": r["success"],
                "steps": r["steps"],
                "mean_speed_cms": round(r["mean_speed_cms"], 2),
                "jerk": round(r["jerk"], 4),
            }
            for (lbl, prm), r in zip(speed_prompts, speed_runs)
        ],
        "demo3_live_reversal": {
            "switched_at_step": phase_switch_step,
            "eef_disp_forward_m": [round(x, 4) for x in disp_fwd],
            "eef_disp_reversal_m": [round(x, 4) for x in disp_rev],
            "forward_vs_reversal_3d_dot": round(dot_3d, 5),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="./runs")
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--suites", type=str, default="")
    parser.add_argument("--out-file", type=str, default="")
    parser.add_argument("--demos-only", action="store_true")
    parser.add_argument("--skip-demos", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    runs_dir = Path(args.runs_dir)
    siglip = SigLIPEmbedder(device="cuda")
    by_suite_files = discover_libero_hdf5s()

    models_by_mode = {}
    modes_needed = ["platonic_intact"] if args.demos_only else ["visual_intact", "frame_align", "platonic_intact"]
    for mode in modes_needed:
        ckpt = runs_dir / f"{mode}.pt"
        if ckpt.exists():
            models_by_mode[mode] = load_trained_model(ckpt, device=device)

    if not args.demos_only:
        target_suites = [s.strip() for s in args.suites.split(",") if s.strip()] or None
        print(f"=== Starting Live 3D LIBERO MuJoCo Closed-Loop Evaluation ({target_suites or SUITES}) ===", flush=True)
        cl_results = evaluate_four_suites(
            models_by_mode=models_by_mode,
            siglip=siglip,
            by_suite_files=by_suite_files,
            episodes_per_task=args.episodes_per_task,
            device=device,
            target_suites=target_suites,
        )
        out_path = Path(args.out_file) if args.out_file else (runs_dir / "mujoco_closedloop.json")
        with open(out_path, "w") as f:
            json.dump(cl_results, f, indent=2)
        print(f"Saved {out_path}!", flush=True)

    if (not args.skip_demos) and ("platonic_intact" in models_by_mode):
        print("=== Running Live 3-Screen & Speed/Reversal Demos ===", flush=True)
        plat_model, plat_payload = models_by_mode["platonic_intact"]
        demo_metrics = run_live_demos(
            platonic_model=plat_model,
            payload=plat_payload,
            siglip=siglip,
            by_suite_files=by_suite_files,
            demos_dir=runs_dir / "demos",
            device=device,
        )
        with open(runs_dir / "demos_metrics.json", "w") as f:
            json.dump(demo_metrics, f, indent=2)
        print(json.dumps(demo_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
