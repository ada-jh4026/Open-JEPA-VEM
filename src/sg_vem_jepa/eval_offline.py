"""Evaluate Cross-Modal Retrieval, Counterfactual T-0 Motor Reversal (Panel C), and Unseen Adverb Scaling (Panel A)."""

from __future__ import annotations
from sg_vem_jepa.checkpoint import read_checkpoint

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sg_vem_jepa.cka_losses import effective_rank, linear_cka
from sg_vem_jepa.dataset import SUITES, SigLIPEmbedder, load_four_suite_corpus
from sg_vem_jepa.models import UnifiedPlatonicJEPA


UNSEEN_ADVERB_PAIRS = [
    ("rapidly ", "gently "),
    ("hurry and ", "carefully "),
    ("swiftly ", "cautiously "),
    ("hastily ", "delicately "),
]

COUNTERFACTUAL_SPECS = [
    {
        "name": "Turn On vs\nTurn Off",
        "key": "turn_on_off",
        "task_substr": "turn on the stove",
        "pos_prompt": "turn on the stove",
        "neg_prompt": "turn off the stove",
        "motion_filter": "xy",
    },
    {
        "name": "Pick Up vs\nPut Down",
        "key": "pick_up_put_down",
        "task_substr": "pick up the black bowl",
        "pos_prompt": "pick up the black bowl",
        "neg_prompt": "put down the black bowl",
        "motion_filter": "lift",
    },
    {
        "name": "Push Away vs\nPull Back",
        "key": "push_pull",
        "task_substr": "push the plate to the front of the stove",
        "pos_prompt": "push the plate to the front of the stove",
        "neg_prompt": "pull the plate back from the stove",
        "motion_filter": "xy",
    },
    {
        "name": "Put In vs\nTake Out",
        "key": "put_in_take_out",
        "task_substr": "put the cream cheese in the bowl",
        "pos_prompt": "put the cream cheese in the bowl",
        "neg_prompt": "take the cream cheese out of the bowl",
        "motion_filter": "insert",
    },
    {
        "name": "Open vs\nClose",
        "key": "open_close",
        "task_substr": "open the middle drawer of the cabinet",
        "pos_prompt": "open the middle drawer of the cabinet",
        "neg_prompt": "close the middle drawer of the cabinet",
        "motion_filter": "xy",
    },
    {
        "name": "Move Left vs\nMove Right",
        "key": "left_right",
        "task_substr": "libero_goal",
        "pos_prompt": "move the gripper to the left",
        "neg_prompt": "move the gripper to the right",
        "motion_filter": "lateral",
    },
]


def load_trained_model(ckpt_path: Path, device: torch.device) -> tuple[UnifiedPlatonicJEPA, dict[str, Any]]:
    payload = read_checkpoint(ckpt_path, device)
    model = UnifiedPlatonicJEPA(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        w_lex=payload["w_lex"],
        u_act=payload["u_act"],
        pretrained_backbone=False,
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


@torch.no_grad()
def eval_retrieval_and_alignment(
    model: UnifiedPlatonicJEPA,
    mode: str,
    corpus: dict[str, Any],
    siglip: SigLIPEmbedder,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate held-out cross-modal cosine (`val_cos`), CKA, and 10-way suite instruction retrieval R@1."""
    val_eps = corpus["val_episodes"]
    catalog = corpus["task_catalog"]

    # Map suite -> 10 task instructions & their embeddings
    suite_tasks: dict[str, list[dict[str, Any]]] = {s: [] for s in SUITES}
    for item in catalog:
        suite_tasks[item["suite"]].append(item)

    suite_embs = {
        s: siglip.encode_texts([t["instruction"] for t in suite_tasks[s]]).to(device)
        for s in SUITES
    }

    cos_list = []
    m_all = []
    dz_all = []
    h_all = []
    z_all = []
    r1_hits = []
    r1_goal_hits = []

    for ep in val_eps:
        L = len(ep.actions)
        # Sample 6 evenly spaced interior transitions along the held-out episode
        t_idxs = np.linspace(5, max(6, L - 12), num=6, dtype=int)
        t_next = np.clip(t_idxs + 5, 0, L - 1)

        av0 = torch.from_numpy(ep.agentview[t_idxs]).to(device)
        wr0 = torch.from_numpy(ep.wrist[t_idxs]).to(device)
        pr0 = torch.from_numpy(ep.proprio[t_idxs]).to(device)
        av1 = torch.from_numpy(ep.agentview[t_next]).to(device)
        wr1 = torch.from_numpy(ep.wrist[t_next]).to(device)
        pr1 = torch.from_numpy(ep.proprio[t_next]).to(device)

        h0, z0 = model.encode_single(av0, wr0, pr0)
        _, z1 = model.encode_single(av1, wr1, pr1)
        dz = (z1 - z0).float()

        e_true = siglip.encode_texts([ep.instruction]).to(device).expand(len(t_idxs), -1)
        if mode == "platonic_intact":
            m_pred, _ = model.tangent_head(z0, e_true, detach_state=True)
        elif mode == "frame_align":
            m_pred, _ = model.frame_head.endpoint_intent(z0, e_true)
            m_pred = m_pred / 5.0
        else:
            # visual_intact uses oracle episode goal
            avg = torch.from_numpy(ep.agentview[-1:]).to(device).expand(len(t_idxs), -1, -1, -1)
            wrg = torch.from_numpy(ep.wrist[-1:]).to(device).expand(len(t_idxs), -1, -1, -1)
            prg = torch.from_numpy(ep.proprio[-1:]).to(device).expand(len(t_idxs), -1)
            _, zg = model.encode_single(avg, wrg, prg)
            m_pred = (zg - z0).float() / 5.0

        valid = dz.norm(dim=-1) > 1e-4
        if valid.any():
            c = F.cosine_similarity(m_pred[valid].float(), dz[valid].float(), dim=-1)
            cos_list.extend(c.cpu().tolist())

        m_all.append(m_pred.float().cpu())
        dz_all.append(dz.float().cpu())
        h_all.append(h0.float().cpu())
        z_all.append(z0.float().cpu())

        # Cross-modal retrieval R@1 among the 10 instructions in this suite
        if mode in ("platonic_intact", "frame_align"):
            cand_e = suite_embs[ep.suite]  # [10, 768]
            scores = []
            for k in range(cand_e.shape[0]):
                ek = cand_e[k : k + 1].expand(len(t_idxs), -1)
                if mode == "platonic_intact":
                    mk, _ = model.tangent_head(z0, ek, detach_state=True)
                    sc = F.cosine_similarity(mk.float(), dz, dim=-1).mean().item()
                else:
                    # Score both frame projection cosine & endpoint displacement cosine
                    mk, _ = model.frame_head.endpoint_intent(z0, ek)
                    zt_txt = model.frame_head.project_state(z1)
                    sc = 0.5 * F.cosine_similarity(mk.float(), dz, dim=-1).mean().item() + \
                         0.5 * F.cosine_similarity(zt_txt, F.normalize(ek.float(), dim=-1), dim=-1).mean().item()
                scores.append(sc)
            pred_idx = int(np.argmax(scores))
            hit = float(pred_idx == ep.task_id)
            r1_hits.append(hit)
            if ep.suite == "libero_goal":
                r1_goal_hits.append(hit)

    M = torch.cat(m_all, dim=0)
    DZ = torch.cat(dz_all, dim=0)
    H = torch.cat(h_all, dim=0)
    Z = torch.cat(z_all, dim=0)

    return {
        "val_tangent_cos": float(np.mean(cos_list)),
        "val_tangent_cka": float(linear_cka(M, DZ).item()),
        "retrieval_r1_all_suites": float(np.mean(r1_hits)) if r1_hits else 0.0,
        "retrieval_r1_libero_goal": float(np.mean(r1_goal_hits)) if r1_goal_hits else 0.0,
        "encoder_eff_rank": effective_rank(H),
        "projector_eff_rank": effective_rank(Z),
    }


@torch.no_grad()
def eval_counterfactual_motor_reversal(
    model: UnifiedPlatonicJEPA,
    mode: str,
    corpus: dict[str, Any],
    siglip: SigLIPEmbedder,
    device: torch.device,
    samples_per_cat: int = 30,
) -> dict[str, Any]:
    """Panel C: Zero-Shot Counterfactual T-0 Motor Action Reversal from Identical Image."""
    all_eps = corpus["val_episodes"] + corpus["train_episodes"][:120]
    results_by_cat = {}
    all_motor_rev = []
    all_latent_rev = []

    for spec in COUNTERFACTUAL_SPECS:
        e_pos, e_neg = siglip.encode_texts([spec["pos_prompt"], spec["neg_prompt"]]).to(device)
        candidates = []

        for ep in all_eps:
            if spec["key"] == "left_right":
                if ep.suite != "libero_goal":
                    continue
            else:
                if spec["task_substr"] not in ep.instruction:
                    continue

            L = len(ep.actions)
            for t in range(3, L - 6, 3):
                act_chunk = ep.actions[t : t + 5]  # [5, 7]
                pose_vel = act_chunk[:, :3]        # [5, 3] (dx, dy, dz)
                mean_vel = pose_vel.mean(axis=0)
                speed = float(np.linalg.norm(mean_vel))
                if speed < 0.12:
                    continue
                mf = spec["motion_filter"]
                if mf == "lift" and mean_vel[2] < 0.12:
                    continue
                if mf == "insert" and mean_vel[2] > -0.08:
                    continue
                if mf == "lateral" and abs(mean_vel[1]) < 0.12:
                    continue

                prev_chunk = np.zeros((5, 7), dtype=np.float32)
                if t >= 5:
                    prev_chunk = ep.actions[t - 5 : t]
                candidates.append((ep, t, act_chunk.reshape(-1), prev_chunk.reshape(-1), mean_vel))

        # Deterministic subsample of active states
        if len(candidates) > samples_per_cat:
            idxs = np.linspace(0, len(candidates) - 1, num=samples_per_cat, dtype=int)
            candidates = [candidates[i] for i in idxs]

        motor_hits = []
        latent_hits = []
        action_cos_list = []

        for ep, t, gt_act, prev_act, mean_vel in candidates:
            av = torch.from_numpy(ep.agentview[t : t + 1]).to(device)
            wr = torch.from_numpy(ep.wrist[t : t + 1]).to(device)
            pr = torch.from_numpy(ep.proprio[t : t + 1]).to(device)
            pa = torch.from_numpy(prev_act[None, :]).to(device)

            act_pos, _, m_pos = model.act_direct(
                av, wr, pr, pa, mode=mode, e_siglip=e_pos[None, :]
            )
            act_neg, _, m_neg = model.act_direct(
                av, wr, pr, pa, mode=mode, e_siglip=e_neg[None, :]
            )

            # Compare 6-DoF spatial/angular velocity chunks from the IDENTICAL image!
            vp = act_pos[0, :, :6].reshape(-1).float()
            vn = act_neg[0, :, :6].reshape(-1).float()
            v_gt = torch.from_numpy(gt_act.reshape(5, 7)[:, :6].reshape(-1)).to(device).float()

            lat_cos = F.cosine_similarity(m_pos.float(), m_neg.float(), dim=-1).item()
            act_cos = F.cosine_similarity(vp[None], vn[None], dim=-1).item()

            # Reference forward physical velocity vector
            if spec["key"] == "left_right":
                v_ref = vp
            else:
                v_ref = v_gt

            # True counterfactual T-0 motor reversal: reversed prompt produces negative inner product
            # with the forward physical motor velocity (50.0% random chance baseline)
            reversed_ok = float((torch.dot(vn, v_ref).item() < 0.0) and (act_cos < 0.0))
            motor_hits.append(reversed_ok)
            latent_hits.append(float(lat_cos < 0.0))
            action_cos_list.append(act_cos)

        cat_sr = float(np.mean(motor_hits)) if motor_hits else 0.0
        results_by_cat[spec["key"]] = {
            "label": spec["name"],
            "n": len(motor_hits),
            "motor_reversal_rate": cat_sr,
            "latent_reversal_rate": float(np.mean(latent_hits)) if latent_hits else 0.0,
            "mean_pos_neg_action_cos": float(np.mean(action_cos_list)) if action_cos_list else 0.0,
        }
        all_motor_rev.extend(motor_hits)
        all_latent_rev.extend(latent_hits)

    return {
        "overall_motor_reversal_rate": float(np.mean(all_motor_rev)) if all_motor_rev else 0.0,
        "overall_latent_reversal_rate": float(np.mean(all_latent_rev)) if all_latent_rev else 0.0,
        "categories": results_by_cat,
    }


@torch.no_grad()
def eval_unseen_adverb_scaling(
    model: UnifiedPlatonicJEPA,
    mode: str,
    corpus: dict[str, Any],
    siglip: SigLIPEmbedder,
    device: torch.device,
) -> dict[str, Any]:
    """Panel A Group 4: Zero-Shot Unseen Adverb Antonym Scaling (%) on 160 held-out trials."""
    val_eps = corpus["val_episodes"]
    # Pick 1 representative held-out episode per task (40 tasks x 4 unseen adverb pairs = 160 trials)
    by_task: dict[int, Any] = {}
    for ep in val_eps:
        if ep.global_task_id not in by_task:
            by_task[ep.global_task_id] = ep

    hits = []
    speed_ratios = []
    tangent_ratios = []

    for tid in sorted(by_task.keys()):
        ep = by_task[tid]
        t = min(15, max(2, len(ep.actions) // 4))
        av = torch.from_numpy(ep.agentview[t : t + 1]).to(device)
        wr = torch.from_numpy(ep.wrist[t : t + 1]).to(device)
        pr = torch.from_numpy(ep.proprio[t : t + 1]).to(device)
        pa_np = ep.actions[t - 5 : t].reshape(1, -1) if t >= 5 else np.zeros((1, 35), dtype=np.float32)
        pa = torch.from_numpy(pa_np).to(device)

        e_base = siglip.encode_texts([ep.instruction]).to(device)
        act_base, _, m_base = model.act_direct(av, wr, pr, pa, mode=mode, e_siglip=e_base)
        v_base = act_base[0, :, :6].reshape(-1).float()

        for fast_adv, slow_adv in UNSEEN_ADVERB_PAIRS:
            e_fast, e_slow = siglip.encode_texts(
                [fast_adv + ep.instruction, slow_adv + ep.instruction]
            ).to(device)
            act_fast, _, m_fast = model.act_direct(av, wr, pr, pa, mode=mode, e_siglip=e_fast[None])
            act_slow, _, m_slow = model.act_direct(av, wr, pr, pa, mode=mode, e_siglip=e_slow[None])

            v_fast = act_fast[0, :, :6].reshape(-1).float()
            v_slow = act_slow[0, :, :6].reshape(-1).float()

            spd_fast = v_fast.norm().item()
            spd_slow = v_slow.norm().item()
            tan_fast = m_fast.float().norm().item()
            tan_slow = m_slow.float().norm().item()

            dir_preserved = (
                F.cosine_similarity(v_fast[None], v_base[None]).item() > 0.70
                and F.cosine_similarity(v_slow[None], v_base[None]).item() > 0.70
            )
            scaled_ok = float(dir_preserved and (spd_fast > 1.03 * spd_slow))
            hits.append(scaled_ok)
            speed_ratios.append(spd_fast / max(spd_slow, 1e-5))
            tangent_ratios.append(tan_fast / max(tan_slow, 1e-5))

    return {
        "unseen_adverb_scaling_accuracy": float(np.mean(hits)),
        "mean_fast_to_slow_motor_speed_ratio": float(np.mean(speed_ratios)),
        "mean_fast_to_slow_tangent_norm_ratio": float(np.mean(tangent_ratios)),
        "num_trials": len(hits),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="./runs")
    parser.add_argument("--out-json", type=str, default="./runs/offline_eval.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    runs_dir = Path(args.runs_dir)

    siglip = SigLIPEmbedder(device="cuda")
    corpus = load_four_suite_corpus(siglip=siglip, train_demos_per_task=20, val_demos_per_task=4)

    report: dict[str, Any] = {}
    for mode in ["visual_intact", "frame_align", "platonic_intact"]:
        ckpt = runs_dir / f"{mode}.pt"
        if not ckpt.exists():
            continue
        print(f"=== Offline Evaluation: {mode} ===", flush=True)
        model, _ = load_trained_model(ckpt, device=device)
        align_res = eval_retrieval_and_alignment(model, mode, corpus, siglip, device)
        res: dict[str, Any] = {"alignment": align_res}
        if mode in ("frame_align", "platonic_intact"):
            res["counterfactual_reversal"] = eval_counterfactual_motor_reversal(
                model, mode, corpus, siglip, device
            )
            res["unseen_adverb_scaling"] = eval_unseen_adverb_scaling(
                model, mode, corpus, siglip, device
            )
        print(json.dumps(res, indent=2), flush=True)
        report[mode] = res

    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved offline evaluation to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
