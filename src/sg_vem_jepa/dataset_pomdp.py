"""Episodic Multi-Stride LIBERO Dataset for POMDP / Long-Horizon Memory Training.

Improvements over `dataset.py`:
  1. Configurable suite subset (`suites=["libero_10"]`, `["libero_10", "libero_goal"]`,
     or all 4 suites) so Free Colab T4 (12.7 GB RAM) never OOMs.
  2. Returns chunk-aligned causal episodic prefix keyframes (`num_prefix=8` frames from
     `[0, t0)` always anchored at `t = 0`), matching `OnlineEpisodicMemoryBuffer` bit-for-bit.
  3. Returns normalized progress targets (`frame_idx / (L - 1)`) and stage labels
     (`stage2_mask`: progress >= 0.40) for POMDP stage-aliasing evaluation.
"""

from __future__ import annotations

import json
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from sg_vem_jepa.dataset import (
    SEEN_FAST_PREFIXES,
    SEEN_SLOW_PREFIXES,
    SUITES,
    EpisodeRecord,
    LiberoMultiStrideDataset,
    SigLIPEmbedder,
    discover_libero_hdf5s,
    extract_proprio_from_hdf5_obs,
)
from sg_vem_jepa.temporal_memory import sample_strided_prefix_ticks


class LiberoEpisodicDataset(Dataset):
    """Multi-stride LIBERO dataset returning both local window [W] and episodic prefix [M]."""

    def __init__(
        self,
        episodes: list[EpisodeRecord],
        text_emb_map: dict[str, torch.Tensor],
        window_frames: int = 6,
        num_prefix: int = 8,
        chunk_steps: int = 5,
        goal_horizon_chunks: int = 5,
        enable_tempo_aug: bool = True,
        samples_per_epoch: int = 48000,
        is_val: bool = False,
        val_samples_per_ep: int = 10,
    ) -> None:
        self.episodes = episodes
        self.text_emb_map = text_emb_map
        self.window_frames = window_frames
        self.num_prefix = num_prefix
        self.chunk_steps = chunk_steps
        self.goal_horizon_chunks = goal_horizon_chunks
        self.enable_tempo_aug = enable_tempo_aug and (not is_val)
        self.samples_per_epoch = samples_per_epoch
        self.is_val = is_val
        self.val_samples_per_ep = val_samples_per_ep

    def __len__(self) -> int:
        return len(self.episodes) * self.val_samples_per_ep if self.is_val else self.samples_per_epoch

    @staticmethod
    def _prev_action_chunk(
        actions: np.ndarray, fi: int, stride: int, chunk_steps: int = 5
    ) -> np.ndarray:
        if fi - stride >= 0:
            p_chunk = LiberoMultiStrideDataset._resample_action_chunk(actions, fi - stride, stride, chunk_steps)
        else:
            p_chunk = np.zeros((chunk_steps, 7), dtype=np.float32)
            avail = min(fi, chunk_steps)
            if avail > 0:
                scale = float(stride) / float(chunk_steps)
                p_chunk[-avail:] = actions[fi - avail : fi]
                p_chunk[-avail:, :6] = np.clip(p_chunk[-avail:, :6] * scale, -1.0, 1.0)
        return p_chunk.reshape(-1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.is_val:
            ep_idx = index // self.val_samples_per_ep
            slot = index % self.val_samples_per_ep
            ep = self.episodes[ep_idx]
            rng = np.random.RandomState(index * 9973 + 17)
            stride = self.chunk_steps
            text_key = ep.instruction
        else:
            ep = self.episodes[np.random.randint(0, len(self.episodes))]
            rng = np.random
            u = rng.rand()
            if (not self.enable_tempo_aug) or u < 0.70:
                stride = 5
                text_key = ep.instruction
            elif u < 0.85:
                stride = 2
                pref = SEEN_SLOW_PREFIXES[rng.randint(0, len(SEEN_SLOW_PREFIXES))]
                text_key = pref + ep.instruction
            else:
                stride = 8
                pref = SEEN_FAST_PREFIXES[rng.randint(0, len(SEEN_FAST_PREFIXES))]
                text_key = pref + ep.instruction

        L = len(ep.actions)
        T = self.window_frames
        max_start = max(1, L - (T - 1) * stride - 1)

        if self.is_val:
            # Spread validation samples evenly from early Stage 1 to late Stage 2
            frac = float(slot) / float(max(1, self.val_samples_per_ep - 1))
            t0 = int(round(frac * (max_start - 1)))
        else:
            t0 = int(rng.randint(0, max_start))

        frame_idxs = [min(t0 + k * stride, L - 1) for k in range(T)]

        # Chunk-aligned causal episodic prefix strictly before t0, always anchored at tick 0
        prefix_ticks, prefix_valid = sample_strided_prefix_ticks(
            t0=t0,
            stride=stride,
            num_prefix=self.num_prefix,
            jitter=(not self.is_val),
            rng=rng,
        )

        goal_offset = self.goal_horizon_chunks * stride
        goal_idx = min(frame_idxs[0] + goal_offset + int(rng.randint(0, 15)), L - 1)

        av_seq = ep.agentview[frame_idxs]
        wr_seq = ep.wrist[frame_idxs]
        pr_seq = ep.proprio[frame_idxs]

        av_goal = ep.agentview[goal_idx]
        wr_goal = ep.wrist[goal_idx]
        pr_goal = ep.proprio[goal_idx]

        act_chunks = []
        prev_chunks = []
        rev_chunks = []
        for fi in frame_idxs:
            chunk = LiberoMultiStrideDataset._resample_action_chunk(ep.actions, fi, stride, self.chunk_steps)
            act_chunks.append(chunk.reshape(-1))
            prev_chunks.append(self._prev_action_chunk(ep.actions, fi, stride, self.chunk_steps))

            r_chunk = chunk[::-1].copy()
            r_chunk[:, :6] = -r_chunk[:, :6]
            r_chunk[:, 6] = -r_chunk[:, 6]
            rev_chunks.append(r_chunk.reshape(-1))

        # Prefix tensors
        if self.num_prefix > 0:
            p_av = ep.agentview[prefix_ticks]
            p_wr = ep.wrist[prefix_ticks]
            p_pr = ep.proprio[prefix_ticks]
            p_prev = np.stack(
                [
                    self._prev_action_chunk(ep.actions, ti, stride, self.chunk_steps)
                    if v
                    else np.zeros(self.chunk_steps * 7, dtype=np.float32)
                    for ti, v in zip(prefix_ticks, prefix_valid)
                ],
                axis=0,
            )
            p_ticks_arr = np.asarray(prefix_ticks, dtype=np.float32)
            p_mask_arr = np.asarray(prefix_valid, dtype=np.bool_)
        else:
            p_av = np.zeros((0, 3, 128, 128), dtype=np.uint8)
            p_wr = np.zeros((0, 3, 128, 128), dtype=np.uint8)
            p_pr = np.zeros((0, 12), dtype=np.float32)
            p_prev = np.zeros((0, self.chunk_steps * 7), dtype=np.float32)
            p_ticks_arr = np.zeros((0,), dtype=np.float32)
            p_mask_arr = np.zeros((0,), dtype=np.bool_)

        local_ticks = np.asarray(frame_idxs, dtype=np.float32)
        local_progress = np.clip(local_ticks / float(max(1, L - 1)), 0.0, 1.0).astype(np.float32)

        return {
            "agentview": torch.from_numpy(av_seq),
            "wrist": torch.from_numpy(wr_seq),
            "proprio": torch.from_numpy(pr_seq),
            "goal_agentview": torch.from_numpy(av_goal),
            "goal_wrist": torch.from_numpy(wr_goal),
            "goal_proprio": torch.from_numpy(pr_goal),
            "action": torch.from_numpy(np.stack(act_chunks, axis=0)),
            "prev_action": torch.from_numpy(np.stack(prev_chunks, axis=0)),
            "rev_action": torch.from_numpy(np.stack(rev_chunks, axis=0)),
            "prefix_agentview": torch.from_numpy(p_av),
            "prefix_wrist": torch.from_numpy(p_wr),
            "prefix_proprio": torch.from_numpy(p_pr),
            "prefix_prev_action": torch.from_numpy(p_prev),
            "prefix_ticks": torch.from_numpy(p_ticks_arr),
            "prefix_mask": torch.from_numpy(p_mask_arr),
            "local_ticks": torch.from_numpy(local_ticks),
            "local_progress": torch.from_numpy(local_progress),
            "text_emb": self.text_emb_map[text_key],
            "base_text_emb": self.text_emb_map[ep.instruction],
            "stride": torch.tensor(float(stride), dtype=torch.float32),
            "task_id": torch.tensor(ep.global_task_id, dtype=torch.long),
        }


def load_selected_suites_corpus(
    siglip: SigLIPEmbedder,
    suites: list[str] | None = None,
    train_demos_per_task: int = 20,
    val_demos_per_task: int = 4,
    extra_data_root: str = "./data",
) -> dict[str, Any]:
    """Load selected LIBERO suites into RAM (memory-safe for Colab T4 when running libero_10)."""
    target_suites = suites or list(SUITES)
    by_suite = discover_libero_hdf5s(extra_data_root=extra_data_root)
    raw_train: list[EpisodeRecord] = []
    raw_val: list[EpisodeRecord] = []
    all_instructions: list[str] = []
    task_catalog: list[dict[str, Any]] = []

    global_tid = 0
    all_proprio_rows = []

    for suite in target_suites:
        files = by_suite.get(suite, [])
        if len(files) != 10:
            raise RuntimeError(
                f"Expected 10 HDF5 files for {suite} under {extra_data_root}, found {len(files)}"
            )
        for local_tid, fpath in enumerate(files):
            with h5py.File(fpath, "r") as hf:
                pinfo = json.loads(hf["data"].attrs["problem_info"])
                instruction = str(pinfo["language_instruction"]).strip()
                demo_keys = sorted(
                    list(hf["data"].keys()),
                    key=lambda k: int(k.split("_")[-1]),
                )
                selected = demo_keys[: train_demos_per_task + val_demos_per_task]
                for di, dk in enumerate(selected):
                    grp = hf["data"][dk]
                    av = np.transpose(grp["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy()
                    wr = np.transpose(grp["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy()
                    pr = extract_proprio_from_hdf5_obs(grp["obs"])
                    ac = grp["actions"][:].astype(np.float32)

                    rec = EpisodeRecord(
                        suite=suite,
                        task_id=local_tid,
                        global_task_id=global_tid,
                        hdf5_path=fpath,
                        demo_key=dk,
                        instruction=instruction,
                        agentview=av,
                        wrist=wr,
                        proprio=pr,
                        actions=ac,
                    )
                    if di < train_demos_per_task:
                        raw_train.append(rec)
                        all_proprio_rows.append(pr)
                    else:
                        raw_val.append(rec)

            all_instructions.append(instruction)
            task_catalog.append(
                {
                    "global_task_id": global_tid,
                    "suite": suite,
                    "local_task_id": local_tid,
                    "hdf5_path": fpath,
                    "instruction": instruction,
                }
            )
            global_tid += 1

    cat_pr = np.concatenate(all_proprio_rows, axis=0)
    proprio_mean = cat_pr.mean(axis=0).astype(np.float32)
    proprio_std = np.clip(cat_pr.std(axis=0), 1e-4, None).astype(np.float32)

    for rec in raw_train + raw_val:
        rec.proprio = ((rec.proprio - proprio_mean) / proprio_std).astype(np.float32)

    texts_to_encode = []
    for ins in all_instructions:
        texts_to_encode.append(ins)
        for p in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
            texts_to_encode.append(p + ins)
    embs = siglip.encode_texts(texts_to_encode)
    text_emb_map = {t: e for t, e in zip(texts_to_encode, embs)}
    w_lex, u_act = siglip.build_lexical_action_subspace()

    return {
        "suites": target_suites,
        "train_episodes": raw_train,
        "val_episodes": raw_val,
        "task_catalog": task_catalog,
        "text_emb_map": text_emb_map,
        "proprio_mean": proprio_mean,
        "proprio_std": proprio_std,
        "w_lex": w_lex,
        "u_act": u_act,
    }
