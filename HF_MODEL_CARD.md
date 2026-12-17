---
tags:
- robotics
- pytorch
- libero
- world-model
---
# SG-VEM on LIBERO-10 (Open-JEPA-VEM)

Research checkpoints for simulated manipulation on LIBERO-10. Use the [Python package (`Open-JEPA-VEM`)](https://github.com/ada-jh4026/Open-JEPA-VEM) and its checksum-verifying download script (`python scripts/download_weights.py --repo-id Carlosssmart/Open-JEPA-VEM`). These training dictionaries require the matching architecture and preprocessing; they are not Transformers `AutoModel` weights.

## Evaluation summary (100 held-out episodes/condition: 50 dev starts `40–44` + 50 strictly held-out blind starts `45–49`)
- **Clean LIBERO-10:** Markov `36%` (`38%` dev / `34%` blind), Local `34%` (`32%` / `36%`), Ungated Prefix `32%` (`34%` / `30%`), SG-VEM uniform `38%` (`32%` / `44%`), SG-VEM + write filter `40%` (`40%` / `40%`).
- **Camera Blackout (20 ticks blind):** Markov `25%` (`28%` / `22%`), SG-VEM uniform `31%` (`30%` / `32%`), **SG-VEM + JEPA prediction bridge `39%` (`38%` / `40%`, `+8 pp` gain replicated on both splits)**.
- **Object Slip / Reset (tick 80):** Markov `9%` (`12%` / `6%`), SG-VEM uniform `8%` (`6%` / `10%`), SG-VEM + buffer reset `9%` (`6%` / `12%`).

Memory write filtering, blackout prediction bridging, and buffer reset are optional inference interventions evaluated on the same `sg_vem_hybrid.pt` weights. This is a single-seed (`3072`) simulation study; real-world reliability and multi-seed confidence intervals are not established. See [EXPERIMENTS.md](https://github.com/ada-jh4026/Open-JEPA-VEM/blob/main/EXPERIMENTS.md) for limitations and upstream credits. The MIT license covers project code; check underlying dataset and external model terms before redistribution.
