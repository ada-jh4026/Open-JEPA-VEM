---
tags:
- robotics
- pytorch
- libero
- world-model
---
# SG-VEM on LIBERO-10

Research checkpoints for simulated manipulation. Use the [Python package](https://github.com/ada-jh4026/Open-JEPA-VEM) and its checksum-verifying download script. These training dictionaries require the matching architecture and preprocessing. They are not Transformers AutoModel weights.

The Markov, local, prefix and surprise-gated policies were evaluated on development starts. Memory filtering and the blackout bridge are optional inference interventions. No real-world reliability or blind-test performance has been established. See EXPERIMENTS.md for limitations and the original upstream credits. The MIT license covers project code. Check underlying data and model terms before redistribution.
