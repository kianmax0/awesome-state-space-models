# Models

[Back to Awesome State Space Models](../README.md)

Model families and representative research papers. This initial selection covers RSSM-based world models and structured or selective SSMs; broader model-family coverage remains to be curated.

Each paper has one canonical entry here. The [learning guide](learning-resources.md) links to these entries from its suggested paths; resources whose primary purpose is teaching are cataloged in Learning Resources.

## Contents

- [Deep Probabilistic Models and World Models](#deep-probabilistic-models-and-world-models)
- [Structured and Selective SSMs](#structured-and-selective-ssms)

## Deep Probabilistic Models and World Models

### PlaNet

- **[Learning Latent Dynamics for Planning from Pixels — PlaNet][planet]** — Danijar Hafner et al., ICML 2019. `Foundational paper, talk, and code · Advanced · Free`. Study a recurrent state-space model combining deterministic and stochastic latent components, learned from images and used for planning. Read the model and inference construction before the planning and latent-overshooting extensions.

### Dreamer

- **[Dream to Control: Learning Behaviors by Latent Imagination — Dreamer][dreamer]** — Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi, ICLR 2020. `Foundational paper, videos, and code · Advanced · Free`. Learn how a latent world model can support policy and value learning from imagined trajectories. Read after PlaNet to compare planning with behavior learning through the model.

## Structured and Selective SSMs

### S5

- **[Simplified State Space Layers for Sequence Modeling — S5][s5]** — Jimmy T. H. Smith, Andrew Warrington, and Scott W. Linderman, ICLR 2023. `Foundational paper and JAX implementation · Advanced · Free`. Compare S4's bank of single-input, single-output systems with a multi-input, multi-output state-space layer and its parallel-scan implementation. [Official code][s5-code].

### Mamba

- **[Mamba: Linear-Time Sequence Modeling with Selective State Spaces][mamba]** — Albert Gu and Tri Dao, 2023 preprint. `Foundational paper and implementation · Advanced · Free`. Learn why input-dependent selection changes the state-space computation and motivates a hardware-aware recurrent scan. Focus on the selective mechanism and architecture after understanding the time-invariant S4 case. [Official code][mamba-code].

*Source links and descriptions reviewed: 2026-12-02. This is an initial selection; broader model-family coverage remains to be curated.*

[planet]: https://danijar.com/project/planet/
[dreamer]: https://danijar.com/project/dreamer/
[s5]: https://arxiv.org/abs/2208.04933
[s5-code]: https://github.com/lindermanlab/S5
[mamba]: https://arxiv.org/abs/2312.00752
[mamba-code]: https://github.com/state-spaces/mamba
