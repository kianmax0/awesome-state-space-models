# Awesome State Space Models

A curated collection of state-space models, their foundations, inference and learning methods, learning resources, software, datasets, and benchmarks.

The repository covers probabilistic state-space modeling, dynamical systems and control, and structured or selective state-space models for neural sequence modeling.

**Contents**

| Section | Scope | Status |
| --- | --- | --- |
| [Fundamentals and Taxonomy](#fundamentals-and-taxonomy) | Core concepts, terminology, and relationships between state-space modeling traditions | [Available](docs/fundamentals-and-taxonomy.md) |
| [Models](#models) | Model families and representative research papers | [Initial selection](docs/models.md) |
| [Inference and Learning](#inference-and-learning) | State estimation, parameter learning, and model selection | To be curated |
| [Learning Resources](#learning-resources) | Textbooks, courses, tutorials, and worked examples | [Available](docs/learning-resources.md) |
| [Software and Implementations](#software-and-implementations) | Libraries, reference implementations, and computational tools | [Available](docs/software-and-implementations.md) |
| [Datasets and Benchmarks](#datasets-and-benchmarks) | Datasets, evaluation tasks, metrics, and benchmark suites | To be curated |

Research papers and surveys are organized within the section matching their topic. Application areas are described within the relevant entries.

## Fundamentals and Taxonomy

**[Browse the foundations and taxonomy guide](docs/fundamentals-and-taxonomy.md)**

Definitions, equations, and comparison tables connecting probabilistic SSMs, dynamical systems and control, and neural sequence models:

- [Shared Language and Notation](docs/fundamentals-and-taxonomy.md#shared-language-and-notation) and [Three Uses of State-Space Models](docs/fundamentals-and-taxonomy.md#three-uses-of-state-space-models)
- [Core Equations and Assumptions](docs/fundamentals-and-taxonomy.md#core-equations-and-assumptions), with a position-velocity tracking example
- [Core Tasks](docs/fundamentals-and-taxonomy.md#core-tasks): filtering, prediction, smoothing, decoding, learning, and control
- [Taxonomy Axes](docs/fundamentals-and-taxonomy.md#taxonomy-axes) and [Representative Model Map](docs/fundamentals-and-taxonomy.md#representative-model-map)
- [System Properties](docs/fundamentals-and-taxonomy.md#system-properties): observability, reachability, stability, and identifiability
- [Continuous Time, Recurrence, and Convolution](docs/fundamentals-and-taxonomy.md#continuous-time-recurrence-and-convolution) and [Connections and Common Confusions](docs/fundamentals-and-taxonomy.md#connections-and-common-confusions)

Use [Start Here](docs/fundamentals-and-taxonomy.md#start-here) to navigate by question or [Foundational Reading](docs/fundamentals-and-taxonomy.md#foundational-reading) to find supporting textbooks, lecture notes, and primary papers.

## Models

**[Browse model families and papers](docs/models.md)**

Models organized by their assumptions and structure, including discrete-state, linear Gaussian, nonlinear, switching, hierarchical, continuous-time, and neural models.

Initial entries cover PlaNet, Dreamer, S5, and Mamba. Broader model-family coverage remains to be curated.

## Inference and Learning

Methods for inferring latent states and learning models: filtering, smoothing, decoding, parameter estimation, Bayesian inference, and model selection.

*To be curated.*

## Learning Resources

**[Browse the learning-resource collection](docs/learning-resources.md)**

39 annotated resources organized by format:

- [Books and Textbooks](docs/learning-resources.md#books-and-textbooks)
- [Courses and Lecture Notes](docs/learning-resources.md#courses-and-lecture-notes)
- [Tutorials and Explainers](docs/learning-resources.md#tutorials-and-explainers)
- [Hands-on Tutorials and Notebooks](docs/learning-resources.md#hands-on-tutorials-and-notebooks)

Use the [Start Here guide](docs/learning-resources.md#start-here) for a first resource or the [suggested learning paths](docs/learning-resources.md#suggested-learning-paths) for a sequence to follow. Entries include topic labels, difficulty levels, and access information.

## Software and Implementations

**[Browse the software and implementation collection](docs/software-and-implementations.md)**

36 annotated entries organized by their main purpose:

- [Probabilistic and Statistical SSM Libraries](docs/software-and-implementations.md#probabilistic-and-statistical-ssm-libraries)
- [HMMs and Switching Dynamics](docs/software-and-implementations.md#hmms-and-switching-dynamics)
- [Filtering, Tracking, and Sequential Monte Carlo](docs/software-and-implementations.md#filtering-tracking-and-sequential-monte-carlo)
- [Control and System Identification](docs/software-and-implementations.md#control-and-system-identification)
- [Deep Latent Dynamics and World Models](docs/software-and-implementations.md#deep-latent-dynamics-and-world-models)
- [Structured and Selective Sequence Models](docs/software-and-implementations.md#structured-and-selective-sequence-models)
- [Probabilistic Programming Backends](docs/software-and-implementations.md#probabilistic-programming-backends)

Use the [task-based selection guide](docs/software-and-implementations.md#start-here) to choose an entry point or the [framework index](docs/software-and-implementations.md#framework-index) to browse by Python, PyTorch, JAX, TensorFlow, R, Julia, Stan, or MATLAB. Each entry describes its model and method coverage, software type, computational stack, and practical limitations, with official source links.

## Datasets and Benchmarks

Datasets, evaluation tasks, metrics, and benchmark suites for state estimation, system identification, forecasting, sequence modeling, and learned dynamics.

*To be curated.*

