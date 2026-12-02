# Awesome State Space Models

A curated collection of state-space models, their foundations, inference and learning methods, learning resources, software, datasets, and benchmarks.

The repository covers probabilistic state-space modeling, dynamical systems and control, and structured or selective state-space models for neural sequence modeling.

**Contents**

| Section | Scope | Status |
| --- | --- | --- |
| [Fundamentals and Taxonomy](#fundamentals-and-taxonomy) | Core concepts, terminology, and relationships between state-space modeling traditions | [Available](docs/fundamentals-and-taxonomy.md) |
| [Models](#models) | Model families and representative research papers | [Available](docs/models.md) |
| [Inference and Learning](#inference-and-learning) | State estimation, parameter learning, system identification, and model selection | [Available](docs/inference-and-learning.md) |
| [Learning Resources](#learning-resources) | Textbooks, courses, tutorials, and worked examples | [Available](docs/learning-resources.md) |
| [Software and Implementations](#software-and-implementations) | Libraries, reference implementations, and computational tools | [Available](docs/software-and-implementations.md) |
| [Datasets and Benchmarks](#datasets-and-benchmarks) | Datasets, evaluation tasks, metrics, and benchmark suites | [Available](docs/datasets-and-benchmarks.md) |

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

52 annotated model and research entries organized into ten groups:

- [Discrete-State Models](docs/models.md#discrete-state-models)
- [Linear and Structural Models](docs/models.md#linear-and-structural-models)
- [Nonlinear and Non-Gaussian Models](docs/models.md#nonlinear-and-non-gaussian-models)
- [Switching and Hybrid Models](docs/models.md#switching-and-hybrid-models)
- [Factorial, Hierarchical, and Nonparametric Models](docs/models.md#factorial-hierarchical-and-nonparametric-models)
- [Gaussian-Process State-Space Models](docs/models.md#gaussian-process-state-space-models)
- [Continuous-Time Models](docs/models.md#continuous-time-models)
- [Deep Probabilistic Models](docs/models.md#deep-probabilistic-models)
- [Action-Conditioned World Models](docs/models.md#action-conditioned-world-models)
- [Structured and Selective SSMs](docs/models.md#structured-and-selective-ssms)

Use the [task-based starting guide](docs/models.md#start-here) to find a model, the [comparison and composition guide](docs/models.md#comparison-and-composition-guide) to distinguish overlapping design choices, or the [related-model notes](docs/models.md#related-models-and-boundaries) for GPFA, Koopman models, neural CDEs, LRU, and world models beyond RSSMs. Entries explain model structure and use, connect to tutorials and implementations, and identify representative primary sources.

## Inference and Learning

**[Browse the inference and learning guide](docs/inference-and-learning.md)**

Annotated methods organized by inference target and learning approach:

- [Exact Filtering, Smoothing, and Decoding](docs/inference-and-learning.md#exact-filtering-smoothing-and-decoding)
- [Gaussian and Ensemble Approximations](docs/inference-and-learning.md#gaussian-and-ensemble-approximations)
- [Sequential Monte Carlo](docs/inference-and-learning.md#sequential-monte-carlo)
- [Variational Inference and Message Passing](docs/inference-and-learning.md#variational-inference-and-message-passing)
- [Maximum Likelihood and EM](docs/inference-and-learning.md#maximum-likelihood-and-em)
- [Bayesian Parameter Inference](docs/inference-and-learning.md#bayesian-parameter-inference)
- [System Identification](docs/inference-and-learning.md#system-identification)
- [Deep Probabilistic Model Training](docs/inference-and-learning.md#deep-probabilistic-model-training)
- [Structured and Selective SSM Training](docs/inference-and-learning.md#structured-and-selective-ssm-training)
- [Model Selection and Diagnostics](docs/inference-and-learning.md#model-selection-and-diagnostics)

Use the [task-based selection guide](docs/inference-and-learning.md#start-here) to choose a method, the [target and objective map](docs/inference-and-learning.md#targets-objectives-and-guarantees) to distinguish state inference from parameter or neural-network training, and the [suggested method comparisons](docs/inference-and-learning.md#suggested-method-comparisons) to design an evaluation. Entries identify assumptions, approximation boundaries, primary references, and related implementations, with additional guidance on [streaming, continuous-time, and parallel computation](docs/inference-and-learning.md#online-continuous-time-and-computational-considerations).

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

**[Browse the datasets and benchmarks collection](docs/datasets-and-benchmarks.md)**

38 annotated resources organized by evaluation task:

- [Synthetic State Estimation and Data Assimilation](docs/datasets-and-benchmarks.md#synthetic-state-estimation-and-data-assimilation)
- [System Identification and Scientific Dynamics](docs/datasets-and-benchmarks.md#system-identification-and-scientific-dynamics)
- [Tracking and Localization](docs/datasets-and-benchmarks.md#tracking-and-localization)
- [Neural and Behavioral Dynamics](docs/datasets-and-benchmarks.md#neural-and-behavioral-dynamics)
- [Irregular Time Series and Missing Data](docs/datasets-and-benchmarks.md#irregular-time-series-and-missing-data)
- [Time-Series Forecasting](docs/datasets-and-benchmarks.md#time-series-forecasting)
- [Change Points and Anomaly Detection](docs/datasets-and-benchmarks.md#change-points-and-anomaly-detection)
- [Long-Range and General Sequence Modeling](docs/datasets-and-benchmarks.md#long-range-and-general-sequence-modeling)
- [Control and World Models](docs/datasets-and-benchmarks.md#control-and-world-models)

Use the [task-based selection guide](docs/datasets-and-benchmarks.md#start-here) to choose resources, the [metric guide](docs/datasets-and-benchmarks.md#evaluation-metrics) to define what to measure, and the [suggested evaluation packs](docs/datasets-and-benchmarks.md#suggested-evaluation-packs) to assemble a compact study. Entries distinguish datasets, fixed benchmark protocols, and simulators, with official links and notes on splits, access, and comparison limits.

