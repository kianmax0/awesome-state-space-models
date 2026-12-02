# Datasets and Benchmarks

[Back to Awesome State Space Models](../README.md)

38 annotated resources for evaluating state-space models, organized by the task being measured. The collection covers probabilistic latent-state models, dynamical systems and control, and structured or selective neural sequence models.

A useful evaluation starts with a claim: accurate state estimates, calibrated uncertainty, identifiable dynamics, useful forecasts, effective sequence memory, or successful control. These claims require different observations, targets, and protocols. The suggested uses below are editorial recommendations; published benchmark protocols and their official scores are identified separately.

For implementations, see [Software and Implementations](software-and-implementations.md); for model families, see [Models](models.md); for derivations and worked examples, see [Learning Resources](learning-resources.md).

## Contents

- [Start Here](#start-here)
- [Synthetic State Estimation and Data Assimilation](#synthetic-state-estimation-and-data-assimilation)
- [System Identification and Scientific Dynamics](#system-identification-and-scientific-dynamics)
- [Tracking and Localization](#tracking-and-localization)
- [Neural and Behavioral Dynamics](#neural-and-behavioral-dynamics)
- [Irregular Time Series and Missing Data](#irregular-time-series-and-missing-data)
- [Time-Series Forecasting](#time-series-forecasting)
- [Change Points and Anomaly Detection](#change-points-and-anomaly-detection)
- [Long-Range and General Sequence Modeling](#long-range-and-general-sequence-modeling)
- [Control and World Models](#control-and-world-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Designing a Fair Comparison](#designing-a-fair-comparison)
- [Suggested Evaluation Packs](#suggested-evaluation-packs)
- [Curation Notes](#curation-notes)

## Start Here

| Research goal | Suggested starting points | What the experiment can establish |
| --- | --- | --- |
| Check a filter or smoother against a known reference | [Reference synthetic problems](#reference-synthetic-problems), then [DAPPER](#dapper) | State estimation, posterior approximation, and sensitivity to noise or partial observations |
| Learn input-driven nonlinear dynamics | [Silverbox](#silverbox), [Wiener–Hammerstein](#wiener-hammerstein), [Cascaded Tanks](#cascaded-tanks) | Predictive dynamics and free-run simulation on held-out input/output records |
| Estimate pose or track multiple objects | [TUM RGB-D](#tum-rgbd), [EuRoC](#euroc), [nuScenes Tracking](#nuscenes) | Trajectory accuracy or online tracking under a fixed sensor/detection pipeline |
| Infer neural population dynamics | [NLB](#nlb) plus [CtDToolkit](#ctdtoolkit) | Held-out neural prediction on real data, paired with dynamics recovery on synthetic data |
| Model behavioral regimes | [CalMS21](#calms21), [IBL](#ibl), [TCPDBench](#tcpdbench) | Agreement with annotated behavior or change points; custom state discovery needs an explicit validation plan |
| Handle uneven observations and missing values | [Physiome-ODE](#physiome-ode), [PhysioNet 2012](#physionet-2012) | Forecasting across time gaps, or imputation under a specified masking protocol |
| Compare statistical or neural forecasters | [Monash](#monash), [M4](#m4), [GIFT-Eval](#gift-eval) | Point or probabilistic forecasts at matched horizons and information sets |
| Evaluate structured/selective SSM sequence layers | [LRA](#lra), [UCR/UEA](#ucr-uea), [Mamba diagnostics](#mamba-diagnostics) | Task accuracy, long-context processing, and selective memory |
| Study latent dynamics for decision-making | [DeepMind Control](#dm-control), [Crafter](#crafter), [MiniGrid Memory](#minigrid-memory) | Agent performance and memory-dependent behavior; add separate dynamics diagnostics when that is the research claim |

**Resource types**

- **Benchmark / benchmark suite:** a dataset or generator paired with a published evaluation protocol. Use the stated version and evaluator when comparing published results.
- **Dataset / archive:** observations and metadata that can support several tasks. A dataset name alone does not fix the split, preprocessing, or score.
- **Simulator / task family:** configurable synthetic sequences or interactive environments. The generator, observation interface, and evaluation budget form part of the experiment.

**Access:** links lead to official data, documentation, or author-maintained code. Most entries provide public data or generators; credentialed access is marked for MIMIC-IV. Check the linked source for dataset-specific terms, downloads, and submission requirements.

## Synthetic State Estimation and Data Assimilation

Use synthetic data when the experiment requires known hidden states, known parameters, or a reference posterior. Publishing the observation process is as necessary as publishing the underlying dynamics.

<a name="dapper"></a>

- **[DAPPER](https://nansencenter.github.io/DAPPER/)** · [Code and model configurations](https://github.com/nansencenter/DAPPER) · **Type:** Synthetic benchmark suite.

  **Data and use:** Twin experiments generate a state trajectory and noisy observations from specified dynamics and observation models. Cases include Lorenz-63 and Lorenz-96, making this a useful entry point for filtering and data assimilation under chaotic dynamics.

  **Evaluation and notes:** The suite provides state-error and uncertainty diagnostics, including RMSE and CRPS. Compare the same case configuration, observation schedule, initialization, and computational budget. Pin the configuration and code version; changing the observation operator or noise creates a different experiment.

<a name="stone-soup"></a>

- **[Stone Soup — tracking scenarios](https://stonesoup.readthedocs.io/en/latest/auto_examples/filters/Multi_Tracker_Example.html)** · **Type:** Simulator and worked comparison.

  **Data and use:** The linked example generates manoeuvring targets and nonlinear bearing-range detections, then compares several trackers on the same detections. Useful for nonlinear filtering, model mismatch, and tracking experiments.

  **Evaluation and notes:** The example includes Optimal Sub-Pattern Assignment (OSPA) and other tracking metrics. Record the motion model, clutter and detection assumptions, association method, and metric parameters. This is a reproducible scenario to extend; it does not establish one universal tracking leaderboard.

### Reference Synthetic Problems

The following are suggested experiment designs, separate from the 38 named resource entries. Use the linked reference implementation or publication to specify the exact model.

| Problem family | Why include it | Reference and required controls |
| --- | --- | --- |
| Linear Gaussian SSM / LDS | Check means, covariances, and marginal likelihood against exact Kalman filtering and smoothing before testing approximations | [Dynamax LGSSM API](https://probml.github.io/dynamax/api.html); specify state and observation dimensions, matrices, initial distribution, and process/measurement noise |
| Finite-state HMM, then switching LDS | Test discrete-state inference, regime changes, and sensitivity to the number of states | [Dynamax HMM examples](https://probml.github.io/dynamax/), [ssm switching-model notebooks](https://lindermanlab.github.io/ssm-docs/); HMM inference has an exact reference, while general SLDS inference needs its own approximation/reference specification |
| Nonlinear, non-Gaussian scalar model | Expose multimodal posteriors that a mean-error score can conceal | [Gordon, Salmond, and Smith (1993)](https://doi.org/10.1049/ip-f-2.1993.0015); use the publication's exact transition, squared observation, time indexing, and noise |
| Lorenz-63 / Lorenz-96 with partial observations | Stress state estimation and forecast stability in chaotic dynamics | [DAPPER cases](#dapper); specify integration step, observation interval, observed coordinates, noise, and assimilation window |
| Count observations from a latent dynamical system | Separate latent dynamics from a non-Gaussian observation likelihood | [Dynamax Poisson-LDS tutorial index](https://probml.github.io/dynamax/); specify the link function, firing-rate scale, observation bin width, and inference reference |

Across these problems, vary missing observations, irregular intervals, sequence length, state dimension, and model mismatch one factor at a time before combining them. Independent simulated trajectories should form the evaluation units.

## System Identification and Scientific Dynamics

For the first three entries, the [Nonlinear Benchmark reporting protocol](https://www.nonlinearbenchmark.org/results-reporting) supplies standardized loaders, data splits, and free-run simulation scoring. Its [Python package](https://github.com/MaartenSchoukens/nonlinear_benchmarks) also specifies initialization windows. Historical results can use different splits; the portal marks such results as legacy. The process-noise case below has a separate protocol.

<a name="silverbox"></a>

- **[Silverbox](https://www.nonlinearbenchmark.org/benchmarks/silverbox)** · **Type:** System-identification benchmark.

  **Data and use:** Measured input/output voltages from an electronic Duffing-like system with a cubic feedback nonlinearity. A compact real-system test for learning nonlinear state transitions.

  **Evaluation and notes:** Use the portal's prescribed free-run output RMSE, split, and initialization window. Report which test region is evaluated when discussing amplitude extrapolation. MATLAB and CSV data are linked from the official page; the physical internal state is not supplied as a complete latent-state target.

<a name="wiener-hammerstein"></a>

- **[Wiener–Hammerstein](https://www.nonlinearbenchmark.org/benchmarks/wiener-hammerstein)** · **Type:** System-identification benchmark.

  **Data and use:** Input/output records from a static nonlinearity between two linear dynamical blocks. Useful for testing whether a learned model captures dynamics on both sides of the nonlinearity.

  **Evaluation and notes:** Follow the official estimation/test split and free-run simulation metric. A prediction experiment that repeatedly conditions on measured test outputs must be reported separately from the portal's simulation score.

<a name="cascaded-tanks"></a>

- **[Cascaded Tanks with Overflow](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks)** · **Type:** System-identification benchmark.

  **Data and use:** A pump drives two connected tanks. Short input/output records combine smooth fluid dynamics with overflow nonlinearities, providing a useful small-data identification problem.

  **Evaluation and notes:** Use the official split, initialization rules, and free-run output score. Describe how the initial state is inferred and how overflow is represented; these choices affect comparisons between physical and learned state models.

<a name="wiener-hammerstein-process-noise"></a>

- **[Wiener–Hammerstein with Process Noise](https://www.nonlinearbenchmark.org/benchmarks/wiener-hammerstein-process-noise)** · **Type:** Stochastic system-identification benchmark.

  **Data and use:** A separate measured system with dominant process noise before the static nonlinearity. Particularly relevant when stochastic disturbances propagate through nonlinear dynamics.

  **Evaluation and notes:** Follow the original benchmark description and supplied estimation/test records. As checked in December 2026, this case is not supported by the portal's standardized loader and results-submission workflow. Do not transfer the original Wiener–Hammerstein case's data or protocol by name alone.

<a name="pdebench"></a>

- **[PDEBench](https://github.com/pdebench/PDEBench)** · [Paper](https://arxiv.org/abs/2210.07182) · **Type:** Scientific-dynamics benchmark suite.

  **Data and use:** Simulated partial differential equation trajectories for forward prediction and inverse problems. Useful for spatially extended dynamics, reduced latent models, and multi-step rollout evaluation.

  **Evaluation and notes:** Published metrics include RMSE and normalized RMSE, with additional boundary, conservation, and frequency-sensitive diagnostics. Record the equation, parameter range, resolution, rollout horizon, and initial/boundary conditions. A partially observed filtering task requires an additional observation/noise specification; it is a custom extension of the original benchmark.

## Tracking and Localization

These resources assess estimators within sensor-processing pipelines. State the sensor modality and any fixed detector or feature extractor so that a change in perception is distinguishable from a change in filtering.

<a name="kitti"></a>

- **[KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)** · **Type:** Odometry benchmark.

  **Data and use:** Driving sequences for visual, lidar, or combined trajectory estimation. Sequences 00–10 have public ground-truth poses; 11–21 are reserved for official evaluation without public ground truth.

  **Evaluation and notes:** Official scores average translation error in percent and rotation error in degrees per meter over 100–800 m trajectory segments. Use the published evaluator, one parameter setting across sequences, and a declared training/validation protocol. Report the sensor configuration and any pose alignment. Official downloads require a KITTI account; check the site's separate submission eligibility rules.

<a name="tum-rgbd"></a>

- **[TUM RGB-D SLAM Dataset and Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)** · [Benchmark paper](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf) · **Type:** RGB-D trajectory benchmark.

  **Data and use:** Indoor RGB-D recordings with motion-capture trajectory ground truth. Useful for camera-motion estimation and comparison of trajectory drift.

  **Evaluation and notes:** Use absolute trajectory error (ATE) and relative pose error (RPE) with the stated association, alignment, and time/distance interval. Publish the sequence subset and tracking failures alongside averages.

<a name="euroc"></a>

- **[EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/)** · **Type:** Visual-inertial dataset.

  **Data and use:** Stereo images, synchronized inertial measurements, calibration, and motion ground truth from a micro aerial vehicle. Suitable for visual-inertial filtering and smoothing.

  **Evaluation and notes:** Define the sequence set, trajectory metric, alignment, initialization, and sensor time handling. The official page documents ground-truth accuracy and synchronization limitations. ATE/RPE are useful suggested scores, but the dataset name does not fix a unique evaluation implementation.

<a name="nuscenes"></a>

- **[nuScenes Tracking](https://www.nuscenes.org/tracking)** · [Official tracking evaluator](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md) · **Type:** Online multi-object tracking benchmark.

  **Data and use:** Autonomous-driving data for 3D object tracks from camera, lidar, or radar. Provided detections can help isolate tracking and data association from detection quality.

  **Evaluation and notes:** AMOTA is the principal ranking metric; the evaluator also reports AMOTP and other tracking diagnostics. The official online protocol permits current and past sensor data. Validation is scored locally; withheld-test evaluation uses the Hugging Face submission route linked in the devkit. State which detections and sensor modalities are used, and follow the dataset's download terms and evaluation-account requirements.

## Neural and Behavioral Dynamics

Real recordings usually do not reveal a unique ground-truth latent coordinate system. Pair predictive evaluation on recordings with synthetic recovery experiments when making claims about the inferred dynamics.

<a name="nlb"></a>

- **[Neural Latents Benchmark ’21 (NLB)](https://neurallatents.github.io/)** · [Data tools and evaluator](https://github.com/neurallatents/nlb_tools) · **Type:** Neural latent-model benchmark suite.

  **Data and use:** Neural population spiking datasets for evaluating models that infer shared latent dynamics. The central co-smoothing task predicts held-out neurons from the observed population.

  **Evaluation and notes:** The primary score is held-out log-likelihood improvement over a mean-rate baseline, expressed in bits per spike. Forward prediction, PSTH matching, and behavioral decoding provide additional dataset-specific tests. **EvalAI submissions closed in January 2026; previously private test targets are available for local evaluation.** Keep model selection on validation data after downloading those targets.

<a name="ctdtoolkit"></a>

- **[Computation-through-Dynamics Toolkit (CtDToolkit)](https://github.com/snel-repo/ComputationThroughDynamicsToolkit)** · **Type:** Synthetic neural datasets and evaluation toolkit.

  **Data and use:** Generates neural-like observations from task-trained systems with accessible states, rates, and inputs. Complements NLB by making the generating dynamics available for investigation.

  **Evaluation and notes:** The toolkit provides Rate R², State R², and Input R², plus dynamics diagnostics such as cycle consistency. State R² compares inferred and generating activity after affine alignment. Specify the teacher system, observation generation, and external-input availability. Compare dynamics as well as spike reconstruction; known teacher variables make this possible.

<a name="falcon"></a>

- **[FALCON](https://snel-repo.github.io/falcon/)** · [Official evaluator](https://github.com/snel-repo/falcon-challenge/blob/main/falcon_challenge/evaluator.py) · **Type:** Neural decoding benchmark.

  **Data and use:** Neural and behavioral recordings for evaluating decoding across sessions with limited calibration data. Useful for adaptive state models and robustness to recording drift.

  **Evaluation and notes:** Follow the chosen challenge release's held-in/held-out day partitions and calibration allowance. Use its task-specific decoding score, such as movement R² or handwriting word error rate. This evaluates generalization of a decoder across sessions; it does not directly measure recovery of a latent neural state.

<a name="calms21"></a>

- **[Caltech Mouse Social Interactions (CalMS21)](https://data.caltech.edu/records/s0vdx-0k302)** · [Evaluation protocol](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/7f1de29e6da19d22b51c68001e7e0e54-Paper-round1.pdf) · **Type:** Behavioral benchmark dataset.

  **Data and use:** Dyadic mouse pose trajectories with framewise social-behavior annotations and additional unlabeled sequences. Useful for evaluating temporal classifiers, HMMs, or duration-aware state models against annotated behaviors.

  **Evaluation and notes:** Published tasks address standard classification, annotator transfer, and learning new behaviors from limited labels, using class-averaged F1 and mean average precision. Preserve the task's split and label definitions. Human labels validate a particular behavioral interpretation; they do not identify every possible latent regime.

<a name="ibl"></a>

- **[International Brain Laboratory — Brain-wide Map](https://www.iblcore.org/resources/data/brainwide-map/)** · [Behavior dataset](https://www.iblcore.org/resources/data/behavior/) · **Type:** Neural and behavioral datasets.

  **Data and use:** Neuropixels recordings aligned with a standardized visual decision task and behavioral measurements. The related trial-level behavior collection is useful for modeling changes in strategy, for example with input-driven HMMs.

  **Evaluation and notes:** Access is provided through the official data tools and releases. Define the task, inclusion criteria, subject/session split, and score; held-out spike likelihood or held-out choice likelihood are suggested options for different questions. Pin a data release and avoid treating trials from the same animal as independent evidence of cross-animal generalization.

For additional recordings, the [DANDI Archive](https://dandiarchive.org/) provides versioned neurophysiology datasets. It is a discovery and access resource; a reproducible benchmark still needs a named Dandiset version, selected sessions, split, and evaluation code.

## Irregular Time Series and Missing Data

Distinguish interpolation within an observed interval, imputation of masked values, forecasting beyond the observation window, and prediction of an external label. Using the same patient records for these tasks does not make their scores interchangeable.

<a name="physiome-ode"></a>

- **[Physiome-ODE](https://kloetergensc.github.io/Physiome-ODE/)** · [Generators, data, and baselines](https://github.com/kloetergensc/Physiome-ODE) · **Type:** Synthetic irregular-forecasting benchmark.

  **Data and use:** Fifty multivariate datasets simulated from published physiological ODE models. Suitable for comparing continuous-time and discrete-time models under irregular observation schedules.

  **Evaluation and notes:** The benchmark reports test MSE on standardized values over five folds. Preserve the provided folds, observation schedule, and forecasting window. These are model-generated physiological trajectories, so claims about performance on clinical recordings require a separate experiment.

<a name="physionet-2012"></a>

- **[PhysioNet / CinC Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/)** · **Type:** Clinical challenge and open dataset.

  **Data and use:** Timestamped measurements from the first 48 hours of ICU stays, with irregular sampling and missing variables. Useful for observation-aware modeling and continuous-time latent dynamics.

  **Evaluation and notes:** The original challenge concerns mortality prediction, with its own binary/risk scoring rules. Imputation studies create a separate protocol: [CSDI](https://github.com/ermongroup/CSDI) uses an hourly grid for masked-value imputation, scoring distributions with CRPS and point estimates with MAE. Its separate irregular interpolation experiment holds out observations at selected timestamps and reports CRPS; see the [paper's evaluation protocols](https://proceedings.neurips.cc/paper_files/paper/2021/file/cfe8504bda37b575c70ee1a8276f3486-Paper.pdf). Publish preprocessing and masks, and score artificial holdouts only where the original value is known.

<a name="physionet-2019"></a>

- **[PhysioNet / CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/)** · **Type:** Early-warning challenge and open training data.

  **Data and use:** ICU records on an hourly grid with missing measurements and sepsis labels. Useful for causal state estimation and sequential prediction.

  **Evaluation and notes:** The official normalized utility rewards appropriately timed alerts and accounts for false alarms and missed or late detections. Preserve the availability of information at each prediction time. The original challenge had sequestered test data; a new split of the public training data is a separately specified evaluation.

<a name="mimic-iv"></a>

- **[MIMIC-IV](https://physionet.org/content/mimiciv/)** · **Type:** Credentialed clinical dataset.

  **Data and use:** Hospital and ICU event records for constructing longitudinal forecasting, interpolation, or state-estimation tasks.

  **Evaluation and notes:** Access requires PhysioNet credentialing, required training, and a data use agreement. Specify the release, cohort, prediction time, patient split, event aggregation, and target definition. There is no single universal “MIMIC-IV score”; task-specific benchmarks must supply these choices and comply with the source data terms.

## Time-Series Forecasting

Choose the forecast horizon, available covariates, and evaluation origin before selecting a model. Dataset collections overlap: for example, Monash includes M4, so the two are not independent collections of evidence.

<a name="monash"></a>

- **[Monash Time Series Forecasting Archive](https://forecastingdata.org/)** · **Type:** Dataset archive with baseline evaluations.

  **Data and use:** Forecasting collections across domains, sampling frequencies, and series lengths, including variants with different missing-value handling. A broad starting point for structural time-series and neural SSM forecasters.

  **Evaluation and notes:** Match the named variant, prediction horizon, and published split. Baseline results include scaled errors such as MASE. Preserve original dataset attribution and access terms; the archive also contains competition datasets with their own protocols.

<a name="m4"></a>

- **[M4 Forecasting Competition](https://github.com/Mcompetitions/M4-methods)** · **Type:** Competition benchmark.

  **Data and use:** One hundred thousand time series across six sampling frequencies, with point and interval forecasting tasks.

  **Evaluation and notes:** Preserve the official splits and frequency-specific horizons. Overall Weighted Average (OWA) combines sMAPE and MASE relative to the Naïve 2 benchmark for point forecasts; Mean Scaled Interval Score (MSIS) evaluates the specified prediction intervals. Report the track and official aggregation rather than an arbitrarily pooled error.

<a name="m5"></a>

- **[M5 Forecasting Competition](https://github.com/Mcompetitions/M5-methods)** · **Type:** Hierarchical forecasting benchmark.

  **Data and use:** Daily Walmart unit sales with a product/store hierarchy and calendar/price information. Useful for count-like demand, intermittent series, exogenous inputs, and shared dynamics across related series.

  **Evaluation and notes:** The 28-day accuracy task uses Weighted Root Mean Squared Scaled Error (WRMSSE); the uncertainty task uses Weighted Scaled Pinball Loss (WSPL). Reproduce the official hierarchy, weights, horizon, and evaluation period. Declare which covariates are available at prediction time.

<a name="ett"></a>

- **[Electricity Transformer Temperature (ETT-small)](https://github.com/zhouhaoyi/ETDataset)** · [Informer evaluation](https://arxiv.org/abs/2012.07436) · **Type:** Forecasting dataset family.

  **Data and use:** Transformer temperature and load measurements, with hourly and 15-minute variants. A compact multivariate long-horizon forecasting comparison.

  **Evaluation and notes:** For Informer-style experiments, report MSE and MAE with the exact ETTh/ETTm subset, target columns, chronological split, context length, horizon, and scaling convention. A dataset filename alone does not specify the protocol. Fit preprocessing on training data and identify whether errors are in normalized or physical units.

<a name="gift-eval"></a>

- **[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval)** · **Type:** Forecasting benchmark suite and leaderboard.

  **Data and use:** Point and probabilistic forecasting across diverse univariate/multivariate datasets and prediction horizons. Useful for comparing general-purpose forecasters under a shared evaluation pipeline.

  **Evaluation and notes:** Use the official rolling evaluation windows and metric implementation, including its CRPS and MASE reporting. State whether evaluation is zero-shot, fitted per dataset, or fine-tuned, and disclose pretraining overlap. The leaderboard's zero-shot label requires both no training on any GIFT-Eval training split and no test-data leakage.

## Change Points and Anomaly Detection

These tasks can use switching dynamics, predictive likelihoods, or filtering innovations. A regime boundary, a semantic behavior label, and an anomaly annotation represent different targets.

<a name="tcpdbench"></a>

- **[Turing Change Point Detection Benchmark (TCPDBench)](https://github.com/alan-turing-institute/TCPDBench)** · **Type:** Change-point benchmark.

  **Data and use:** Real-world univariate and multivariate series with multiple human annotations of change points. Useful for evaluating boundaries proposed by switching or change-point models.

  **Evaluation and notes:** The published evaluation uses tolerance-aware F1 and segmentation covering. Retain the annotation aggregation, tolerance, and hyperparameter-selection protocol. Some series must be fetched separately under upstream terms. For online detection, additionally report detection delay and explicitly restrict future information.

<a name="tsb-ad"></a>

- **[TSB-AD](https://github.com/thedatumorg/TSB-AD)** · **Type:** Time-series anomaly benchmark.

  **Data and use:** Labeled univariate and multivariate time series with point and interval anomalies. Suitable for assessing anomaly scores derived from predictive distributions, residuals, or state transitions.

  **Evaluation and notes:** Use the published tuning/evaluation split and evaluator, including VUS-PR. Declare whether training includes anomalies, how thresholds are selected, and whether inference is causal. Distinguish pointwise and range-aware metrics and disclose any point adjustment; score conventions can materially change comparisons.

## Long-Range and General Sequence Modeling

These tasks test learned sequence representations and memory. Their classification or language-modeling scores do not directly evaluate Bayesian state posteriors or recovery of physical latent variables.

<a name="lra"></a>

- **[Long Range Arena (LRA)](https://github.com/google-research/long-range-arena)** · **Type:** Long-context benchmark suite.

  **Data and use:** Tasks including ListOps, text classification, retrieval, flattened image classification, and visual path reasoning. Widely used for evaluating long-sequence architectures, including structured SSMs.

  **Evaluation and notes:** Report per-task accuracy and the precisely defined suite average. State whether Path-X is included, since averages over different task sets are not comparable. Pin preprocessing, sequence lengths, training configuration, and the released data; report efficiency under matched hardware separately.

<a name="sequential-mnist"></a>

- **[Sequential / Permuted MNIST](https://github.com/state-spaces/s4#training)** · **Type:** Image-to-sequence task variants.

  **Data and use:** Digit classification from 784 sequential pixels, using raster order or a fixed permutation. A small diagnostic for sequence length and order sensitivity; the link provides an official S4 experiment entry point.

  **Evaluation and notes:** Report test accuracy, the data split, and the permutation seed when applicable. A shared permutation is different from independently permuting every example. Specify any downsampling or preprocessing, and supplement this small task when making broader long-context claims.

<a name="ucr-uea"></a>

- **[UCR / UEA Time Series Classification Archives](https://timeseriesclassification.com/)** · **Type:** Dataset archives with reference evaluations.

  **Data and use:** Univariate and multivariate time-series classification collections spanning many application domains. Useful for testing whether sequence layers transfer beyond one synthetic task.

  **Evaluation and notes:** State the archive release, dataset subset, provided split or resampling protocol, and normalization. Report per-dataset results and a defined aggregate such as average rank; pooling all test examples can overweight large datasets. Match the comparison's evaluation regime.

<a name="speech-commands"></a>

- **[Speech Commands](https://www.tensorflow.org/datasets/catalog/speech_commands)** · **Type:** Audio dataset.

  **Data and use:** Spoken-keyword recordings for sequence classification; the [S4 implementation](https://github.com/state-spaces/s4) includes raw-waveform experiments.

  **Evaluation and notes:** Report accuracy for the exact version, split, label set, sample rate, and input representation. Ten-keyword configurations, silence/unknown handling, and full-vocabulary classification define different tasks. Raw-waveform and spectrogram-based results also use different inputs.

<a name="mamba-diagnostics"></a>

- **[Selective Copying and Induction Heads](https://arxiv.org/html/2312.00752#S4.SS1)** · **Type:** Synthetic sequence diagnostics.

  **Data and use:** The Mamba paper uses controlled tasks for retaining relevant tokens among distractors and retrieving a token following an earlier matching cue. Useful for testing content-dependent selection and memory.

  **Evaluation and notes:** Specify the exact generator, vocabulary, target positions, sequence lengths, and train/test length distributions. Report accuracy at each tested length, with length extrapolation identified explicitly. These are configurable diagnostics from a model paper, rather than one fixed downloadable corpus.

<a name="wikitext"></a>

- **[WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext)** · **Type:** Language-modeling corpus.

  **Data and use:** Wikipedia text for autoregressive language modeling, including sequence-model evaluations in the [S4 implementation](https://github.com/state-spaces/s4).

  **Evaluation and notes:** Compare test perplexity only with matched corpus variant, tokenization, vocabulary, context length, and document-boundary handling. Distinguish raw and pretokenized releases. Report training data and token budget; perplexities from different tokenizers do not share a directly comparable unit.

## Control and World Models

Interactive environments generate observations through an agent's actions. Returns evaluate the complete agent, including its policy and exploration behavior. To evaluate the learned dynamics themselves, add a held-out trajectory or rollout experiment with a specified data-collection policy.

<a name="dm-control"></a>

- **[DeepMind Control Suite](https://github.com/google-deepmind/dm_control)** · **Type:** Continuous-control environment suite.

  **Data and use:** Physics-based control tasks with state features or rendered observations. Useful for action-conditioned latent dynamics, recurrent world models, and planning.

  **Evaluation and notes:** Report return by task and environment-interaction budget. Match state versus pixel inputs, camera, image preprocessing, action repeat, episode length, and simulator version. If evaluating a model separately from an agent, publish the trajectory collection and prediction protocol.

<a name="ale"></a>

- **[Arcade Learning Environment (ALE)](https://ale.farama.org/environments/)** · **Type:** Atari environment collection.

  **Data and use:** Visual control across Atari games, supporting recurrent agents and world-model research. The [Atari 100k protocol](https://proceedings.neurips.cc/paper_files/paper/2021/file/d5eca8dc3820cad9fe56a3bafda65ca1-Paper.pdf) uses 26 games and 100,000 agent interactions per game, equivalent to 400,000 emulator frames with action repeat four.

  **Evaluation and notes:** State the game set, sticky-action probability, frame skip, episode/life handling, and training budget. Distinguish agent steps from emulator frames. Publish per-game scores and the reference scores and aggregation used for human normalization; a suite mean alone can hide substantial variation.

<a name="crafter"></a>

- **[Crafter](https://github.com/danijar/crafter)** · **Type:** Visual exploration and control benchmark.

  **Data and use:** A procedural world with survival, resource collection, and a hierarchy of achievements. Useful for studying exploration, memory, and multi-step decision-making with learned world models.

  **Evaluation and notes:** Report the 22 achievement success rates and the official geometric-mean-based Crafter score using the supplied implementation. State the track, seeds, and interaction budget; the published benchmark includes a one-million-step budget. Reward return and achievement coverage answer different questions.

<a name="minigrid-memory"></a>

- **[MiniGrid — Memory](https://minigrid.farama.org/environments/minigrid/MemoryEnv/)** · **Type:** Partially observable task family.

  **Data and use:** An agent must remember an initial cue and use it at the end of a hallway. A compact test for belief/memory representations before moving to visually complex world-model tasks.

  **Evaluation and notes:** Suggested scores are success rate, return, and generalization across held-out seeds or corridor lengths. Specify the environment ID, wrappers, observation space, and episode limit. The built-in success reward depends on completion time, so return alone combines correctness and speed; fully observable wrappers change the memory requirement.

<a name="memory-maze"></a>

- **[Memory Maze](https://github.com/jurgisp/memory-maze)** · [Benchmark paper](https://arxiv.org/abs/2210.13383) · **Type:** 3D memory benchmark and offline trajectory dataset.

  **Data and use:** First-person maze navigation with repeated target finding. The offline dataset supports probing a recurrent representation for maze layout and object locations, complementing online agent evaluation.

  **Evaluation and notes:** Online return counts targets reached. Offline probes measure wall-map accuracy and object-location RMSE on held-out trajectories. Follow the paper's scoring window and normalization when reproducing its aggregate result. Specify maze size, observation variant, trajectory split, and probe-training budget; report decodable information separately from control performance.

## Evaluation Metrics

This table is a selection guide, not a replacement for any benchmark's official evaluator.

**Metric shorthand:** RMSE = root mean squared error; MAE = mean absolute error; CRPS = continuous ranked probability score; MASE = mean absolute scaled error. NEES measures state-estimation consistency using reference states; NIS measures innovation consistency using observation residuals and their predicted covariance.

| Claim being evaluated | Suitable measurements | Main interpretation limit |
| --- | --- | --- |
| Accurate continuous-state estimates | State RMSE/MAE; posterior mean/covariance agreement where an exact reference exists | Requires known or well-defined reference states; learned latent coordinates may need alignment |
| Probabilistic predictive quality and calibration | Log predictive density / negative log-likelihood, CRPS, interval coverage with width; normalized estimation error squared (NEES) / normalized innovation squared (NIS) where the model assumptions make them appropriate | Proper scores assess predictive quality; coverage and consistency diagnostics test additional calibration properties. An ELBO is a bound, not generally an exact likelihood |
| Recovery of discrete regimes | Label-matched accuracy, adjusted Rand index, boundary F1, duration diagnostics | Hidden labels are permutation-invariant; externally annotated classes may differ from the latent regimes of interest |
| Learned input/output dynamics | Held-out predictive likelihood, multi-step output error, free-run simulation error, stability diagnostics | One-step prediction can benefit from observations unavailable during an autonomous rollout |
| Neural population modeling | [NLB](#nlb) co-smoothing / forward-prediction bits per spike, relevant decoding/PSTH scores; [CtDToolkit](#ctdtoolkit) dynamics diagnostics | Prediction of recorded activity alone does not identify the generating dynamics |
| Point and distributional forecasts | MAE/RMSE or scaled errors such as MASE; CRPS, pinball loss, interval scores | Units, scaling, horizon, aggregation, and information available at the forecast origin must match |
| Segmentation and anomaly detection | [TCPDBench](#tcpdbench) boundary/covering scores; [TSB-AD](#tsb-ad) range-aware scores; online detection delay when relevant | Annotation tolerance, point adjustment, and future context affect the task |
| Sequence representation and memory | Task accuracy, cross-entropy/perplexity with matched tokenization, performance versus context length | Task success supports a sequence-model claim, not automatically a latent-state-recovery claim |
| Control and world-model agents | Task return, success/achievement rates, sample-efficiency curves; separate held-out model rollout scores | Return jointly reflects dynamics learning, policy optimization, exploration, and the environment protocol |
| Computational efficiency | Wall time, peak memory, training cost, inference latency/throughput, quality at fixed compute | Match hardware, precision, batch size, sequence length, compilation/warm-up treatment, and algorithmic work budget |

For derivations of state-estimation diagnostics and filtering assumptions, start with [Bayesian Filtering and Smoothing](learning-resources.md#bfs). For exact benchmark scores, follow the linked source and evaluator in the corresponding entry.

## Designing a Fair Comparison

The following are recommended reporting practices for new experiments. Existing benchmark rules take precedence when claiming a result under that benchmark.

1. **Fix the information available at prediction time.** Distinguish filtering, smoothing, interpolation, forecasting, and free-run simulation. A method that sees future observations answers a different question from a causal estimator. Specify known inputs and whether future inputs/covariates are available.

2. **Define the split before creating overlapping windows.** Use time, trajectory, patient, animal, recording session, or environment seed as appropriate for the claim. Fit preprocessing on training data. For rolling forecasts, document how origins and available history are formed.

3. **Make missingness part of the protocol.** Publish masks, timestamps, aggregation, and imputation targets. Randomly masking observed entries measures a different condition from recovering naturally missing measurements whose true values are unknown.

4. **Respect latent-state non-identifiability.** HMM state labels can be permuted, and LDS coordinates admit invertible linear changes of state coordinates without changing the observed process. State-recovery and parameter-recovery scores need a declared convention or alignment; output prediction can be compared without claiming a unique latent coordinate system.

5. **Separate fitting from inference quality.** Compare filters with the same fixed model when testing inference. Compare learned models with a declared inference procedure when testing learning. When both change, report the combined system and useful ablations. Do not silently treat a variational lower bound as the exact data likelihood.

6. **Match a relevant budget.** Record training examples and optimizer steps; particle or ensemble counts; latent dimension and parameter count; and environment interactions for agents. Report multiple budgets when methods trade computation for accuracy.

7. **Report variation over independent units.** Publish seeds and per-dataset or per-session results, with uncertainty summaries at the appropriate unit. Overlapping windows and adjacent time points do not create independent replications. Include failures or diverged runs under a stated handling rule.

8. **Check overlap and task versions.** Forecasting archives may share datasets, and pretrained models may have seen evaluation sources. Record corpus overlap, release IDs, simulator versions, wrappers, and any deviations from the published protocol.

A useful experiment record contains: source/version; task and claim; observation and input definitions; split; preprocessing; model/inference settings; budget; evaluator version; seeds; per-unit results; and code/configuration needed to reproduce them.

## Suggested Evaluation Packs

These are compact starting menus for a research project, not official combined benchmarks or mandatory checklists.

| Project | Suggested pack | Why this combination |
| --- | --- | --- |
| General probabilistic SSM implementation | LGSSM + HMM references, nonlinear scalar example, one DAPPER case | Covers exact Gaussian/discrete inference, a multimodal posterior, and dynamical state estimation |
| Nonlinear learned SSM | Silverbox + Cascaded Tanks + Wiener–Hammerstein process-noise case | Covers smooth nonlinear dynamics, overflow behavior, and stochastic disturbances |
| Neural latent-dynamics method | NLB + CtDToolkit; add IBL for a targeted scientific question | Combines real held-out neural prediction with known generating dynamics and a clearly specified application |
| Irregular-time or imputation model | Physiome-ODE + PhysioNet 2012 with a published mask protocol | Separates controlled irregular forecasting from sparse real observations |
| Forecasting SSM | M4 or a declared Monash subset + ETT + GIFT-Eval | Combines varied series, a multivariate horizon study, and broader probabilistic/generalization evaluation; deduplicate overlapping sources |
| Structured/selective SSM layer | LRA + UCR/UEA subset + selective-memory diagnostics; optionally Speech Commands | Tests long contexts, diverse real sequences, and a controlled memory mechanism |
| Recurrent world-model agent | MiniGrid Memory + DeepMind Control or Crafter; add Memory Maze offline probes or a held-out rollout test | Links memory and decision-making with a separately measured representation or dynamics model |

## Curation Notes

- **Scope:** resources were selected for a concrete state-estimation, dynamics-learning, sequence-modeling, or control use. Inclusion does not imply that a benchmark was designed exclusively for SSMs.
- **Counting:** the 38 annotated entries include combined task/archive families where appropriate. The synthetic design table, discovery links, and suggested packs are additional navigation, not extra counted datasets.
- **Sources:** resource links point to official institutions, dataset hosts, documentation, or author-maintained repositories. Use their preferred dataset and paper citations in research reports.
- **Status checked:** 2026-12-02. Access conditions, dataset releases, and submission services can change; use the official source for current instructions. NLB's local-evaluation transition and the process-noise system's separate reporting route are marked explicitly.
- **Adding an entry:** include a canonical source, resource type, observations/inputs, evaluation target, official protocol or clearly labeled custom protocol, access requirements, and a specific reason it helps evaluate an SSM.

