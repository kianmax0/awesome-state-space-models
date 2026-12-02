# Software and Implementations

[Back to Awesome State Space Models](../README.md)

36 annotated software entries for specifying, fitting, simulating, and using state-space models. Projects are grouped by their main purpose; the [framework index](#framework-index) provides a second route by language and computational backend.

The collection spans probabilistic latent-state models, dynamical systems and control, and structured or selective neural sequence models. These traditions share state-space representations, but their software exposes different operations: posterior inference, system identification and control, or trainable sequence layers. Choose by the task and model assumptions as well as the backend.

Each project has one full entry. For derivations and walkthroughs, see [Learning Resources](learning-resources.md); for model papers, see [Models](models.md).

## Contents

- [Start Here](#start-here)
- [Probabilistic and Statistical SSM Libraries](#probabilistic-and-statistical-ssm-libraries)
- [HMMs and Switching Dynamics](#hmms-and-switching-dynamics)
- [Filtering, Tracking, and Sequential Monte Carlo](#filtering-tracking-and-sequential-monte-carlo)
- [Control and System Identification](#control-and-system-identification)
- [Deep Latent Dynamics and World Models](#deep-latent-dynamics-and-world-models)
- [Structured and Selective Sequence Models](#structured-and-selective-sequence-models)
- [Probabilistic Programming Backends](#probabilistic-programming-backends)
- [Framework Index](#framework-index)
- [Choosing and Comparing Implementations](#choosing-and-comparing-implementations)
- [Curation Notes](#curation-notes)

## Start Here

These are suggested entry points, not a performance ranking. Follow the project entry for its scope and limitations.

| Task | Start with | What to compare |
| --- | --- | --- |
| Fit probabilistic SSMs in JAX | [Dynamax](#dynamax) | Supported model family and its available inference and learning methods |
| Fit HMMs, ARHMMs, SLDS, or rSLDS to neural or behavioral data | [ssm](#ssm); [hmmlearn](#hmmlearn) for simpler HMMs | Discrete regimes, continuous latent states, and approximate inference requirements |
| Use HMMs with a PyTorch backend | [pomegranate](#pomegranate); [Pyro](#pyro) for custom probabilistic programs | Ready-made HMM fitting versus a custom model and inference program |
| Implement a Kalman-family state estimator | [FilterPy](#filterpy), [pykalman](#pykalman), or [LowLevelParticleFilters.jl](#lowlevelparticlefilters) | Linear versus nonlinear dynamics, smoothing, and parameter estimation |
| Train through a filter in PyTorch | [torchfilter](#torchfilter) | Differentiable model interfaces, noise assumptions, and training integration |
| Work with nonlinear or non-Gaussian models using particles | [particles](#particles), [pomp](#pomp), or [bssm](#bssm) | State filtering versus parameter inference; proposal and resampling choices |
| Fit statistical time-series models and forecast | [statsmodels](#statsmodels), [KFAS](#kfas), or [StateSpaceModels.jl](#statespacemodels) | Observation distribution, structural components, constraints, and missing data |
| Put priors on structural time-series parameters | [PyMC Extras](#pymc-extras), [TFP STS](#tfp-sts), or [dlm](#dlm) | Parameter-posterior inference and the uncertainty propagated into forecasts |
| Fit continuous-time latent dynamics to panel data | [ctsem](#ctsem) | Sampling intervals, subject-level variation, and observation assumptions |
| Identify and control an input-output dynamical system | [SIPPY](#sippy) + [python-control](#python-control), or [the Julia control tools](#controlsystems) | Model identification versus analysis and controller design |
| Study learned latent dynamics and world-model agents | [DVAE](#dvae), [Latent ODE](#latent-ode), or [DreamerV3](#dreamerv3) | Generative dynamics, recognition model, training objective, and agent infrastructure |
| Add an SSM layer to a neural sequence model | [S4](#s4), [S5](#s5), or [Mamba](#mamba) | Layer interface, scan or convolution implementation, and hardware requirements |

**Entry types:** *Library* means reusable modeling or algorithm APIs; *Module* is a relevant part of a larger package; *Research code* accompanies a particular method or experimental setup; *Backend* supplies general probabilistic modeling and inference. Commercial tools are marked explicitly. These labels describe the software's role, not its maturity.

**Abbreviations:** HMM = hidden Markov model; LDS = linear dynamical system; SLDS = switching LDS; RSSM = recurrent state-space model; EM = expectation-maximization; VI = variational inference; MCMC = Markov chain Monte Carlo; SMC = sequential Monte Carlo; EKF/UKF = extended/unscented Kalman filter.

## Probabilistic and Statistical SSM Libraries

Libraries that combine model specification with state inference, parameter estimation, or forecasting. Coverage differs across model classes even within one package.

<a name="dynamax"></a>

- **[Dynamax](https://github.com/probml/dynamax)** · [Documentation](https://probml.github.io/dynamax/)

  **Type / stack:** Library · Python / JAX.

  **Models and methods:** HMMs, linear Gaussian SSMs, nonlinear Gaussian SSMs, and generalized Gaussian SSMs; filtering, smoothing, and model-specific parameter learning, including EM and gradient-based methods.

  **Use and notes:** A broad entry point for probabilistic SSM research in JAX. Check the methods implemented for the chosen family; sequential or parallel inference and Bayesian parameter-learning examples are not interchangeable capabilities of every model. See the [EM/SGD](learning-resources.md#dynamax-learning) and [HMC](learning-resources.md#dynamax-hmc) notebooks.

<a name="statsmodels"></a>

- **[statsmodels — state space](https://github.com/statsmodels/statsmodels)** · [Documentation](https://www.statsmodels.org/stable/statespace.html)

  **Type / stack:** Module · Python / NumPy / SciPy.

  **Models and methods:** Linear Gaussian state-space machinery with Kalman filtering, smoothing, and maximum-likelihood estimation; ready-made SARIMAX, unobserved-components, VARMAX, and dynamic-factor models, plus custom `MLEModel` specifications.

  **Use and notes:** Useful for statistical estimation, diagnostics, and forecasting with observed time series. Its general state-space interface is based on linear Gaussian dynamics; a custom matrix specification does not automatically provide arbitrary nonlinear inference.

<a name="pymc-extras"></a>

- **[PyMC Extras — state space](https://github.com/pymc-devs/pymc-extras)** · [Model documentation](https://www.pymc.io/projects/extras/en/stable/statespace/models.html)

  **Type / stack:** Module · Python / PyMC / PyTensor.

  **Models and methods:** Bayesian SARIMAX, VARMAX, exponential-smoothing state-space models, and composable structural components; Kalman filtering connects linear Gaussian state-space likelihoods to PyMC parameter inference.

  **Use and notes:** Useful when trend, seasonality, regression, and parameter uncertainty belong in one Bayesian model. The dedicated state-space API is in `pymc_extras`, so distinguish its supported models from the broader models one could write in PyMC.

<a name="tfp-sts"></a>

- **[TensorFlow Probability — Structural Time Series](https://github.com/tensorflow/probability)** · [STS API](https://www.tensorflow.org/probability/api_docs/python/tfp/sts)

  **Type / stack:** Module · Python / TensorFlow.

  **Models and methods:** Composable trend, seasonal, autoregressive, and regression components for Bayesian decomposition and forecasting; structural models generate linear Gaussian state-space distributions, with VI and Hamiltonian Monte Carlo for parameter inference.

  **Use and notes:** A TensorFlow route to structural time-series modeling. TFP also provides a JAX substrate; use the matching substrate documentation and dependencies rather than assuming every TensorFlow example transfers unchanged.

<a name="kfas"></a>

- **[KFAS](https://github.com/helske/KFAS)** · [Reference manual](https://cran.r-project.org/web/packages/KFAS/refman/KFAS.html)

  **Type / stack:** Library · R.

  **Models and methods:** Linear Gaussian state dynamics with Gaussian, Poisson, binomial, negative-binomial, or gamma observations. Includes maximum-likelihood estimation, exact diffuse Kalman filtering and smoothing for Gaussian models, and Gaussian approximations or importance sampling for non-Gaussian inference.

  **Use and notes:** Useful for structural time series and non-Gaussian observations in R. Keep the exact Gaussian algorithms distinct from the approximation and simulation methods used for other likelihoods.

<a name="dlm"></a>

- **[dlm](https://CRAN.R-project.org/package=dlm)** · [Reference manual](https://cran.r-project.org/web/packages/dlm/refman/dlm.html)

  **Type / stack:** Library · R.

  **Models and methods:** Linear Gaussian dynamic linear models with Kalman filtering, smoothing, maximum-likelihood estimation, and tools for Bayesian analysis.

  **Use and notes:** A focused companion to the Bayesian dynamic-linear-model tradition and [Dynamic Linear Models with R](learning-resources.md#dlm-r). The CRAN page is the package and source-distribution entry point; model construction and parameter priors remain part of the analysis.

<a name="marss"></a>

- **[MARSS](https://github.com/atsa-es/MARSS)** · [Documentation](https://atsa-es.github.io/MARSS/)

  **Type / stack:** Library · R.

  **Models and methods:** Multivariate autoregressive state-space models with linear Gaussian structure, parameter constraints, covariates, and time-varying coefficients; maximum-likelihood estimation using EM or BFGS.

  **Use and notes:** Useful for multivariate latent-process analyses, including ecological time series, where shared parameters and constraints matter. Despite its name, MARSS is not a general nonlinear or switching-model framework.

<a name="bssm"></a>

- **[bssm](https://github.com/helske/bssm)** · [Documentation](https://helske.r-universe.dev/bssm/doc/bssm.html)

  **Type / stack:** Library · R / Rcpp.

  **Models and methods:** Bayesian inference for linear Gaussian state dynamics with Gaussian or supported non-Gaussian observations, nonlinear Gaussian models, and discretely observed latent diffusions; particle MCMC and importance-weighted MCMC methods.

  **Use and notes:** Useful when parameter and state uncertainty require simulation-based inference beyond the linear Gaussian setting. Supported nonlinear and diffusion extensions have specific interfaces; custom specifications can require Rcpp code.

<a name="ctsem"></a>

- **[ctsem](https://github.com/cdriveraus/ctsem)** · [Documentation](https://cdriveraus.github.io/ctsem/) · [Reference manual](https://cran.r-project.org/web/packages/ctsem/refman/ctsem.html)

  **Type / stack:** Library · R / Stan.

  **Models and methods:** Hierarchical continuous- and discrete-time latent dynamical models for single time series and panels, including linear and nonlinear specifications; maximum-likelihood, MAP, and Bayesian fitting.

  **Use and notes:** Useful for irregular observation intervals and variation between subjects. Observation support is primarily continuous, with limited binary support; inspect the model and observation assumptions before adapting it to other data types.

<a name="statespacemodels"></a>

- **[StateSpaceModels.jl](https://github.com/LAMPSPUC/StateSpaceModels.jl)** · [Documentation](https://lampspuc.github.io/StateSpaceModels.jl/stable/manual/)

  **Type / stack:** Library · Julia.

  **Models and methods:** Statistical time-series models such as SARIMA and unobserved components, using Kalman-based maximum-likelihood estimation, forecasting, and simulation.

  **Use and notes:** A Julia entry point for structural time-series analysis. Compare with [ControlSystems.jl](#controlsystems) for control-system representations and with [LowLevelParticleFilters.jl](#lowlevelparticlefilters) for custom state-estimation algorithms.

## HMMs and Switching Dynamics

Tools centered on discrete regimes or combinations of discrete and continuous latent dynamics. A discrete-state HMM and an SLDS require different inference machinery.

<a name="ssm"></a>

- **[ssm — Linderman Lab](https://github.com/lindermanlab/ssm)** · [Documentation](https://lindermanlab.github.io/ssm-docs/)

  **Type / stack:** Library / research code · Python / Autograd / Cython.

  **Models and methods:** HMMs, autoregressive HMMs, hidden semi-Markov models, LDS, SLDS, and recurrent SLDS; simulation, state inference, and model-specific fitting using EM or approximate variational methods.

  **Use and notes:** Particularly relevant to neural and behavioral latent-dynamics analysis. The documented source installation compiles Cython extensions. Its linked JAX refactor now resolves to [Dynamax](#dynamax); this does not imply that every switching model has an equivalent Dynamax implementation. See the [SLDS](learning-resources.md#ssm-slds) and [rSLDS](learning-resources.md#ssm-rslds) examples.

<a name="hmmlearn"></a>

- **[hmmlearn](https://github.com/hmmlearn/hmmlearn)** · [Documentation](https://hmmlearn.readthedocs.io/en/stable/tutorial.html)

  **Type / stack:** Library · Python / NumPy / scikit-learn-style API.

  **Models and methods:** Finite-state HMMs with categorical, Gaussian, Gaussian-mixture, multinomial, or Poisson emissions; EM fitting, Viterbi decoding, and selected variational variants.

  **Use and notes:** A focused option for conventional HMM analysis. The project explicitly states that it is in **limited-maintenance mode**. Continuous-valued emissions still have discrete hidden states; they do not turn the model into an LDS or SLDS.

<a name="pomegranate"></a>

- **[pomegranate — HMMs](https://github.com/jmschrei/pomegranate)** · [HMM documentation](https://pomegranate.readthedocs.io/en/latest/tutorials/B_Model_Tutorial_4_Hidden_Markov_Models.html) · [Releases](https://github.com/jmschrei/pomegranate/releases)

  **Type / stack:** Library · Python / PyTorch.

  **Models and methods:** `DenseHMM` and `SparseHMM` with composable emission distributions, forward-backward computations, Baum–Welch fitting, and Viterbi decoding.

  **Use and notes:** Useful for probabilistic HMM components in a PyTorch environment. The 1.x rewrite changed the API; use matching documentation when working from older examples. Viterbi support was restored in version 1.1, after the 1.0 migration notes listed it as missing.

## Filtering, Tracking, and Sequential Monte Carlo

Algorithm libraries and frameworks for state estimation, with parameter-learning methods where explicitly provided. A filter for known model parameters does not by itself solve parameter estimation.

<a name="filterpy"></a>

- **[FilterPy](https://github.com/rlabbe/filterpy)** · [Documentation](https://filterpy.readthedocs.io/en/stable/)

  **Type / stack:** Library · Python / NumPy / SciPy.

  **Models and methods:** Linear, extended, unscented, and ensemble Kalman filters, smoothing routines, and particle-resampling utilities.

  **Use and notes:** Useful for implementing and inspecting state estimators with user-specified matrices or dynamics functions. Its clear algorithm implementations pair with [Kalman and Bayesian Filters in Python](learning-resources.md#labbe); particle-resampling utilities should not be confused with a complete particle-MCMC workflow.

<a name="pykalman"></a>

- **[pykalman](https://github.com/pykalman/pykalman)** · [Documentation](https://pykalman.readthedocs.io/en/latest/)

  **Type / stack:** Library · Python / NumPy / SciPy.

  **Models and methods:** Kalman filtering and smoothing, recursive state updates, EM for linear Gaussian models, and unscented filtering variants.

  **Use and notes:** A compact starting point for a Kalman-model workflow that also needs parameter fitting. The parameters estimated by EM are assumed constant over time; the presence of UKF routines does not make that EM procedure a general nonlinear-model learner.

<a name="particles"></a>

- **[particles](https://github.com/nchopin/particles)** · [Documentation](https://particles-sequential-monte-carlo-in-python.readthedocs.io/en/latest/)

  **Type / stack:** Library · Python / NumPy / Numba.

  **Models and methods:** Bootstrap, guided, and auxiliary particle filters; particle smoothing; and Bayesian parameter inference with particle marginal Metropolis–Hastings, Particle Gibbs, and SMC².

  **Use and notes:** A broad SMC toolkit and companion to [An Introduction to Sequential Monte Carlo](learning-resources.md#smc-book). Custom models specify initial, transition, and observation distributions; guided proposals require additional model-specific work.

<a name="pomp"></a>

- **[pomp](https://github.com/kingaa/pomp)** · [Documentation](https://kingaa.github.io/pomp/manual/)

  **Type / stack:** Library · R.

  **Models and methods:** Partially observed Markov processes with user-defined latent dynamics and observation models; particle filtering, iterated filtering for maximum-likelihood estimation, and particle MCMC.

  **Use and notes:** Useful for nonlinear, non-Gaussian mechanistic models in fields such as ecology and epidemiology. Users supply process and measurement components, so a model's simulation and likelihood requirements should be checked against the selected inference method.

<a name="stone-soup"></a>

- **[Stone Soup](https://github.com/dstl/Stone-Soup)** · [Documentation](https://stonesoup.readthedocs.io/en/stable/)

  **Type / stack:** Library / framework · Python.

  **Models and methods:** Tracking and state-estimation components combining transition and measurement models, Kalman or particle filters, data association, and single- or multi-target trackers.

  **Use and notes:** Useful when an experiment needs sensors, clutter, detections, and tracking logic around the estimator. The project emphasizes flexible development and assessment of algorithms; this is a broader tracking framework than a standalone Kalman-filter API.

<a name="torchfilter"></a>

- **[torchfilter](https://github.com/stanford-iprl-lab/torchfilter)** · [Documentation](https://stanford-iprl-lab.github.io/torchfilter/)

  **Type / stack:** Library / research code · Python / PyTorch.

  **Models and methods:** Differentiable discrete-time Bayesian filters, including EKF, extended information, UKF, square-root UKF, and particle filters, with dynamics and measurement models exposed as PyTorch modules.

  **Use and notes:** Useful for learning model or sensor components through a filtering computation. Its training helpers are coupled to the authors' experiment-management setup, so the reusable filters and the training infrastructure have different integration costs.

<a name="lowlevelparticlefilters"></a>

- **[LowLevelParticleFilters.jl](https://github.com/baggepinnen/LowLevelParticleFilters.jl)** · [Documentation](https://baggepinnen.github.io/LowLevelParticleFilters.jl/stable/)

  **Type / stack:** Library · Julia.

  **Models and methods:** Filtering and smoothing for user-specified dynamics with Kalman-family and particle methods, including nonlinear and non-Gaussian state estimation through the particle-filter path. The documentation also covers maximum-likelihood, MAP, and Bayesian parameter-estimation workflows.

  **Use and notes:** Useful for composing custom estimators in the Julia control ecosystem. Compare its state-estimation interfaces with the parameter-identification tools in [ControlSystemIdentification.jl](#controlsystemidentification).

<a name="rebayes"></a>

- **[ReBayes](https://github.com/probml/rebayes)** · [Low-rank filter implementation](https://github.com/probml/rebayes/blob/main/rebayes/low_rank_filter/lofi.py)

  **Type / stack:** Research code · Python / JAX.

  **Models and methods:** Recursive Bayesian estimation for streaming data, including low-rank extended Kalman filtering; the documented setup assumes linear Gaussian or constant dynamics and allows nonlinear or non-Gaussian observations.

  **Use and notes:** Relevant to online learning in which model parameters are treated as a latent state. The README calls the project a **work in progress**; its focused streaming-inference methods complement the broader model catalog in [Dynamax](#dynamax).

## Control and System Identification

Tools for input-output dynamical systems, model identification, simulation, and controller design. Model fitting, state estimation, and feedback design are related but separate operations.

<a name="python-control"></a>

- **[python-control](https://github.com/python-control/python-control)** · [Documentation](https://python-control.readthedocs.io/en/stable/intro.html)

  **Type / stack:** Library · Python / NumPy / SciPy; optional Slycot.

  **Models and methods:** State-space and transfer-function representations, time and frequency responses, stability and reachability analysis, state feedback, and estimator or controller design; includes nonlinear input-output system support.

  **Use and notes:** Useful for analyzing and controlling an identified or specified system. Some advanced routines require Slycot. Pair with [SIPPY](#sippy) when the main task is identifying a model from measured input-output data.

<a name="sippy"></a>

- **[SIPPY](https://github.com/CPCLAB-UNIPI/SIPPY)** · [User guide](https://github.com/CPCLAB-UNIPI/SIPPY/blob/master/sippy_guide.pdf)

  **Type / stack:** Library · Python / CasADi.

  **Models and methods:** Discrete-time linear system identification from input-output data, including state-space subspace methods such as N4SID, MOESP, and CVA, alongside transfer-function and polynomial models.

  **Use and notes:** Useful for SISO or MIMO system-identification experiments and validation. The package installation name is `sippy_unipi`; the similarly named package `sippy` is not the installation target documented by this project.

<a name="controlsystems"></a>

- **[ControlSystems.jl](https://github.com/JuliaControl/ControlSystems.jl)** · [Documentation](https://juliacontrol.github.io/ControlSystems.jl/stable/)

  **Type / stack:** Library · Julia.

  **Models and methods:** Continuous- and discrete-time state-space and transfer-function systems, simulation, response analysis, and control-system design.

  **Use and notes:** The central representation and analysis layer of the Julia control ecosystem. Use [ControlSystemIdentification.jl](#controlsystemidentification) for fitting dynamics from data and [LowLevelParticleFilters.jl](#lowlevelparticlefilters) for state estimation; these are distinct packages with related interfaces.

<a name="controlsystemidentification"></a>

- **[ControlSystemIdentification.jl](https://github.com/JuliaControl/ControlSystemIdentification.jl)** · [Documentation](https://juliacontrol.github.io/ControlSystemIdentification.jl/)

  **Type / stack:** Library · Julia.

  **Models and methods:** Identification of dynamical systems using subspace and prediction-error methods, including linear state-space models and supported linear or nonlinear gray-box specifications.

  **Use and notes:** Useful when the task is estimating a dynamical model from input-output observations. Method support differs for time-domain, frequency-domain, continuous-time, and discrete-time problems; the documentation's algorithm overview is the appropriate starting point.

<a name="matlab-control"></a>

- **MATLAB control and system-identification toolboxes** · [Control System Toolbox](https://www.mathworks.com/products/control.html) · [System Identification Toolbox](https://www.mathworks.com/help/ident/ug/model-estimation-commands.html)

  **Type / stack:** Commercial toolboxes · MATLAB.

  **Models and methods:** State-space representation, analysis, and controller design in Control System Toolbox; identification from measured data using methods such as `n4sid`, `ssest`, and prediction-error minimization in System Identification Toolbox.

  **Use and notes:** An established integrated workflow for engineering applications when the relevant licenses are available. These are separate toolboxes with different roles; access to one does not imply access to the other.

## Deep Latent Dynamics and World Models

Research implementations for learned latent dynamics. The generative state model, approximate posterior, observation decoder, and any policy-learning components should be distinguished when comparing these projects.

<a name="dvae"></a>

- **[DVAE](https://github.com/XiaoyuBIE1994/DVAE)** · [Authors' project and review](https://dynamicalvae.github.io/)

  **Type / stack:** Research code · Python / PyTorch.

  **Models and methods:** Reimplementations accompanying the dynamical-VAE review, including DKF/DMM, VRNN, SRNN, STORN, and other sequential latent-variable models; variational learning with speech and human-motion experiments.

  **Use and notes:** Useful for comparing generative and inference structures within a shared research codebase. The repository calls its DMM implementation DKF. KVAE code is included without reported benchmark results, so code presence and evaluated coverage should be distinguished.

<a name="latent-ode"></a>

- **[Latent ODE](https://github.com/YuliaRubanova/latent_ode)**

  **Type / stack:** Author research code · Python / PyTorch / `torchdiffeq`.

  **Models and methods:** Continuous-time latent dynamics for irregularly sampled time series, with ODE-RNN and RNN recognition models and variational training.

  **Use and notes:** Useful for studying latent continuous-time trajectories and irregular observation times. The latent ODE evolves deterministically conditional on its initial state; posterior uncertainty over that state does not make the dynamics an SDE or provide a general continuous-time filtering library.

<a name="planet"></a>

- **[PlaNet](https://github.com/google-research/planet)** · [Paper and project](models.md#planet)

  **Type / stack:** Author research code · Python / TensorFlow 1.x / TensorFlow Probability.

  **Models and methods:** An RSSM with deterministic and stochastic latent components, learned from image observations and used for planning over actions.

  **Use and notes:** A reference implementation for the connection between recurrent latent dynamics and planning from pixels. The official repository is **archived** and documents a TensorFlow 1.13-era environment; retain it as historical research code with its original dependency requirements.

<a name="dreamerv3"></a>

- **[DreamerV3](https://github.com/danijar/dreamerv3)**

  **Type / stack:** Author research code / agent implementation · Python / JAX / Ninjax.

  **Models and methods:** A recurrent latent world model trained from experience, with policy and value learning from imagined trajectories; includes the environment, replay, and training infrastructure of a full reinforcement-learning agent.

  **Use and notes:** Useful for studying an RSSM inside an operational model-based agent. The repository describes itself as a reimplementation; adapting its world-model module involves more than importing a general-purpose SSM estimator. See [Dreamer](models.md#dreamer) for the earlier model-family entry.

## Structured and Selective Sequence Models

Trainable state-space layers and their sequence-model experiments. These packages primarily expose neural sequence computations; a layer called an SSM does not automatically expose Bayesian filtering or a posterior over latent states.

<a name="s4"></a>

- **[S4 — Structured State Spaces](https://github.com/state-spaces/s4)** · [Standalone layers](https://github.com/state-spaces/s4/tree/main/models/s4)

  **Type / stack:** Author research code / reusable layers · Python / PyTorch.

  **Models and methods:** S4-family sequence models, including standalone S4 and S4D implementations, with training configurations and experiments for long-sequence tasks.

  **Use and notes:** Useful for comparing recurrent and convolutional realizations of structured state-space layers. Follow the selected layer's kernel and dependency instructions. The [Annotated S4](learning-resources.md#annotated-s4) provides a separate JAX/Flax teaching implementation.

<a name="s5"></a>

- **[S5](https://github.com/lindermanlab/S5)** · [Paper](models.md#s5)

  **Type / stack:** Author research code · Python / JAX / Flax.

  **Models and methods:** Multi-input, multi-output state-space sequence layers using parallel scans, together with the experiments accompanying S5.

  **Use and notes:** Useful for studying a scan-based alternative within the structured-SSM family. This is a sequence-model research implementation; inspect its layer interface and training setup when integrating it into another JAX model.

<a name="mamba"></a>

- **[Mamba](https://github.com/state-spaces/mamba)** · [Foundational paper](models.md#mamba)

  **Type / stack:** Library / author research code · Python / PyTorch with specialized GPU kernels.

  **Models and methods:** The official `mamba-ssm` package provides selective state-space sequence blocks, scan-related implementations, and language-model examples.

  **Use and notes:** Useful for integrating selective SSM blocks into neural architectures. Check the repository's current accelerator, PyTorch, and kernel-build requirements for the implementation being used; a minimal educational port has different performance and compatibility properties.

## Probabilistic Programming Backends

General modeling and inference systems with concrete SSM facilities or examples. Their flexibility comes with responsibility for specifying the model, inference strategy, and computational structure.

<a name="pyro"></a>

- **[Pyro](https://github.com/pyro-ppl/pyro)** · [State-space modeling guide](https://pyro.ai/examples/forecasting_ii.html)

  **Type / stack:** Backend with SSM components · Python / PyTorch.

  **Models and methods:** Probabilistic programs with variational or sampling-based inference; SSM components include `DiscreteHMM`, `GaussianHMM` with parallel-scan Kalman computations, and `LinearHMM` for more general linear processes.

  **Use and notes:** Useful for custom or neural probabilistic dynamics. `LinearHMM.log_prob()` is unimplemented; the guide demonstrates inference through `LinearHMMReparam`. The [Deep Markov Model tutorial](learning-resources.md#pyro-dmm) is a worked model-building example rather than the original paper's implementation.

<a name="numpyro"></a>

- **[NumPyro](https://github.com/pyro-ppl/numpyro)** · [HMM enumeration example](https://num.pyro.ai/en/stable/examples/hmm_enum.html)

  **Type / stack:** Backend · Python / JAX.

  **Models and methods:** Custom probabilistic sequence models with MCMC or variational inference; the HMM example combines `scan`, exact marginalization of discrete states, and parameter inference.

  **Use and notes:** Useful when a JAX model needs priors or hierarchical structure beyond a ready-made SSM class. Efficient inference depends on the model's factorization and which states can be marginalized; a generic sampler is not a replacement for every specialized filter or smoother.

<a name="stan"></a>

- **[Stan](https://github.com/stan-dev/stan)** · [HMM functions](https://mc-stan.org/docs/functions-reference/hidden-markov-models.html) · [Gaussian dynamic linear models](https://mc-stan.org/docs/functions-reference/distributions_over_unbounded_vectors.html#gaussian-dynamic-linear-models)

  **Type / stack:** Backend · Stan / C++, with interfaces including R and Python.

  **Models and methods:** Bayesian parameter inference for user-defined models, with built-in HMM marginalization and Gaussian dynamic-linear-model likelihoods that integrate out latent states using Kalman filtering.

  **Use and notes:** Useful for explicitly specified probabilistic models and parameter priors. Discrete unknown states must be marginalized rather than sampled as Stan parameters; the built-in HMM functions assume a single transition matrix across time.

## Framework Index

This index links to the full entries above. Backends are descriptive, not guarantees of GPU support, end-to-end differentiability, or feature parity. A project can appear in more than one row when the documented stack warrants it.

| Language or backend | Projects |
| --- | --- |
| Python / NumPy / SciPy and related CPU tools | [statsmodels](#statsmodels), [ssm](#ssm) (Autograd/Cython), [hmmlearn](#hmmlearn), [FilterPy](#filterpy), [pykalman](#pykalman), [particles](#particles) (Numba), [Stone Soup](#stone-soup), [python-control](#python-control), [SIPPY](#sippy) (CasADi) |
| PyTorch | [pomegranate](#pomegranate), [torchfilter](#torchfilter), [DVAE](#dvae), [Latent ODE](#latent-ode), [S4](#s4), [Mamba](#mamba), [Pyro](#pyro) |
| JAX | [Dynamax](#dynamax), [ReBayes](#rebayes), [DreamerV3](#dreamerv3) (Ninjax), [S5](#s5) (Flax), [NumPyro](#numpyro); [TFP](#tfp-sts) also has a JAX substrate |
| TensorFlow | [TFP STS](#tfp-sts), [PlaNet](#planet) (TensorFlow 1.x research environment) |
| PyMC / PyTensor | [PyMC Extras](#pymc-extras) |
| R | [KFAS](#kfas), [dlm](#dlm), [MARSS](#marss), [bssm](#bssm), [ctsem](#ctsem), [pomp](#pomp) |
| Julia | [StateSpaceModels.jl](#statespacemodels), [LowLevelParticleFilters.jl](#lowlevelparticlefilters), [ControlSystems.jl](#controlsystems), [ControlSystemIdentification.jl](#controlsystemidentification) |
| Stan and its interfaces | [Stan](#stan); [ctsem](#ctsem) uses Stan from R |
| MATLAB | [Control and system-identification toolboxes](#matlab-control) (commercial) |

## Choosing and Comparing Implementations

Before choosing a dependency or comparing algorithms, make the following distinctions explicit.

| Question | Why it changes the choice |
| --- | --- |
| What is the latent process? | Discrete states, continuous states, switching dynamics, and deterministic sequence-layer states require different model interfaces and inference algorithms. |
| What operation is needed? | Simulation, filtering, smoothing, decoding, parameter fitting, posterior sampling, prediction, and controller design are separate capabilities. |
| Which assumptions are required? | Check linearity, Gaussianity, observation families, discrete versus continuous time, missing values, and irregular sampling for the specific model class. |
| How are parameters learned? | Identify the target, such as maximum likelihood, MAP, or a parameter posterior; then compare supported algorithms such as EM, gradient optimization, variational inference, or particle MCMC. |
| What computational interface is required? | Check batching, device support, numerical precision, differentiability, sequence-length handling, and required compiled extensions; backend names alone do not establish these properties. |
| How much of the experiment is reusable? | A model API, a standalone layer, and a full paper-training pipeline have different adaptation costs. Check installation instructions, tests, examples, license, and explicit project-status notices. |

For an empirical comparison, align the model assumptions, parameter settings, inference target, precision, hardware, and evaluation metric first. Runtime numbers for different tasks or objectives are not directly comparable.

## Curation Notes

- Include software with a clear SSM capability, documented modeling interface, or substantive reference implementation. General numerical and neural-network libraries are not separate entries unless they provide a concrete SSM facility relevant here.
- Assign each project to its main use and keep one canonical entry. Use the task guide and framework index for cross-cutting access rather than duplicating descriptions.
- Prefer official repositories and documentation. For packages distributed primarily through CRAN, link the authoritative package and reference manual; mark commercial tools explicitly.
- Distinguish model coverage from inference and parameter-learning coverage. Do not infer a feature merely because an underlying backend could theoretically implement it.
- Describe maintenance or archival status only when the project states it. A research-code label, an old release, or a low commit frequency alone does not establish that a project is unmaintained.
- Keep papers in [Models](models.md), derivations and walkthroughs in [Learning Resources](learning-resources.md), and method taxonomy in [Inference and Learning](../README.md#inference-and-learning). Link to those entries when they help explain software usage.

*Official source links and descriptions last reviewed: 2026-12-02. This is a documentation-based software survey; the listed packages and experiments were not all installed or executed.*
