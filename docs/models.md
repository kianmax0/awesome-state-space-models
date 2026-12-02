# Models

[Back to Awesome State Space Models](../README.md)

A model-first guide to probabilistic state-space models, dynamical systems, and neural state-space sequence models: 52 annotated entries in ten groups. The groups organize model assumptions and representative research; [related models](#related-models-and-boundaries) clarify important neighboring approaches.

Use [Fundamentals and Taxonomy](fundamentals-and-taxonomy.md) for core definitions, [Learning Resources](learning-resources.md) for explanations and worked examples, [Software and Implementations](software-and-implementations.md) for packages and code, and [Inference and Learning](../README.md#inference-and-learning) for estimation and training methods.

## Contents

- [Start Here](#start-here)
- [Reading the Catalog](#reading-the-catalog)
- [Discrete-State Models](#discrete-state-models)
- [Linear and Structural Models](#linear-and-structural-models)
- [Nonlinear and Non-Gaussian Models](#nonlinear-and-non-gaussian-models)
- [Switching and Hybrid Models](#switching-and-hybrid-models)
- [Factorial, Hierarchical, and Nonparametric Models](#factorial-hierarchical-and-nonparametric-models)
- [Gaussian-Process State-Space Models](#gaussian-process-state-space-models)
- [Continuous-Time Models](#continuous-time-models)
- [Deep Probabilistic Models](#deep-probabilistic-models)
- [Action-Conditioned World Models](#action-conditioned-world-models)
- [Structured and Selective SSMs](#structured-and-selective-ssms)
- [Related Models and Boundaries](#related-models-and-boundaries)
- [Comparison and Composition Guide](#comparison-and-composition-guide)
- [Curation Notes](#curation-notes)

## Start Here

Choose a structural assumption before choosing an inference algorithm or implementation. These are starting points, not a performance ranking.

| Modeling goal | Starting models | Main choice |
| --- | --- | --- |
| Segment a sequence into recurring discrete regimes | [HMM](#hmm), [ARHMM](#arhmm), [HSMM](#hsmm) | Emission history dependence and state-duration assumptions |
| Estimate a continuous latent trajectory with a simple baseline | [LGSSM / LDS](#lgssm-and-lds) | Whether linear dynamics and Gaussian observations are adequate |
| Decompose or forecast a statistical time series | [DLM / structural models](#dlm-and-structural-time-series), [dynamic factors](#dynamic-factor-models), [ARIMA / VARMA representations](#arima-and-varma-representations) | Interpretable components, shared factors, or lag structure |
| Model a controlled physical system | [Linear input-output systems](#linear-input-output-systems), [LPV models](#linear-parameter-varying-models), [nonlinear SSMs](#nonlinear-gaussian-ssms) | Known inputs, operating conditions, and nonlinear dynamics |
| Model counts, binary observations, or changing volatility | [DGLMs](#dynamic-generalized-linear-models), [Poisson LDS](#poisson-lds), [stochastic volatility](#stochastic-volatility) | Observation distribution and how the latent state enters it |
| Combine discrete regimes with continuous hidden dynamics | [SLDS](#slds), [rSLDS](#rslds) | Markov regime transitions or state-dependent switching |
| Represent multiple factors, nested states, or uncertain regime count | [Factorial HMM](#factorial-hmm), [hierarchical HMM](#hierarchical-hmm), [HDP-HMM](#hdp-hmm), [HDP-HSMM](#hdp-hsmm) | Factorization, hierarchy, and model complexity are different choices |
| Learn unknown nonlinear transitions with function uncertainty | [GPSSMs](#gaussian-process-state-space-models) | A prior over transition functions and a tractable approximation |
| Model irregular observation times or continuous latent evolution | [Continuous-time models](#continuous-time-models) | Jump processes, deterministic flows, or stochastic diffusions |
| Learn probabilistic latent dynamics from high-dimensional observations | [DKF / DMM](#deep-kalman-filters), [VRNN](#vrnn), [KVAE](#kvae), [LFADS](#lfads) | Stochastic states, deterministic memory, and observation model |
| Learn action-conditioned dynamics for planning or imagination | [E2C](#e2c), [PlaNet / RSSM](#planet), [Dreamer](#dreamer) | Latent dynamics versus the planning or policy-learning system |
| Build an efficient neural sequence backbone | [S4](#s4), [S4D](#s4d), [S5](#s5), [Mamba](#mamba), [Mamba-2](#mamba-2), [Mamba-3](#mamba-3) | State parameterization, input dependence, and computation |

## Reading the Catalog

**The groups are browsing categories, not mutually exclusive branches.** A model can be nonlinear, continuous-time, hierarchical, and action-conditioned simultaneously. Entries appear once under their main contribution and link to related choices.

For probabilistic entries, let $x_t$ be a continuous latent state, $z_t$ a discrete regime, $y_t$ an observation, and $u_t$ a known input or action. A basic discrete-time model has transitions $p(x_t \mid x_{t-1},u_{t-1})$ and emissions $p(y_t \mid x_t)$; discrete states, autoregressive observations, additional memory, and other time conventions extend this template. See the [Dynamax model definition](https://probml.github.io/dynamax/) for an explicit factorization.

For neural sequence layers, the state often evolves deterministically given the input sequence. Its role as a learned memory differs from a random latent trajectory whose posterior must be inferred. The same state-space notation can support both uses; an output likelihood alone does not make the internal recurrence a Bayesian filter. The [S5](#s5) and [Mamba](#mamba) papers provide the sequence-layer formulation.

**Entry types:** *Family* describes a reusable model class; *Paper* describes a particular research contribution; *Agent* identifies a larger control system built around a latent model; *Precursor* identifies a construction used by later models. References include the published venue/year when verified and explicitly label preprints. Classical family entries may point to existing textbooks or official model specifications rather than claiming a single invention paper.

Kalman filtering, EKF/UKF, particle filtering, EM, MCMC, and variational inference are **methods for working with models**. They are not separate model families. Likewise, choosing priors over parameters is a separate decision from whether a latent process is stochastic.

## Discrete-State Models

A finite discrete latent state selects an emission distribution. The observations themselves may be categorical, continuous, counts, or another supported data type.

### HMM

**Family · finite hidden regimes.** A hidden Markov model uses a transition distribution $p(z_t\mid z_{t-1})$ and an emission distribution $p(y_t\mid z_t)$. Gaussian-emission and Poisson-emission HMMs still have discrete hidden states.

Useful for sequence segmentation and recurring regimes. A standard homogeneous HMM has geometric state dwell times conditional on fixed transition probabilities; [HSMMs](#hsmm) change that duration construction.

**Historical reference:** [Statistical Inference for Probabilistic Functions of Finite State Markov Chains][hmm-paper] — Leonard E. Baum and Ted Petrie, *Annals of Mathematical Statistics*, 1966. [Rabiner tutorial](learning-resources.md#rabiner) · [HMM software](software-and-implementations.md#hmms-and-switching-dynamics).

### ARHMM

**Family · autoregressive emissions.** An autoregressive HMM uses regime-dependent dynamics of observed lags, such as $p(y_t\mid z_t,y_{t-1:t-p})$. Switching vector autoregression is the corresponding multivariate construction.

Useful when regimes differ in movement or temporal dynamics rather than just observation means. The lagged observations are observed; there is no separate continuous hidden trajectory as in an [SLDS](#slds). See the [switching VAR and SLDS research comparison](#hdp-slds-and-switching-var), the [neural-data course](learning-resources.md#ml4nd), and [ssm](software-and-implementations.md#ssm).

### IOHMM

**Paper / family:** [An Input Output HMM Architecture][iohmm] — Yoshua Bengio and Paolo Frasconi, NeurIPS 1994.

An input-output HMM conditions transition and output distributions on an observed input sequence. This supports conditional sequence modeling while retaining discrete hidden states.

Input dependence is a design axis that can also be added to other models. An observed covariate or control signal is not an additional latent state.

### HSMM

**Family · explicit state durations.** A hidden semi-Markov model specifies a duration distribution for each segment or regime, instead of relying on the fixed-parameter geometric dwell times of a homogeneous HMM. This is useful when segment length carries information.

**Representative reference:** [Estimating Hidden Semi-Markov Chains From Discrete Sequences][hsmm] — Yann Guédon, *Journal of Computational and Graphical Statistics*, 2003. The paper treats discrete observations; the broader model family also admits other emissions. Compare [sticky HDP-HMM](#sticky-hdp-hmm) for persistence and [HDP-HSMM](#hdp-hsmm) for durations with an unknown regime count.

## Linear and Structural Models

These models share linear state-space structure but impose different interpretations and constraints on states, inputs, and observations. Deterministic control models and probabilistic time-series models are both represented here.

### Linear input-output systems

**Family · deterministic dynamics.** A discrete-time linear system has $x_{t+1}=Ax_t+Bu_t$ and $y_t=Cx_t+Du_t$; its continuous-time counterpart replaces the state update by $\dot{x}=Ax+Bu$. Fixed matrices give a linear time-invariant (LTI) system; externally time-varying matrices give an LTV system.

Use for system identification, simulation, stability analysis, and control. A stochastic formulation additionally specifies an initial-state distribution and any process or observation noise, which may be degenerate. [Official state-space specification](https://python-control.readthedocs.io/en/stable/generated/control.StateSpace.html) · [Feedback Systems](learning-resources.md#feedback) · [Control software](software-and-implementations.md#control-and-system-identification).

### LGSSM and LDS

**Family · linear Gaussian latent dynamics.** A linear Gaussian state-space model (LGSSM), often called a linear dynamical system (LDS) in probabilistic modeling, uses

$$
x_t=A_t x_{t-1}+B_t u_{t-1}+b_t+w_t,\qquad
y_t=C_t x_t+d_t+v_t.
$$

With a Gaussian initial state and independent Gaussian process and observation noise, the latent-state posterior is Gaussian for fixed parameters. This is the model underlying exact Kalman filtering and smoothing; the filter itself is an algorithm. In control literature, “LDS” may also refer to a deterministic system.

Useful as a continuous-latent baseline for tracking and neural or behavioral trajectories. [Bayesian Filtering and Smoothing](learning-resources.md#bfs) · [LDS worked example](learning-resources.md#ssm-lds) · [Dynamax](software-and-implementations.md#dynamax).

### DLM and structural time series

**Family · interpretable linear components.** Dynamic linear models (DLMs) and structural or unobserved-components models represent evolving level, slope, seasonality, cycles, and regression coefficients as states. A local-level model uses a random-walk level; a local-linear-trend model also lets the slope evolve. Bayesian parameter priors can be added without changing the basic state/observation structure.

**Historical reference:** [Bayesian Forecasting][dlm-paper] — P. Jeff Harrison and Colin F. Stevens, *JRSS B*, 1976. For component specifications see the [official unobserved-components model](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.structural.UnobservedComponents.html); for learning see [Durbin and Koopman](learning-resources.md#durbin-koopman) and [Dynamic Linear Models with R](learning-resources.md#dlm-r). [Software](software-and-implementations.md#probabilistic-and-statistical-ssm-libraries).

### Dynamic factor models

**Family · shared continuous factors.** A small vector of latent factors drives many observed series through linear loadings, with temporal dynamics on the factors and possibly on idiosyncratic residuals. Standard Gaussian versions fit within an LGSSM after augmenting the state with required lags.

Useful for multivariate forecasting and latent common variation. The factor dimension and lag order are separate choices; individual factor coordinates need identification constraints for interpretation. [Official model equations](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.dynamic_factor.DynamicFactor.html) · [statsmodels](software-and-implementations.md#statsmodels).

### ARIMA and VARMA representations

**Family / representation · lag-based time series.** ARMA, integrated or seasonal ARIMA, and multivariate VARMA models admit state-space realizations; exogenous regressors lead to variants such as SARIMAX and VARMAX. Under Gaussian innovations, these connect conventional forecasting models to linear Gaussian state-space machinery.

Use this connection to compare lag-based forecasting and latent-component formulations. A state-space realization is not unique, and its coordinates need not be physical hidden variables. [State-space overview and AR example](https://www.statsmodels.org/stable/statespace.html) · [SARIMAX specification](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html) · [Forecasting text](learning-resources.md#fpp3).

### Linear parameter-varying models

**Family · scheduling-dependent matrices.** LPV models use matrices such as $A(\rho_t)$ and $B(\rho_t)$ that depend on measurable scheduling variables. They describe systems across operating conditions and connect local linear models to gain-scheduled control.

The system is linear in state and input for a fixed scheduling trajectory; if scheduling depends on state or input, the overall behavior can be nonlinear. This differs from inferring an unobserved switching regime in an SLDS. [Official LPV formulation](https://www.mathworks.com/help/control/ug/linear-parameter-varying-models.html) · [Control and identification resources](learning-resources.md#suggested-learning-paths).

## Nonlinear and Non-Gaussian Models

Nonlinearity and distributional assumptions are separate axes. A nonlinear transition can have Gaussian conditional noise, while linear latent dynamics can generate Poisson or binary observations. Heavy-tailed noise, mixtures, and other observation likelihoods are further choices within this broad family.

### Nonlinear Gaussian SSMs

**Family · nonlinear functions with Gaussian conditional noise.** A common form is $x_t=f(x_{t-1},u_{t-1})+w_t$ and $y_t=g(x_t)+v_t$, with Gaussian process and observation noise. Setting process noise to zero gives a deterministic nonlinear dynamical component.

Useful for physical tracking and nonlinear latent dynamics. Gaussian noise does not generally make the filtering posterior Gaussian; EKF, UKF, and particle methods are different approximations for working with the model. [Nonlinear pendulum example](learning-resources.md#dynamax-pendulum) · [Bayesian Filtering and Smoothing](learning-resources.md#bfs) · [Dynamax](software-and-implementations.md#dynamax).

### Dynamic generalized linear models

**Paper / family:** [Dynamic Generalized Linear Models and Bayesian Forecasting][dglm] — Mike West, P. Jeff Harrison, and Helio S. Migon, *JASA*, 1985.

Uses an evolving latent parameter or predictor with a link function and an observation distribution such as an exponential-family likelihood. Dynamic logistic regression and dynamic count models illustrate the construction.

Useful when a changing latent signal drives binary or count observations. Linear latent evolution can coexist with a nonlinear link; the model's specification is distinct from the approximations used for Bayesian updates. [KFAS](software-and-implementations.md#kfas) provides related non-Gaussian observation models.

### Poisson LDS

**Paper / family:** [Empirical models of spiking in neural populations][plds] — Jakob H. Macke et al., NeurIPS 2011.

Combines low-dimensional linear Gaussian latent dynamics with conditionally Poisson spike-count observations, using an exponential intensity link; the paper also considers observed spike-history effects. Useful for modeling shared temporal variation in neural populations.

“Linear” describes the latent dynamics. The observation model and posterior are not those of an LGSSM, and marginal counts need not be Poisson after integrating out the latent state. [LDS and Poisson-observation example](learning-resources.md#ssm-lds).

### Stochastic volatility

**Family · latent observation variance.** A basic model gives latent log-variance an autoregressive evolution and uses it to set the scale of the observed process, for example $y_t=\exp(x_t/2)\epsilon_t$ with Gaussian $\epsilon_t$.

Useful when fluctuations in uncertainty are themselves dynamic. Gaussian log-volatility innovations and conditionally Gaussian observations do not make the joint model linear Gaussian: the state controls observation variance nonlinearly.

**Representative reference:** [Bayesian Analysis of Stochastic Volatility Models][stochastic-volatility] — Eric Jacquier, Nicholas G. Polson, and Peter E. Rossi, *Journal of Business & Economic Statistics*, 1994. [Nonlinear/non-Gaussian inference software](software-and-implementations.md#filtering-tracking-and-sequential-monte-carlo).

## Switching and Hybrid Models

These models combine a discrete regime $z_t$ with a continuous latent state $x_t$. They are useful when one smooth dynamics model is insufficient but local regimes remain interpretable.

### SLDS

**Family · switching linear dynamics.** A switching linear dynamical system, also called a jump Markov linear system, lets a discrete Markov regime select the matrices governing a continuous latent trajectory:

$$
z_t\sim p(z_t\mid z_{t-1}),\qquad
x_t=A_{z_t}x_{t-1}+B_{z_t}u_{t-1}+b_{z_t}+w_t.
$$

For fixed parameters, a Gaussian initial state conditional on the initial mode, independent Gaussian process and observation noises, and linear emissions, conditioning on a complete mode sequence gives a linear Gaussian continuous-state model. Marginalizing unknown modes generally produces a growing mixture, so one ordinary Kalman filter is not an exact general solution.

**Representative reference:** [Learning Switching Linear Models of Human Motion][slds] — Vladimir Pavlovic, James M. Rehg, and John MacCormick, NeurIPS 2000. [SLDS tutorial](learning-resources.md#ssm-slds) · [ssm implementation](software-and-implementations.md#ssm).

### rSLDS

**Paper:** [Bayesian Learning and Inference in Recurrent Switching Linear Dynamical Systems][rslds] — Scott W. Linderman et al., AISTATS 2017.

Makes switching probabilities depend on continuous latent state and optional inputs, for example $p(z_t\mid z_{t-1},x_{t-1},u_{t-1})$. Local linear dynamics can then describe state-dependent transitions and globally nonlinear behavior.

Useful for state-dependent regime changes. Conditioning on modes alone generally leaves non-Gaussian state inference: the switching likelihood depends on continuous state and requires additional augmentation or approximation. This feedback differs from the recurrent memory in an [RSSM](#planet). [rSLDS tutorial](learning-resources.md#ssm-rslds).

## Factorial, Hierarchical, and Nonparametric Models

These are **composable extensions**, not one latent-state type. Factorization changes how simultaneous state components combine; hierarchy can describe temporal nesting or multiscale latent variables; Bayesian nonparametric priors allow flexible model complexity. A hierarchy of priors is different from a hierarchy of temporal dynamics.

### Factorial HMM

**Paper:** [Factorial Hidden Markov Models][fhmm] — Zoubin Ghahramani and Michael I. Jordan, *Machine Learning*, 1997.

Represents the hidden state with multiple latent Markov chains whose joint configuration generates an observation. Useful when several hidden factors act simultaneously instead of one exclusive regime.

The chains can be independent under the prior and become coupled after conditioning on shared observations. Factorial structure does not guarantee easy exact inference, and it differs from nested temporal states.

### Hierarchical HMM

**Paper:** [The Hierarchical Hidden Markov Model: Analysis and Applications][hhmm] — Shai Fine, Yoram Singer, and Naftali Tishby, *Machine Learning*, 1998.

Builds recursively nested hidden Markov submodels to describe temporal structure at different levels. Higher-level states organize lower-level sequences, making this a model of temporal composition.

Its hierarchy is in the state dynamics. It should not be conflated with a factorial set of parallel chains or an HDP prior over transition distributions.

### HDP-HMM

**Family / prior construction:** [Hierarchical Dirichlet Processes][hdp] — Yee Whye Teh et al., *JASA*, 2006.

The HDP-HMM specializes the hierarchical Dirichlet process to transition distributions sharing a countably infinite set of states. It permits uncertainty about how many regimes are occupied by the observed data.

The HDP is a general prior, and the HDP-HMM is its time-series specialization. The inferred regime count depends on data, priors, and inference; this does not automatically select continuous state dimension or create a temporal hierarchy.

### Sticky HDP-HMM

**Paper:** [A sticky HDP-HMM with application to speaker diarization][sticky-hdp] — Emily B. Fox et al., *Annals of Applied Statistics*, 2011.

Adds a prior bias toward self-transitions to encourage persistent regimes and discourage unnecessarily rapid switching. Useful when a flexible state count otherwise produces fragmented segments.

For fixed homogeneous transition parameters, durations are still geometric. Persistence through a prior is different from an explicit duration distribution; compare [HDP-HSMM](#hdp-hsmm).

### HDP-HSMM

**Paper:** [Bayesian Nonparametric Hidden Semi-Markov Models][hdp-hsmm] — Matthew J. Johnson and Alan S. Willsky, *JMLR*, 2013.

Combines a nonparametric prior over reusable states with explicit state-duration distributions. This joins two independent modeling choices: flexible regime count and structured dwell times.

Use when both the number of recurring regimes and their durations matter. It is not interchangeable with adding stickiness to an HMM.

### HDP-SLDS and switching VAR

**Paper:** [Bayesian Nonparametric Inference of Switching Dynamic Linear Models][hdp-slds] — Emily B. Fox et al., *IEEE Transactions on Signal Processing*, 2011.

Extends persistent nonparametric switching to both continuous-latent SLDSs and switching vector autoregressive processes. It provides a direct research comparison between regime-dependent dynamics of observed lags and dynamics of a separate hidden continuous state.

This is a combination of a switching model and a prior over dynamical modes. Mode count and continuous latent dimension remain separate modeling choices.

### Clockwork VAE

**Paper:** [Clockwork Variational Autoencoders][clockwork] — Vaibhav Saxena, Jimmy Ba, and Danijar Hafner, NeurIPS 2021.

Uses a hierarchy of latent sequences whose higher levels update less often than lower levels. This explicitly models multiple temporal scales for video prediction.

It is a deep multiscale latent model, not a discrete-regime SLDS. The update rates are part of the construction; a latent hierarchy does not by itself imply that the number of levels or their rates are inferred automatically. See [Deep Probabilistic Models](#deep-probabilistic-models) for related single-level constructions.

## Gaussian-Process State-Space Models

A Gaussian-process state-space model (GPSSM) places a GP prior on an unknown transition function, for example $x_t=f(x_{t-1},u_{t-1})+w_t$ with $f\sim\mathrm{GP}$. This represents uncertainty about a function shared across time. Conditional on that function the dynamics can be Markov; integrating it out generally couples different time steps. This is a different construction from rewriting a temporal GP covariance as a state-space model.

### Variational GPSSM

**Paper:** [Variational Gaussian Process State-Space Models][vgpssm] — Roger Frigola, Yutian Chen, and Carl E. Rasmussen, NeurIPS 2014.

Uses sparse GP structure and variational learning for nonlinear state-space dynamics, with an approximate posterior over the unknown transition function. Useful when flexible dynamics and function uncertainty matter; the inducing representation is a computational approximation, not a new kind of observation state.

### Bayesian GPSSM with basis functions

**Paper:** [Computationally Efficient Bayesian Learning of Gaussian Process State Space Models][bayesian-gpssm] — Andreas Svensson et al., AISTATS 2016.

Uses a reduced-rank GP representation to make Bayesian learning of nonlinear transition dynamics tractable. Compare its finite basis representation and posterior sampling with the inducing-variable variational approach above. The two papers concern the same broad model family with different representations and learning methods.

For the related temporal-kernel construction, see [GP state-space representations](#temporal-gps-in-state-space-form); for a latent-trajectory GP model used in neuroscience, see [GPFA](#related-models-and-boundaries).

## Continuous-Time Models

Continuous time is a modeling axis: both discrete-state jump processes and continuous-state flows or diffusions can generate observations at irregular times.

### Continuous-time HMMs

**Family · discrete states in continuous time.** A hidden continuous-time Markov chain uses a transition-rate generator $Q$. For a time-homogeneous model, transition probabilities across an interval $\Delta$ are $\exp(Q\Delta)$; observations give noisy or partial information about the current state.

Useful when transitions occur between irregular observation times. Discrete states do not require discrete time, and a CT-HMM is different from a continuous-state SDE. [Model formulation and examples](https://www.jstatsoft.org/article/view/v038i08) — Christopher Jackson, *Multi-State Models for Panel Data: The msm Package for R*, JSS 2011.

### ODE and diffusion state-space models

**Family · continuous states in continuous time.** Deterministic latent dynamics use an ordinary differential equation (ODE); diffusion models use a stochastic differential equation (SDE) to add process noise:

$$
dx(t)=f(x(t),u(t),t)\,dt+L(x(t),t)\,dW(t),\qquad
y_i\sim p(y_i\mid x(t_i)).
$$

Here $W$ is a Wiener process and observations are made at times $t_i$. Linear diffusions include the Ornstein–Uhlenbeck process; nonlinear drift or diffusion gives broader continuous-time SSMs. A deterministic ODE can still be part of a probabilistic model through uncertain initial conditions and noisy observations.

Sampling a continuous process at observation times and numerically approximating its dynamics are distinct steps. [Applied Stochastic Differential Equations](learning-resources.md#sde-book) · [ctsem](software-and-implementations.md#ctsem) · [bssm](software-and-implementations.md#bssm).

### Temporal GPs in state-space form

**Paper / representation:** [Kalman Filtering and Smoothing Solutions to Temporal Gaussian Process Regression Models](https://users.aalto.fi/~ssarkka/pub/gp-ts-kfrts.pdf) — Jouni Hartikainen and Simo Särkkä, IEEE MLSP 2010.

Constructs linear state-space representations for temporal GP regression. Half-integer Matérn kernels admit finite-dimensional realizations; kernels such as the squared exponential require approximation in this construction. This connects GP covariance modeling, continuous-time linear SDEs, and Kalman methods.

Here the GP describes a function of time. In a [GPSSM](#gaussian-process-state-space-models), it instead describes an unknown transition function of the previous state and input.

### Latent ODE

**Paper:** [Latent ODEs for Irregularly-Sampled Time Series][latent-ode-paper] — Yulia Rubanova, Ricky T. Q. Chen, and David Duvenaud, NeurIPS 2019.

Combines a probabilistic initial latent state and observation model with neural ODE evolution, and uses an ODE-RNN recognition model to infer the initial state from irregular observations. Conditional on the initial state, the latent ODE trajectory is deterministic; it does not inject fresh diffusion noise along the path.

Useful for separating observation times from latent evolution. [Implementation entry](software-and-implementations.md#latent-ode).

### Latent SDE

**Paper:** [Scalable Gradients for Stochastic Differential Equations][latent-sde-paper] — Xuechen Li et al., AISTATS 2020.

Develops gradient methods for SDEs and demonstrates variational inference for latent neural SDEs, with learned drift and diffusion. Unlike a latent ODE with only initial-state uncertainty, a diffusion supplies stochastic innovations throughout the trajectory.

Read the latent-SDE example for model construction and the rest of the paper for its computational method; the gradient estimator is not itself a separate SSM family.

<a name="deep-probabilistic-models-and-world-models"></a>

## Deep Probabilistic Models

Neural networks parameterize transition or observation distributions, recurrent memory, or approximate posteriors. These choices produce different generative structures: a neural encoder is not itself the latent dynamics, and an inference network is not the same object as the generative model.

For a comparative teaching treatment, see the [DVAE tutorial and review](learning-resources.md#dvae). For temporal hierarchy see [Clockwork VAE](#clockwork-vae); for continuous-time evolution see [Latent ODE](#latent-ode) and [Latent SDE](#latent-sde).

### Deep Kalman Filters

**Paper / lineage:** [Deep Kalman Filters][dkf] — Rahul G. Krishnan, Uri Shalit, and David Sontag, arXiv preprint, 2015.

**Related published treatment:** [Structured Inference Networks for Nonlinear State Space Models][dmm] — the same authors, AAAI 2017; preprint 2016.

Learns neural transition and emission distributions for a continuous latent Markov process. The later work describes deep Markov models (DMMs) and structured variational inference networks that reflect posterior dependencies.

The generative latent model and its recognition network have different roles. Despite “Kalman” in the earlier title, general nonlinear models do not retain exact Gaussian filtering; the 2015 title should not be assigned the later paper's AAAI venue. [Pyro DMM tutorial](learning-resources.md#pyro-dmm).

### VRNN

**Paper:** [A Recurrent Latent Variable Model for Sequential Data][vrnn] — Junyoung Chung et al., NeurIPS 2015.

Combines stochastic latent variables at each time step with deterministic recurrent memory, letting the prior and observation model depend on sequence history. Useful for richer sequential generative distributions than a deterministic RNN alone.

The random latent variables are not simply an isolated first-order Markov chain: recurrent memory mediates their context. This differs from both independent framewise VAEs and a basic DMM.

### SRNN

**Paper:** [Sequential Neural Models with Stochastic Layers][srnn] — Marco Fraccaro, Søren Kaae Sønderby, Ulrich Paquet, and Ole Winther, NeurIPS 2016.

Couples a deterministic recurrent layer with stochastic state-space dynamics and uses structured variational inference. It provides another explicit way to separate recurrent memory from latent uncertainty.

SRNN and VRNN are related hybrid constructions, but their dependency graphs and inference designs differ. Compare their factorization before treating their names as interchangeable.

### KVAE

**Paper:** [A Disentangled Recognition and Nonlinear Dynamics Model for Unsupervised Learning][kvae] — Marco Fraccaro, Simon Kamronn, Ulrich Paquet, and Ole Winther, NeurIPS 2017.

The Kalman variational autoencoder separates a learned nonlinear observation representation from a latent linear Gaussian dynamics component with time-varying, neural-parameterized coefficients. Kalman filtering and smoothing remain available for the conditional dynamics subproblem.

Useful when combining high-dimensional observations with structured latent inference. Exact conditional calculations do not make all inference in the full nonlinear model exact. [DVAE software entry](software-and-implementations.md#dvae).

### DVBF

**Paper:** [Deep Variational Bayes Filters: Unsupervised Learning of State Space Models from Raw Data][dvbf] — Maximilian Karl et al., ICLR 2017; preprint 2016.

Learns a latent Markov state-space representation from high-dimensional observations while propagating gradients through state transitions. Its dynamics-aware learning construction is intended to support system identification and multi-step prediction.

DVBF names a specific modeling and learning approach. It is more specific than the general dynamical-VAE category, and its name alone does not specify a universal filtering algorithm.

### LFADS

**Paper:** [Inferring single-trial neural population dynamics using sequential auto-encoders][lfads] — Chethan Pandarinath et al., *Nature Methods*, 2018.

Latent factor analysis via dynamical systems uses a sequential VAE to infer neural population dynamics. A recurrent generator produces low-dimensional factors and firing rates, paired with a probabilistic spike-observation model.

The generator evolves deterministically given its sampled initial condition and, when present, sampled inferred inputs. This is a deep probabilistic latent dynamical model, but describing every recurrent update as an independently stochastic transition would obscure its structure. [Neural-data learning resource](learning-resources.md#ml4nd).

### Deep state-space forecasting

**Paper:** [Deep State Space Models for Time Series Forecasting][deepstate] — Syama Sundar Rangapuram et al., NeurIPS 2018.

A recurrent network trained across time series produces the parameters of a linear state-space model for each series. This combines shared neural feature learning with a structured probabilistic forecasting component.

Useful as a bridge between [structural time-series models](#dlm-and-structural-time-series) and deep learning. Neural parameter generation differs from replacing the latent transition itself with an unrestricted nonlinear neural function.

## Action-Conditioned World Models

These models predict latent evolution conditional on actions. E2C structures the transition for control; the recurrent state-space model (RSSM) used in PlaNet and Dreamer versions 1–3 combines deterministic recurrent memory with stochastic state. The surrounding agents differ in how they use predictions to choose or learn actions.

A representative RSSM factorization is

$$
h_t=f(h_{t-1},s_{t-1},a_{t-1}),\qquad
s_t\sim p(s_t\mid h_t),\qquad
y_t\sim p(y_t\mid h_t,s_t).
$$

Here $h_t$ is deterministic memory, $s_t$ is stochastic, and $a_t$ is an action. A recognition model estimates stochastic state from observations; reward and other prediction heads extend the observation model. See the [PlaNet paper](#planet) for the concrete formulation. Different RSSM variants can use continuous or categorical stochastic variables.

### E2C

**Paper:** [Embed to Control: A Locally Linear Latent Dynamics Model for Control from Raw Images][e2c] — Manuel Watter et al., NeurIPS 2015.

Learns a variational latent representation of images with action-conditioned, locally linear dynamics so that control can be carried out in the learned space. It is an early example of shaping the representation for prediction and control.

Local linearity is a defining modeling choice. E2C is not an RSSM and should not be treated as just an earlier name for PlaNet's architecture.

### PlaNet

**Agent / RSSM reference:** [Learning Latent Dynamics for Planning from Pixels][planet] — Danijar Hafner et al., ICML 2019.

Combines deterministic recurrent memory and stochastic latent state in an action-conditioned RSSM learned from images. PlaNet uses the model for online action-sequence planning; the paper also introduces latent overshooting for multi-step training.

**RSSM is the latent model; PlaNet is the planning agent.** This distinction helps compare model structure independently of the controller. [Project](https://danijar.com/project/planet/) · [Software entry](software-and-implementations.md#planet).

### Dreamer

**Agent:** [Dream to Control: Learning Behaviors by Latent Imagination][dreamer] — Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi, ICLR 2020; preprint 2019.

Uses an RSSM world model to train an actor and value function through imagined trajectories. Its main contrast with PlaNet is behavior learning through the model rather than online action-sequence optimization.

The original version combines deterministic memory with continuous stochastic latents. “Dreamer” names the overall learning system, not a separate generic state-space formalism. [Author project](https://danijar.com/project/dreamer/).

### DreamerV2

**Agent:** [Mastering Atari with Discrete World Models][dreamerv2] — Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi, and Jimmy Ba, ICLR 2021; preprint 2020.

Retains an RSSM's deterministic recurrent component while replacing the earlier continuous stochastic representation with categorical latent variables. It trains behavior from imagined trajectories.

This is an important example of an RSSM with discrete stochastic state; it remains different from a conventional finite-state HMM because of its recurrent memory and factorized latent representation. [Author project](https://danijar.com/project/dreamerv2/).

### DreamerV3

**Agent:** [Mastering diverse control tasks through world models][dreamerv3] — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap, *Nature*, 2025.

Continues RSSM world modeling and imagined actor–critic learning, with prediction and training mechanisms designed to work across varied control domains. Its recurrent memory plus stochastic-latent construction remains recognizable; its broader contribution concerns the learning system's robustness.

The earlier 2023 preprint is titled [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104). [Software entry](software-and-implementations.md#dreamerv3). See [related world models](#related-models-and-boundaries) for Dreamer 4's different architecture.

## Structured and Selective SSMs

These entries use state-space recurrences as trainable neural sequence layers. The state is generally deterministic given the input history. Linear state dynamics inside a layer can coexist with nonlinear projections, gating, and stacked blocks in the full network.

With fixed coefficients and sampling intervals, an LTI state-space layer has recurrent and convolutional views. Input-dependent selection changes the recurrence and generally removes the fixed convolution kernel. The progression below separates memory constructions, layer parameterizations, and full architectures. [S4 learning path](learning-resources.md#suggested-learning-paths) · [Software collection](software-and-implementations.md#structured-and-selective-sequence-models).

### HiPPO

**Precursor:** [HiPPO: Recurrent Memory with Optimal Polynomial Projections][hippo-paper] — Albert Gu et al., NeurIPS 2020.

Derives finite-dimensional recurrent memories by projecting signal history onto polynomial bases, including the HiPPO-LegS construction. These dynamics help motivate and initialize later SSM layers. HiPPO is a memory framework, and its paper also builds RNNs from it; it is not the name of one complete S4-style backbone.

[Author explainer](learning-resources.md#hippo).

### LSSL

**Paper:** [Combining Recurrent, Convolutional, and Continuous-time Models with Linear State Space Layers][lssl] — Albert Gu et al., NeurIPS 2021.

Turns continuous-time linear state-space systems into trainable sequence layers, connecting recurrent computation, convolution, and continuous-time evolution. Structured dynamics support long memory, while stacking layers gives a nonlinear neural model. This is a sequence-representation construction, not a Kalman posterior update.

### S4

**Paper:** [Efficiently Modeling Long Sequences with Structured State Spaces][s4-paper] — Albert Gu, Karan Goel, and Christopher Ré, ICLR 2022; preprint 2021.

Uses a diagonal-plus-low-rank representation to compute long-memory SSM convolution kernels efficiently. The same linear component supports recurrent evaluation. Its matrix structure concerns the state transition; it does not imply a probabilistic hierarchy or a sparse conditional-independence graph.

[Annotated implementation](learning-resources.md#annotated-s4) · [Official software entry](software-and-implementations.md#s4).

### DSS

**Paper:** [Diagonal State Spaces are as Effective as Structured State Spaces][dss] — Ankit Gupta, Albert Gu, and Jonathan Berant, NeurIPS 2022.

Studies diagonal state matrices without S4's low-rank correction and demonstrates competitive results on the evaluated long-sequence tasks. A useful simplification for understanding which parts of S4 are necessary; the paper's empirical title is not a universal equivalence between all diagonal and structured systems.

### S4D

**Paper:** [On the Parameterization and Initialization of Diagonal State Space Models][s4d] — Albert Gu et al., NeurIPS 2022.

Analyzes diagonal approximations to S4 and studies their parameterization and initialization, yielding the S4D model. The key lesson is that a diagonal transition alone does not specify a useful long-memory layer: the spectrum, discretization, and initialization matter.

[Mathematical tutorial](learning-resources.md#s4-simple) · [S4 software family](software-and-implementations.md#s4).

### S5

**Paper:** [Simplified State Space Layers for Sequence Modeling][s5] — Jimmy T. H. Smith, Andrew Warrington, and Scott W. Linderman, ICLR 2023; preprint 2022.

Replaces S4's bank of single-input, single-output systems with a multi-input, multi-output SSM and uses parallel scans for sequence computation. The scan also accommodates varying discretization steps and irregular sampling. MIMO structure is distinct from Mamba's input-dependent selection.

[Official software entry](software-and-implementations.md#s5).

### H3

**Paper:** [Hungry Hungry Hippos: Towards Language Modeling with State Space Models][h3] — Daniel Y. Fu et al., ICLR 2023; preprint 2022.

Combines shift and diagonal SSMs with multiplicative interactions to support token recall and comparison. It is a bridge from individual fixed-parameter SSM layers to richer language-model architectures. The paper studies both H3-only and attention-hybrid networks, so those results should be distinguished.

### Mamba

**Paper:** [Mamba: Linear-Time Sequence Modeling with Selective State Spaces][mamba] — Albert Gu and Tri Dao, COLM 2024; preprint 2023.

Makes the discretization step and input/output projections depend on the input, enabling selective retention and forgetting. A hardware-aware scan evaluates the resulting recurrence. In the original formulation, $\Delta$, $B$, and $C$ are input dependent; the continuous-time $A$ need not itself be input dependent.

The changing coefficients prevent use of one fixed global convolution kernel. The recurrent memory is a learned representation, not a Bayesian filtering posterior. [Official software entry](software-and-implementations.md#mamba) · [Scan tutorial](learning-resources.md#mamba-hard).

### Mamba-2

**Paper:** [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality][mamba2] — Tri Dao and Albert Gu, ICML 2024.

Develops structured state-space duality (SSD) through semiseparable matrix structure, connecting particular SSMs and structured masked-attention forms. It yields efficient blockwise computation and the Mamba-2 architecture.

The title does not establish equivalence between arbitrary softmax Transformers and finite-state SSMs. Read the assumptions of the duality when comparing models. [Mamba software family](software-and-implementations.md#mamba).

### Mamba-3

**Paper:** [Mamba-3: Improved Sequence Modeling using State Space Principles][mamba3] — Aakash Lahoti et al., ICLR 2026.

Revisits SSM discretization, uses complex-valued state updates to support state tracking, and develops a multi-input, multi-output formulation aimed at efficient decoding. It is included for changes to the core recurrence and architecture, rather than as an application-specific Mamba derivative.

The state remains a deterministic neural representation. Performance and latency comparisons depend on the paper's model sizes, kernels, hardware, and tasks.

## Related Models and Boundaries

These neighboring approaches help locate the scope of the catalog. The distinction is about the published model construction, not whether an approach could be embedded in a larger probabilistic system.

| Related model or idea | Representative source | Relationship and boundary |
| --- | --- | --- |
| Gaussian-process factor analysis (GPFA) | [Gaussian-Process Factor Analysis for Low-Dimensional Single-Trial Analysis of Neural Population Activity](https://users.ece.cmu.edu/~byronyu/papers/YuJNP2009.pdf) — Byron M. Yu et al., *Journal of Neurophysiology*, 2009 | Places GP priors over latent trajectories and maps them to observations. A generic temporal kernel is not automatically a finite-dimensional Markov transition model; compare [temporal GP state-space realizations](#temporal-gps-in-state-space-form). |
| Koopman-based latent dynamics | [Deep learning for universal linear embeddings of nonlinear dynamics](https://doi.org/10.1038/s41467-018-07210-0) — Bethany Lusch, J. Nathan Kutz, and Steven L. Brunton, *Nature Communications*, 2018 | Learns coordinates in which nonlinear dynamics have a compact linear representation. This is a representation and dynamics-learning approach; latent coordinates alone do not specify a stochastic observation model or posterior. Exact finite-dimensional closure is a substantive assumption, not guaranteed for every nonlinear system. |
| Neural controlled differential equations | [Neural Controlled Differential Equations for Irregular Time Series](https://proceedings.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html) — Patrick Kidger et al., NeurIPS 2020 | Evolves a hidden state driven by an interpolated observation path. Useful for irregular-time sequence processing; this conditional hidden-state model is not automatically an autonomous generative latent SDE. |
| Linear Recurrent Unit (LRU) | [Resurrecting Recurrent Neural Networks for Long Sequences](https://proceedings.mlr.press/v202/orvieto23a.html) — Antonio Orvieto et al., ICML 2023 | Designs a diagonal linear recurrence directly in discrete time, clarifying the roles of initialization, parameterization, and normalization in deep SSM performance. It is a close state-space baseline without requiring a continuous-time derivation or stochastic latent-state inference. |
| World models beyond RSSMs | [World Models](learning-resources.md#world-models) — David Ha and Jürgen Schmidhuber, 2018; [Training Agents Inside of Scalable World Models](https://arxiv.org/abs/2509.24527) — Danijar Hafner, Wilson Yan, and Timothy Lillicrap, 2025 preprint (Dreamer 4) | The earlier World Models construction uses a VAE and mixture-density RNN. Dreamer 4 uses a transformer world model and shortcut forcing. “World model” names a role in an agent; it does not uniquely identify an RSSM architecture, and Dreamer 4 should not be treated as an RSSM revision merely because of its name. |

## Comparison and Composition Guide

The distinctions below summarize the linked entries; they are useful checks when naming a new model or comparing implementations.

| Often-confused concepts | What changes |
| --- | --- |
| HMM versus LGSSM | A finite discrete latent state versus a continuous latent vector; Gaussian observations alone do not make an HMM an LDS. |
| ARHMM versus SLDS | Regime-dependent dynamics of observed lags versus a discrete regime plus a separate continuous hidden process. |
| SLDS versus rSLDS | A Markov regime chain versus switching probabilities that depend on continuous state. |
| rSLDS versus RSSM | State-dependent regime switching versus a deterministic recurrent component combined with stochastic latent variables. The word “recurrent” describes different structures. |
| Nonlinear versus non-Gaussian | A change to transition/observation functions versus a change to probability distributions. Nonlinear Gaussian conditional models generally have non-Gaussian posteriors. |
| GPSSM versus temporal GP in state-space form | A prior on an unknown transition function versus a Markov realization of a temporal covariance model. |
| Hierarchical HMM versus HDP-HMM | Nested state dynamics versus hierarchical priors sharing transition support. The HDP hierarchy is not a temporal abstraction hierarchy. |
| Hierarchical latent model versus stacked neural layers | Explicit multilevel latent variables or update timescales versus network depth. Stacking SSM blocks does not by itself define a hierarchical probabilistic SSM. |
| Number of regimes $K$ versus continuous dimension $D$ | Different model-complexity choices. An HDP prior on regimes does not automatically infer continuous state dimension, a hierarchy, or a different dimension for each regime. |
| Observation noise versus process noise versus parameter uncertainty | Uncertainty in measurements, innovations in dynamics, and uncertainty about the dynamics/likelihood parameters. One does not substitute for the others. |
| LGSSM latent inference versus S4/Mamba state updates | Computing a posterior over a stochastic hidden process versus evaluating a deterministic neural memory recurrence. |
| Model family versus inference/learning method | Changing EKF to UKF or particle filtering changes an approximation procedure; it does not necessarily change the underlying SSM. |

**Composition examples:** a Poisson rSLDS combines continuous latent dynamics, discrete state-dependent switching, and a count observation model; an action-conditioned latent SDE combines control inputs, continuous time, and stochastic dynamics. A hierarchical RSSM adds a latent hierarchy to a recurrent stochastic model, but its levels, timescales, and interactions still need to be specified. These are combinations of modeling choices, not claims that every listed package implements them.

## Curation Notes

- Organize by model assumptions and structural contributions. Use cross-references when a model belongs to several groups.
- Include canonical families and papers that introduce a distinct construction or an instructive comparison. This is a representative map, not an exhaustive bibliography or leaderboard.
- Keep one main entry per research contribution. Use the related-model table to explain neighboring approaches rather than silently relabeling them as probabilistic SSMs.
- Give an accurate title, author attribution, and publication year for paper entries. Distinguish the first preprint year from the verified conference or journal publication.
- Put tutorial treatments in [Learning Resources](learning-resources.md), package details in [Software and Implementations](software-and-implementations.md), and estimator/training-method surveys in [Inference and Learning](../README.md#inference-and-learning). A model paper may still contribute inference methods; describe both roles when needed.
- Add application-specific variants when they introduce a useful modeling distinction. Avoid expanding the catalog solely with every domain adaptation or architecture name.
- When adding a model, describe its state variables, transition and observation assumptions, relation to existing entries, and an appropriate primary source. Do not infer model coverage from a software package name.

*Source metadata and model descriptions reviewed: 2026-12-02. This collection covers representative constructions; the review does not imply that every implementation or empirical claim was reproduced.*

[hmm-paper]: https://doi.org/10.1214/aoms/1177699147
[iohmm]: https://papers.neurips.cc/paper_files/paper/1994/hash/8065d07da4a77621450aa84fee5656d9-Abstract.html
[hsmm]: https://doi.org/10.1198/1061860032030
[dlm-paper]: https://doi.org/10.1111/j.2517-6161.1976.tb01586.x
[dglm]: https://www2.stat.duke.edu/~mw/MWextrapubs/West1985a.pdf
[plds]: https://proceedings.neurips.cc/paper/2011/hash/7143d7fbadfa4693b9eec507d9d37443-Abstract.html
[stochastic-volatility]: https://doi.org/10.1080/07350015.1994.10524553
[slds]: https://papers.neurips.cc/paper_files/paper/2000/hash/ca460332316d6da84b08b9bcf39b687b-Abstract.html
[rslds]: https://proceedings.mlr.press/v54/linderman17a.html
[fhmm]: https://link.springer.com/article/10.1023/A:1007425814087
[hhmm]: https://link.springer.com/article/10.1023/A:1007469218079
[hdp]: https://www.stats.ox.ac.uk/~teh/research/npbayes/jasa2006.pdf
[sticky-hdp]: https://ics.uci.edu/~sudderth/papers/aoas11hdphmm.pdf
[hdp-hsmm]: https://jmlr.org/papers/v14/johnson13a.html
[hdp-slds]: https://doi.org/10.1109/TSP.2010.2102756
[clockwork]: https://proceedings.neurips.cc/paper_files/paper/2021/hash/f490d0af974fedf90cb0f1edce8e3dd5-Abstract.html
[vgpssm]: https://proceedings.neurips.cc/paper_files/paper/2014/hash/875b60cf697a9e09e12c0f07b982e431-Abstract.html
[bayesian-gpssm]: https://proceedings.mlr.press/v51/svensson16.html
[latent-ode-paper]: https://arxiv.org/abs/1907.03907
[latent-sde-paper]: https://proceedings.mlr.press/v108/li20i.html
[dkf]: https://arxiv.org/abs/1511.05121
[dmm]: https://arxiv.org/abs/1609.09869
[vrnn]: https://proceedings.neurips.cc/paper_files/paper/2015/hash/b618c3210e934362ac261db280128c22-Abstract.html
[srnn]: https://proceedings.neurips.cc/paper/2016/hash/208e43f0e45c4c78cafadb83d2888cb6-Abstract.html
[kvae]: https://proceedings.neurips.cc/paper_files/paper/2017/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html
[dvbf]: https://arxiv.org/abs/1605.06432
[lfads]: https://doi.org/10.1038/s41592-018-0109-9
[deepstate]: https://proceedings.neurips.cc/paper_files/paper/2018/hash/5cf68969fb67aa6082363a6d4e6468e2-Abstract.html
[e2c]: https://proceedings.neurips.cc/paper_files/paper/2015/hash/a1afc58c6ca9540d057299ec3016d726-Abstract.html
[planet]: https://proceedings.mlr.press/v97/hafner19a.html
[dreamer]: https://arxiv.org/abs/1912.01603
[dreamerv2]: https://arxiv.org/abs/2010.02193
[dreamerv3]: https://doi.org/10.1038/s41586-025-08744-2
[hippo-paper]: https://proceedings.neurips.cc/paper/2020/hash/102f0bb6efb3a6128a3c750dd16729be-Abstract.html
[lssl]: https://proceedings.neurips.cc/paper/2021/hash/05546b0e38ab9175cd905eebcc6ebb76-Abstract.html
[s4-paper]: https://arxiv.org/abs/2111.00396
[dss]: https://proceedings.neurips.cc/paper_files/paper/2022/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html
[s4d]: https://proceedings.neurips.cc/paper_files/paper/2022/hash/e9a32fade47b906de908431991440f7c-Abstract-Conference.html
[s5]: https://arxiv.org/abs/2208.04933
[h3]: https://arxiv.org/abs/2212.14052
[mamba]: https://arxiv.org/abs/2312.00752
[mamba2]: https://proceedings.mlr.press/v235/dao24a.html
[mamba3]: https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html

