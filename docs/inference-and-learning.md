# Inference and Learning

[Back to Awesome State Space Models](../README.md)

A method-first guide to estimating hidden states, learning dynamics and observation models, and checking the resulting fit. It covers probabilistic SSMs, system identification, deep latent-variable models, and the training of structured or selective neural sequence models.

Use [Fundamentals and Taxonomy](fundamentals-and-taxonomy.md) for definitions and notation, [Models](models.md) for model assumptions, [Learning Resources](learning-resources.md) for derivations and study paths, [Software and Implementations](software-and-implementations.md) for packages, and [Datasets and Benchmarks](datasets-and-benchmarks.md) for evaluation tasks.

## Contents

- [Start Here](#start-here)
- [Targets, Objectives, and Guarantees](#targets-objectives-and-guarantees)
- [Exact Filtering, Smoothing, and Decoding](#exact-filtering-smoothing-and-decoding)
- [Gaussian and Ensemble Approximations](#gaussian-and-ensemble-approximations)
- [Sequential Monte Carlo](#sequential-monte-carlo)
- [Variational Inference and Message Passing](#variational-inference-and-message-passing)
- [Maximum Likelihood and EM](#maximum-likelihood-and-em)
- [Bayesian Parameter Inference](#bayesian-parameter-inference)
- [System Identification](#system-identification)
- [Deep Probabilistic Model Training](#deep-probabilistic-model-training)
- [Structured and Selective SSM Training](#structured-and-selective-ssm-training)
- [Model Selection and Diagnostics](#model-selection-and-diagnostics)
- [Online, Continuous-Time, and Computational Considerations](#online-continuous-time-and-computational-considerations)
- [Suggested Method Comparisons](#suggested-method-comparisons)
- [Curation Notes](#curation-notes)

## Start Here

Choose the quantity you need and the information available at prediction time before choosing an algorithm. These are starting points for a comparison, rather than a performance ranking.

| Problem | Starting methods | Main decision or limitation |
| --- | --- | --- |
| Infer states in a finite-state HMM | [Forward–backward](#forward-backward); [Viterbi](#viterbi-decoding) for a single path | Marginal probabilities and a joint MAP path answer different questions |
| Infer states in a linear Gaussian SSM | [Kalman filtering](#kalman-filtering) and [RTS smoothing](#rts-and-simulation-smoothing) | Exact conditional on the specified model and fixed parameters |
| Track a mildly nonlinear system with a compact belief | [EKF / iterated smoothing](#extended-and-iterated-kalman-methods), [UKF / cubature](#sigma-point-and-cubature-methods) | Compare local linearization with approximate moment propagation |
| Assimilate observations into a large dynamical system | [Ensemble Kalman methods](#ensemble-kalman-methods), [trajectory optimization](#laplace-approximation-and-trajectory-optimization) | Ensemble size, localization, model error, and observation geometry matter |
| Preserve multimodal or strongly non-Gaussian state beliefs | [Particle filtering and smoothing](#sequential-monte-carlo) | Proposal quality, particle count, and degeneracy determine usefulness |
| Infer both regimes and continuous dynamics in an SLDS | [IMM](#switching-and-interacting-multiple-model-filters), [Rao–Blackwellization](#rao-blackwellized-particle-filtering), [structured VI](#structured-variational-inference), [EP](#expectation-propagation) | Conditional Kalman updates do not remove uncertainty over regime histories |
| Learn a statistical SSM from observed sequences | [Marginal likelihood](#direct-likelihood-optimization), [EM](#em-baum-welch-and-lds-learning), [particle learning methods](#particle-score-estimation-and-iterated-filtering) | Determine whether the likelihood, E-step, or score can be computed accurately |
| Quantify uncertainty in model parameters | [Gibbs / FFBS](#gibbs-sampling-and-ffbs), [HMC](#marginalization-and-hmc), [PMCMC](#particle-mcmc), [SMC²](#smc2) | Posterior geometry, identifiability, and sampling diagnostics matter |
| Identify dynamics from designed input–output records | [Prediction-error](#prediction-error-and-simulation-error-methods), [subspace](#subspace-identification) methods | Input excitation, feedback, noise model, and model order must be specified |
| Train a nonlinear latent model from images or neural data | [Amortized inference](#amortized-filtering-and-smoothing), [SVAE](#structured-variational-autoencoders), [particle objectives](#particle-variational-objectives) | Match the approximate posterior and objective to the intended use |
| Learn a filter using labeled hidden states | [Differentiable filters](#differentiable-and-learned-filters) | Supervised state losses and unsupervised observation likelihoods require different data |
| Learn dynamics for planning or imagination | [RSSM and world-model training](#rssm-and-world-model-training) | Separate representation/dynamics learning from policy or planning objectives |
| Train an efficient neural sequence backbone | [S4, S5, Mamba, and SSD](#structured-and-selective-ssm-training) | Deterministic state computation, task loss, and hardware implementation are separate choices |
| Choose state dimension, regime count, or a model family | [Model selection and diagnostics](#model-selection-and-diagnostics) | Match validation to forecasting, interpolation, latent recovery, or control |

## Targets, Objectives, and Guarantees

### What is being inferred?

Follow the repository notation: $x_t$ is a continuous state, $z_t$ a discrete regime, $y_t$ an observation, $u_t$ a supplied input or action, and $\theta$ the model parameters. Inputs are suppressed below; controlled forecasts additionally require future inputs or a policy. A representative model factors as

$$
p_\theta(x_{0:T},y_{1:T})
=p_\theta(x_0)\prod_{t=1}^T p_\theta(x_t\mid x_{t-1})p_\theta(y_t\mid x_t).
$$

| Target | Mathematical object | Information used |
| --- | --- | --- |
| Filtering | $p_\theta(x_t\mid y_{1:t})$ | Observations through the current time |
| Prediction | $p_\theta(x_{t+h}\mid y_{1:t})$ or $p_\theta(y_{t+h}\mid y_{1:t})$ | Past observations, plus specified future inputs when needed |
| Smoothing | $p_\theta(x_t\mid y_{1:T})$ or $p_\theta(x_{0:T}\mid y_{1:T})$ | Later observations can revise earlier states |
| Joint MAP decoding | $\arg\max_{x_{0:T}}p_\theta(x_{0:T}\mid y_{1:T})$ | Selects a trajectory rather than retaining a distribution |
| Parameter estimation | A point estimate of $\theta$ | Training observations and a chosen objective |
| Bayesian parameter inference | $p(\theta\mid y_{1:T})$ or $p(\theta,x_{0:T}\mid y_{1:T})$ | Likelihood and a parameter prior |

Use the [foundations task table](fundamentals-and-taxonomy.md#core-tasks) for the broader context. A filtering recursion may be Bayesian while treating $\theta$ as fixed. Parameter uncertainty requires an additional inference layer.

### Which objective is optimized?

Write $y=y_{1:T}$ and $x=x_{0:T}$. The marginal log likelihood integrates out the latent trajectory:

$$
\ell(\theta)=\log p_\theta(y)
=\sum_{t=1}^T\log p_\theta(y_t\mid y_{1:t-1}).
$$

For an approximate posterior $q_\phi(x\mid y)$, the evidence lower bound is

$$
\mathcal L(\theta,\phi)
=\mathbb E_{q_\phi}\!\left[\log p_\theta(x,y)-\log q_\phi(x\mid y)\right]
\leq \log p_\theta(y).
$$

| Approach | Objective or target | What to distinguish |
| --- | --- | --- |
| Maximum likelihood (ML) | Maximize $\ell(\theta)$ | Exact, approximate, and Monte Carlo likelihood calculations have different errors |
| Maximum a posteriori (MAP) parameters | Maximize $\ell(\theta)+\log p(\theta)$ | Produces a point estimate; it does not summarize the parameter posterior |
| EM / generalized EM | Maximize observed-data likelihood by alternating a posterior E-step with maximization of, or an increase in, the expected complete-data log likelihood | Exact E-steps and suitable M-step updates give nondecreasing observed likelihood under the usual conditions |
| Variational learning | Maximize $\mathcal L(\theta,\phi)$ | The variational family and optimization error affect both states and learned parameters |
| Bayesian parameter inference | Approximate or sample $p(\theta,x\mid y)$ | MCMC, VI, and sequential parameter inference approximate this target in different ways |
| Supervised filter learning | Fit state estimates or beliefs to labeled $x_t$ | State MSE or state-belief NLL differs from marginal observation NLL |
| Prediction- and simulation-error identification | Minimize one-step prediction errors or errors from a free-running simulated trajectory | A likelihood interpretation additionally depends on the noise assumptions and loss |
| Neural sequence training | Optimize a task loss through a deterministic state update | Output likelihood training need not involve a stochastic latent-state posterior |

References: [EM][em], [structured variational inference][variational-switching], [differentiable-filter objectives][differentiable-filters], [system identification][ljung], and [S4][s4].

### What does “exact” mean?

For state inference and likelihood evaluation, **exact** means the algorithm computes the stated quantity, or draws from the stated conditional distribution, for the specified model up to numerical arithmetic. An exact Kalman likelihood can still have a difficult nonconvex parameter-learning problem. A particle approximation has finite-sample error. A Gaussian or variational approximation restricts the posterior representation. An MCMC algorithm with the correct invariant distribution still needs enough well-mixed samples. These guarantees apply to different layers of the computation; they should be reported separately. See [Kalman filtering][kalman], [particle MCMC][pmcmc], and [the parameter-estimation review][particle-parameters].

## Exact Filtering, Smoothing, and Decoding

### Forward-backward

**Target:** finite-state filtering, smoothing, pairwise marginals, and marginal likelihood. **Status:** exact for a finite HMM with computable emissions and specified parameters.

The forward recursion accumulates evidence through time; backward messages supply future evidence for smoothed state and transition probabilities. Summed pairwise probabilities give the expected transition counts used by Baum–Welch; state marginals weight the emission sufficient statistics. Dense transitions over $K$ states cost $O(TK^2)$; sparse or structured transitions can change that cost. Use scaling or log-space calculations for long sequences.

**Reference:** [A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition][rabiner] — Lawrence R. Rabiner, *Proceedings of the IEEE*, 1989. [Derivation](learning-resources.md#rabiner) · [Implementations](software-and-implementations.md#hmms-and-switching-dynamics).

### Viterbi decoding

**Target:** a joint MAP discrete-state trajectory. **Status:** exact dynamic programming for the specified finite-state chain.

Max-product recursion and backtracking choose one most probable complete path. Taking the most probable state independently at each time optimizes a different criterion and can even produce an inadmissible path. Neither output communicates the full posterior uncertainty; retain marginal probabilities when uncertainty or ambiguous segmentation matters.

**Reference:** [Rabiner (1989), decoding section][rabiner]. [HMM model assumptions](models.md#hmm).

### Kalman filtering

**Target:** Gaussian filtering distributions, one-step predictions, and the marginal likelihood. **Status:** exact for linear transitions and observations with a jointly Gaussian initial state and noises under the stated independence assumptions.

Propagate means and covariances, then update with the observation innovation. The innovation distribution supplies each likelihood factor. Known time-varying matrices and supplied inputs fit this framework. Linear dynamics alone do not make filtering exact for non-Gaussian initial or noise distributions.

**Reference:** [A New Approach to Linear Filtering and Prediction Problems][kalman] — Rudolf E. Kalman, *Journal of Basic Engineering*, 1960. [LGSSM specification](models.md#lgssm-and-lds) · [Dynamax](software-and-implementations.md#dynamax) · [statsmodels](software-and-implementations.md#statsmodels).

### RTS and simulation smoothing

**Target:** Gaussian state marginals, lagged covariances, or complete trajectory draws conditioned on a whole observation record. **Status:** exact under the corresponding linear Gaussian assumptions.

The Rauch–Tung–Striebel backward pass revises filtered estimates using later data. Simulation smoothing / forward-filtering backward-sampling draws complete paths with their temporal dependence intact; independently sampling smoothed marginals would lose that dependence. Smoothed moments support EM, while trajectory draws support Bayesian augmentation and uncertainty propagation.

**References:** [Maximum Likelihood Estimates of Linear Dynamic Systems][rts] — Herbert E. Rauch, F. Tung, and C. T. Striebel, *AIAA Journal*, 1965; [Data Augmentation and Dynamic Linear Models][ffbs] — Sylvia Frühwirth-Schnatter, *Journal of Time Series Analysis*, 1994. [Learning with smoothed moments](#em-baum-welch-and-lds-learning).

### Numerical representations

**Information filters** work with precision matrices and information vectors; **square-root filters and smoothers** propagate matrix factors. These are computational representations of Gaussian inference. They can improve conditioning or exploit sparse structure, but do not turn a nonlinear or multimodal posterior into an exact Gaussian one. Prefer factorization-based solves over explicit matrix inverses, and treat diffuse initial conditions and singular covariances explicitly.

**Reference:** [Sequential Square Root Filtering and Smoothing of Discrete Linear Systems][square-root] — Gerald J. Bierman, *Automatica*, 1974. [State-space likelihood and initialization reference][dk-mle].

## Gaussian and Ensemble Approximations

### Extended and iterated Kalman methods

**Target:** filtering or smoothing in differentiable nonlinear systems. **Status:** local approximation.

The EKF linearizes transition and observation functions with Jacobians. Extended smoothers use linearizations across the trajectory; iterated smoothers relinearize around an updated trajectory. In suitable additive-Gaussian models, this connects to Gauss–Newton optimization of a trajectory objective. Poor initialization, strong curvature, and separated modes can defeat a local approximation. Relinearization can improve a local estimate; convergence depends on initialization and the optimization method, and uncertainty remains locally approximated.

**References:** [Bayesian Filtering and Smoothing, second edition][bfs] — Simo Särkkä and Lennart Svensson, 2023, extended-filtering and smoothing chapters; [The Iterated Kalman Smoother as a Gauss–Newton Method][iterated-smoother] — Bradley M. Bell, *SIAM Journal on Optimization*, 1994. [Worked EKF/UKF comparison](learning-resources.md#dynamax-pendulum).

### Sigma-point and cubature methods

**Target:** approximate Gaussian filtering and smoothing without explicit Jacobians. **Status:** approximate moment integration plus a Gaussian representation.

The unscented Kalman filter propagates deterministically chosen weighted points through nonlinear maps. Cubature Kalman filters use integration rules for Gaussian moments; Gauss–Hermite rules offer another accuracy/cost tradeoff. The points are quadrature nodes rather than posterior particles. Gaussian noise with nonlinear maps can still yield non-Gaussian posteriors, so these methods remain approximations.

**References:** [Unscented Filtering and Nonlinear Estimation][ukf] — Simon J. Julier and Jeffrey K. Uhlmann, *Proceedings of the IEEE*, 2004; [Cubature Kalman Filters][ckf] — Ienkaran Arasaratnam and Simon Haykin, *IEEE Transactions on Automatic Control*, 2009. [Filtering implementations](software-and-implementations.md#filtering-tracking-and-sequential-monte-carlo).

### Ensemble Kalman methods

**Target:** state estimation in large systems, often with expensive forecast simulators. **Status:** ensemble-based covariance estimation and Kalman-style analysis updates.

An ensemble propagates through the dynamics and estimates forecast covariances used in the update. Ensemble filters and smoothers can be useful when full covariance propagation is impractical. Finite ensembles introduce sampling error; localization and inflation address particular consequences and require their own choices. Nonlinear forecast propagation does not make the Kalman-style update a general exact Bayesian update.

**Reference:** [The Ensemble Kalman Filter: Theoretical Formulation and Practical Implementation][enkf] — Geir Evensen, *Ocean Dynamics*, 2003. [DAPPER evaluation cases](datasets-and-benchmarks.md#dapper).

### Switching and interacting multiple-model filters

**Target:** regime probabilities and continuous states in switching systems. **Status:** mixture approximation in a general SLDS.

Conditioning on a complete regime sequence can permit Kalman inference, but the number of possible regime histories grows with time. Interacting multiple-model (IMM) filters mix and collapse conditional state distributions to keep a manageable number of filters. The approximation enters through this history compression. A finite HMM's exact forward recursion cannot generally be applied unchanged to an SLDS's continuous-state mixture.

**Reference:** [The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients][imm] — Henk A. P. Blom and Yaakov Bar-Shalom, *IEEE Transactions on Automatic Control*, 1988. Compare [Rao–Blackwellized particles](#rao-blackwellized-particle-filtering), [structured VI](#structured-variational-inference), and [EP](#expectation-propagation).

## Sequential Monte Carlo

### Bootstrap and guided particle filters

**Target:** sequential state distributions and a marginal-likelihood estimate. **Status:** Monte Carlo approximation.

The bootstrap filter samples states from the transition prior and weights them by the observation likelihood. An observation-guided proposal uses the current observation during propagation. An auxiliary particle filter uses predictive information to choose ancestors before propagation and may then use either the transition kernel or an observation-guided proposal. Correct proposal/ancestor weight corrections are essential. Sharp likelihoods, poor proposals, or high effective dimension can collapse the weight distribution even with many particles.

**References:** [Novel Approach to Nonlinear/Non-Gaussian Bayesian State Estimation][bootstrap-pf] — Neil J. Gordon, David J. Salmond, and Adrian F. M. Smith, *IEE Proceedings F*, 1993; [Filtering via Simulation: Auxiliary Particle Filters][apf] — Michael K. Pitt and Neil Shephard, *JASA*, 1999. [Particle-filtering and smoothing tutorial][smc-tutorial] · [particles](software-and-implementations.md#particles).

### Resampling and degeneracy

**Target:** redistribute effort from negligible-weight to useful particles. **Status:** a component of SMC, with its own Monte Carlo variability.

For normalized weights $\{w_i\}$, $1/\sum_i w_i^2$ is a common weight-degeneracy diagnostic. Resampling produces equally weighted particles and can duplicate ancestors; a healthy weight diagnostic immediately after resampling does not establish diverse paths. Multinomial, residual, stratified, and systematic schemes have different variance and ordering properties. Resampling schedules and random seeds belong in reported configurations.

**Reference:** [Comparison of Resampling Schemes for Particle Filtering][resampling] — Randal Douc, Olivier Cappé, and Eric Moulines, 2005 author manuscript. Distinguish this particle-weight diagnostic from the autocorrelation-based effective sample size used in MCMC.

### Particle smoothing

**Target:** past-state marginals, complete trajectories, and additive sufficient statistics conditioned on the observation record. **Status:** particle approximation.

Simply tracing surviving filter ancestries gives poor path diversity over long records. Forward-filtering backward-smoothing (FFBSm) and backward-simulation (FFBSi) methods use stored particle approximations and backward kernels to improve smoothing. Their cost, transition-density requirements, and storage needs differ from those of a forward filter. A smoother can supply the expectations needed by EM or gradient-based learning.

**Reference:** [Sequential Monte Carlo Smoothing for General State Space Hidden Markov Models][particle-smoothing] — Randal Douc, Aurélien Garivier, Eric Moulines, and Jimmy Olsson, *Annals of Applied Probability*, 2011. [SMC study path](learning-resources.md#suggested-learning-paths).

### Rao-Blackwellized particle filtering

**Target:** mixed or partially tractable state posteriors. **Status:** analytical conditional inference combined with a particle approximation.

Sample the intractable component, such as a regime history, and integrate the conditionally tractable component, such as a linear Gaussian state, with an appropriate exact recursion. This reduces unnecessary sampling when the conditional structure is available. The sampled component still has finite-particle error and can suffer degeneracy; a conditionally exact Kalman update does not make the full hybrid posterior exact.

**Reference:** [Rao-Blackwellised Particle Filtering for Dynamic Bayesian Networks][rbpf] — Arnaud Doucet, Nando de Freitas, Kevin Murphy, and Stuart Russell, *UAI*, 2000. [Switching models](models.md#switching-and-hybrid-models).

## Variational Inference and Message Passing

### Laplace approximation and trajectory optimization

**Target:** approximate filtering distributions or a local trajectory mode and its uncertainty. **Status:** local approximation or optimization.

Sequential Laplace filters approximate conditional moments at each step; a trajectory Laplace approximation uses curvature near a path mode. Chain structure can make the required optimization and linear algebra efficient. A path estimate alone is not a posterior distribution, and one local Gaussian can miss competing modes. Weak-constraint 4D-Var minimizes penalties for departures from prior states, observations, and model dynamics; under corresponding Gaussian error assumptions this is a trajectory MAP objective. Variational Bayesian inference instead optimizes a distributional approximation.

**References:** [Approximate Methods for State-Space Models][laplace] — Shinsuke Koyama, Lucia Castellanos Pérez-Bolde, Cosma Rohilla Shalizi, and Robert E. Kass, *Journal of the American Statistical Association*, 2010; [Accounting for an Imperfect Model in 4D-Var][weak-4dvar] — Yannick Trémolet, *Quarterly Journal of the Royal Meteorological Society*, 2006; [iterated-smoother connection][iterated-smoother].

### Structured variational inference

**Target:** a tractable approximation to a joint latent posterior, optionally together with parameters. **Status:** optimization within a chosen distribution family.

Mean-field choices remove selected dependencies; structured families retain useful chains or blocks so that message passing remains available. For switching SSMs, one can couple approximate discrete and continuous factors and alternate their updates. A higher ELBO is a useful optimization diagnostic, but the approximation gap can vary across models or families and does not certify calibrated state uncertainty.

**Reference:** [Variational Learning for Switching State-Space Models][variational-switching] — Zoubin Ghahramani and Geoffrey E. Hinton, *Neural Computation*, 2000. [SLDS worked examples](software-and-implementations.md#ssm).

### Expectation propagation

**Target:** approximate marginal distributions through tractable messages. **Status:** moment-matching approximation.

Expectation propagation (EP) iteratively refines approximate factors or messages using local tilted distributions. Dynamic Bayesian networks and switching systems offer examples where exact messages grow too complex. The projected family, update schedule, and damping influence behavior. Ordinary EP iterations may fail to converge, and EP's approximation criterion differs from the usual reverse-KL variational objective.

**Reference:** [Expectation Propagation for Approximate Inference in Dynamic Bayesian Networks][ep] — Tom Heskes and Onno Zoeter, *UAI*, 2002.

### Structured variational autoencoders

**Target:** rapid approximate inference while retaining graphical-model structure. **Status:** neural recognition plus structured variational inference.

A recognition network maps observations into conjugate local evidence potentials, then graphical-model message passing computes structured variational factors. This offers an intermediate design between a fully hand-designed approximation and an unconstrained encoder. Exact Kalman or HMM calculations inside the recognition procedure can still form part of an approximate posterior for the full nonlinear model.

**Reference:** [Composing Graphical Models with Neural Networks for Structured Representations and Fast Inference][svae] — Matthew J. Johnson et al., *NeurIPS*, 2016. Continue with [amortized SSM inference](#amortized-filtering-and-smoothing).

## Maximum Likelihood and EM

### Direct likelihood optimization

**Target:** ML or MAP parameter estimates after summing/integrating out states. **Prerequisite:** a sufficiently accurate likelihood evaluation and an appropriate optimizer.

For a finite HMM or LGSSM, the forward or Kalman recursion evaluates the marginal likelihood. Numerical optimization can use analytical derivatives, automatic differentiation, or other suitable search procedures. Constrain transition probabilities and noise covariances through valid parameterizations. For nonlinear models, differentiating an approximate filter optimizes that approximation; it does not make the likelihood exact. Initial-state handling and parameter constraints must match between methods being compared.

**Reference:** [Maximum Likelihood Estimation of Parameters][dk-mle] — chapter in James Durbin and Siem Jan Koopman's *Time Series Analysis by State Space Methods*, second edition, 2012. [Dynamax learning notebook](learning-resources.md#dynamax-learning) · [statsmodels](software-and-implementations.md#statsmodels).

### EM, Baum-Welch, and LDS learning

**Target:** maximize the observed-data likelihood through expected complete-data sufficient statistics.

For iteration $k$, the E-step forms

$$
Q(\theta\mid\theta^{(k)})
=\mathbb E_{p_{\theta^{(k)}}(x\mid y)}[\log p_\theta(x,y)],
$$

and the M-step maximizes it; generalized EM instead takes an update that increases it. HMM Baum–Welch uses smoothed state/transition counts. LDS EM uses smoothed means, second moments, and lag-one cross moments. An exact E-step and an M-step that increases $Q$ give nondecreasing observed likelihood under the usual conditions, but do not guarantee a global optimum. Approximate or noisy E-steps need their own convergence analysis. Replacing a posterior expectation with a decoded path is a different procedure.

**References:** [Maximum Likelihood from Incomplete Data via the EM Algorithm][em] — Arthur P. Dempster, Nan M. Laird, and Donald B. Rubin, *JRSS B*, 1977; [Baum–Welch maximization result][baum-welch] — Leonard E. Baum et al., 1970; [An Approach to Time Series Smoothing and Forecasting Using the EM Algorithm][lds-em] — Robert H. Shumway and David S. Stoffer, 1982. [Explicit LDS derivation][em-lds].

### Online EM and stochastic approximation EM

**Target:** parameter learning with incremental sufficient-statistic updates or sampled E-steps. **Distinction:** streaming data and stochastic optimization on a fixed dataset are different settings.

Online EM updates running expected statistics as observations arrive, with a step-size schedule controlling adaptation. Stochastic approximation EM (SAEM) can instead repeatedly sample latent paths for the same dataset and average their sufficient statistics. Conditional-particle methods make SAEM available when exact path sampling is unavailable. Neither “online” nor “stochastic” by itself implies constant total memory, tracking of changing parameters, or unbiased finite-time estimates.

**References:** [Online EM Algorithm for Hidden Markov Models][online-em] — Olivier Cappé, *Journal of Computational and Graphical Statistics*, 2011; [An Efficient Stochastic Approximation EM Algorithm Using Conditional Particle Filters][particle-saem] — Fredrik Lindsten, *ICASSP*, 2013.

### Particle score estimation and iterated filtering

**Target:** point estimation in nonlinear or non-Gaussian models where analytical marginalization is unavailable.

Under suitable regularity conditions, Fisher's identity expresses the likelihood gradient as a smoothing expectation:

$$
\nabla_\theta\log p_\theta(y)
=\mathbb E_{p_\theta(x\mid y)}[\nabla_\theta\log p_\theta(x,y)].
$$

Particle score estimators approximate this quantity; path degeneracy can make long-record gradients noisy. **Iterated filtering (IF2)** takes another route: repeated particle filters with cooling artificial parameter perturbations search for an MLE. It can use simulated latent transitions and evaluable observation weights without transition-density evaluation or derivatives. Those artificial perturbations are an estimation device, distinct from a scientific model of parameter drift.

**References:** [Particle Approximations of the Score and Observed Information Matrix in State Space Models with Application to Parameter Estimation][particle-score] — George Poyiadjis, Arnaud Doucet, and Sumeetpal S. Singh, *Biometrika*, 2011; [Inference for Dynamic and Latent Variable Models via Iterated, Perturbed Bayes Maps][if2] — Edward L. Ionides et al., *PNAS*, 2015. [Comparative review][particle-parameters] · [pomp](software-and-implementations.md#pomp).

## Bayesian Parameter Inference

Add a parameter prior to target $p(\theta,x\mid y)\propto p(\theta)p_\theta(x,y)$. The methods below differ in how they integrate or sample states and update parameters. Priors and parameterization affect both scientific interpretation and computational geometry.

### Gibbs sampling and FFBS

**Target:** a joint state-and-parameter posterior through conditional updates.

Alternate a whole-trajectory draw conditional on parameters with a valid parameter update conditional on that trajectory. FFBS exploits finite-state or Gaussian chain structure when available; conditional conjugacy can simplify parameter draws. Joint path draws capture temporal dependence in each draw and can improve mixing relative to single-site Gibbs. Strong state–parameter dependence or regime-label symmetry can still slow mixing. State-path samples and smoothed means play different roles.

**References:** [Data Augmentation and Dynamic Linear Models][ffbs] — Sylvia Frühwirth-Schnatter, 1994; [On Gibbs Sampling for State Space Models][carter-kohn] — C. K. Carter and Robert Kohn, *Biometrika*, 1994. [DLM software](software-and-implementations.md#dlm).

### Marginalization and HMC

**Target:** a differentiable posterior over continuous parameters, optionally including continuous states.

When possible, integrate out latent states with a Kalman or HMM forward recursion, then apply HMC/NUTS to the remaining continuous parameters. Conditional smoothing can recover states afterward. This avoids treating every latent coordinate as a sampler variable, although posterior geometry and gradients still matter. Discrete states require marginalization or a separate discrete update; ordinary HMC cannot move directly through discrete labels. Joint HMC over continuous trajectories is another option when its density is differentiable and well parameterized.

**References:** [Stan's Gaussian dynamic linear model likelihood][stan-dlm] and [HMM marginalization functions][stan-hmm]. [Dynamax HMC example](learning-resources.md#dynamax-hmc) · [Probabilistic programming backends](software-and-implementations.md#probabilistic-programming-backends).

### Particle MCMC

**Target:** Bayesian inference when particle methods handle latent-state calculations.

Particle marginal Metropolis–Hastings (PMMH) uses a nonnegative, unbiased likelihood estimator in an extended-state MCMC construction. Under its conditions, the invariant parameter distribution is the desired posterior even at a finite particle count; finite runs still have Monte Carlo error. The log of an unbiased likelihood estimate is generally biased, and a noisy estimate can severely impair mixing. Particle Gibbs uses conditional SMC for trajectory updates; ancestor sampling can improve path mixing in suitable models.

**References:** [Particle Markov Chain Monte Carlo Methods][pmcmc] — Christophe Andrieu, Arnaud Doucet, and Roman Holenstein, *JRSS B*, 2010; [Particle Gibbs with Ancestor Sampling][pgas] — Fredrik Lindsten, Michael I. Jordan, and Thomas B. Schön, *JMLR*, 2014. [particles](software-and-implementations.md#particles).

### SMC2

**Target:** sequential Bayesian parameter posteriors, with latent states integrated through inner particle filters.

SMC² maintains an outer set of parameter particles, each associated with a state filter, and rejuvenates them with particle MCMC moves. This addresses static-parameter degeneracy more carefully than simply appending a fixed parameter to a standard state particle. Sequential processing can still require growing computation, replay, or storage; report inner and outer particle counts and rejuvenation settings.

**Reference:** [SMC²: An Efficient Algorithm for Sequential Analysis of State Space Models][smc2] — Nicolas Chopin, Pierre E. Jacob, and Omiros Papaspiliopoulos, *JRSS B*, 2013. [Parameter-inference overview][particle-parameters].

### Simulator-based parameter inference

**Target:** parameter uncertainty when the full model can be simulated but its likelihood components are difficult to evaluate.

Approximate Bayesian computation (ABC) compares simulated and observed data through a discrepancy and tolerance; sequential ABC progressively focuses the parameter population. Neural likelihood/posterior approximations are another broader simulation-based route. The simulator, summaries, simulation budget, and approximation checks become part of the method. A bootstrap particle filter already permits simulation-only latent transitions if observation weights are evaluable; an intractable transition density alone does not force ABC.

**References:** [Approximate Bayesian Computation Scheme for Parameter Inference and Model Selection in Dynamical Systems][abc] — Tina Toni et al., *Journal of the Royal Society Interface*, 2009; [Likelihood-Free Inference with Emulator Networks][emulator] — Jan-Matthis Lueckmann et al., *PMLR*, 2019. For model comparison, [Robert et al. (2011)][abc-model-choice] explain why summaries sufficient within individual models may still lose essential cross-model evidence.

## System Identification

Identification emphasizes learning a dynamical input–output relation from experiments or observational records. It overlaps with likelihood-based SSM learning, while bringing experimental design, input excitation, realizations, feedback, and prediction-versus-simulation objectives into focus.

### Prediction-error and simulation-error methods

**Target:** parameters that explain measured outputs under specified inputs.

Prediction-error methods compare each output with its model-based predictor. Simulation-error methods compare a free-running model trajectory with outputs over a horizon. With an appropriate noise model, a prediction-error criterion can correspond to likelihood maximization; arbitrary squared simulation error is a different objective. Initial states, input excitation, disturbances, and closed-loop input–noise dependence affect what can be identified. Report whether true observations are fed back into predictions during evaluation.

**Reference:** [System Identification: Theory for the User, second edition][ljung] — Lennart Ljung, 1999. [Identification software](software-and-implementations.md#control-and-system-identification) · [Input–output benchmarks](datasets-and-benchmarks.md#system-identification-and-scientific-dynamics).

### Subspace identification

**Target:** a finite-dimensional linear realization and a candidate model order.

Subspace methods organize input–output records into block Hankel matrices and use projections and decompositions to estimate predictive subspaces and system matrices. N4SID is a canonical example. Input excitation, rank conditions, noise assumptions, and conditioning matter. Minimal realizations of the same linear input–output map are equivalent up to a similarity transform; identifying a particular stochastic noise decomposition can require additional assumptions. Coordinates need not equal physical states. Subspace estimates can initialize subsequent likelihood or prediction-error optimization.

**Reference:** [N4SID: Subspace Algorithms for the Identification of Combined Deterministic-Stochastic Systems][n4sid] — Peter Van Overschee and Bart De Moor, *Automatica*, 1994. [ControlSystemIdentification.jl](software-and-implementations.md#controlsystemidentification) · [SIPPY](software-and-implementations.md#sippy).

### Spectral and moment-based learning

**Target:** a predictive representation recovered from observable moments.

Spectral HMM methods use low-order observation moments and linear algebra to avoid an EM-style iterative latent-variable optimization. Their guarantees depend on model-specific rank, conditioning, and sampling assumptions; they are not a universal replacement for likelihood learning. Finite-sample moment estimates can give numerically problematic predictions, and independent-sequence theory cannot be transferred automatically to a dependent long trajectory. Predictive representations and interpretable latent parameters are different outputs.

**Reference:** [A Spectral Algorithm for Learning Hidden Markov Models][spectral-hmm] — Daniel Hsu, Sham M. Kakade, and Tong Zhang, *Journal of Computer and System Sciences*, 2012; earlier preprint 2008.

## Deep Probabilistic Model Training

Neural transitions, emissions, and recognition networks change the parameterization and the available approximations. Specify the generative model, approximate posterior, conditioning information, objective, and gradient estimator separately.

### Amortized filtering and smoothing

**Target:** reuse a learned recognition network across observations or sequences to approximate latent posteriors.

A causal encoder can use observations through $t$; a smoothing encoder can use future observations. Structured inference networks preserve dependencies between adjacent latent variables while incorporating observations through a recurrent encoder. Train the model and recognition parameters with an ELBO or a stated alternative. Amortization saves repeated optimization at the cost of approximation and training-distribution dependence. A bidirectional training encoder cannot be used unchanged for a zero-latency online filtering task.

For suitable continuous latent distributions, differentiable reparameterization permits pathwise gradients of sampled ELBO terms. Discrete latent variables require a separately specified estimator or marginalization scheme; differentiating a sampled categorical label as if it were continuous is insufficient.

**References:** [Deep Kalman Filters][dkf] — Rahul G. Krishnan, Uri Shalit, and David Sontag, 2015 preprint; [Structured Inference Networks for Nonlinear State Space Models][dmm] — the same authors, *AAAI*, 2017; [Auto-Encoding Variational Bayes][aevb] — Diederik P. Kingma and Max Welling, *ICLR*, 2014. [Pyro DMM tutorial](learning-resources.md#pyro-dmm) · [Deep model catalog](models.md#deep-probabilistic-models).

### Particle variational objectives

**Target:** jointly learn a generative model and useful sequential proposals using an SMC-based bound.

For a positive unbiased marginal-likelihood estimator $\widehat Z$, Jensen's inequality gives $\mathbb E[\log\widehat Z]\leq\log p_\theta(y)$. FIVO and AESMC use particle-based objectives of this kind. Proposal design and resampling affect the bound, estimator variance, and gradients. Omitting discrete-resampling gradient terms or using a relaxation requires an explicit bias/variance statement. A tighter likelihood bound does not automatically give better proposal learning, and the word “filtering” in an objective's name does not establish that every proposal uses only past observations.

**References:** [Filtering Variational Objectives][fivo] — Chris J. Maddison et al., *NeurIPS*, 2017; [Auto-Encoding Sequential Monte Carlo][aesmc] — Tuan Anh Le et al., *ICLR*, 2018.

### Differentiable and learned filters

**Target:** train models, gains, features, noise estimates, or proposals through a filtering computation.

Differentiable EKF/UKF/PF approaches retain an algorithmic structure while learning selected components. Their training may use observation likelihoods, supervised hidden-state losses, or task-specific costs; always state which labels are required. Discrete resampling needs special gradient treatment. KalmanNet uses an RNN to predict the gain for a model-based innovation update and originally uses supervised state-estimation error; a useful point estimate alone does not establish calibrated posterior covariance.

**References:** [Differentiable Particle Filters: End-to-End Learning with Algorithmic Priors][dpf] — Rico Jonschkowski, Divyam Rastogi, and Oliver Brock, *Robotics: Science and Systems*, 2018; [How to Train Your Differentiable Filter][differentiable-filters] — Alina Kloss, Georg Martius, and Jeannette Bohg, *Autonomous Robots*, 2021; [KalmanNet][kalmannet] — Guy Revach et al., *IEEE Transactions on Signal Processing*, 2022. [torchfilter](software-and-implementations.md#torchfilter).

### RSSM and world-model training

**Target:** learn action-conditioned latent dynamics and observation/reward predictions that support planning or imagined rollouts.

An RSSM combines deterministic recurrent memory with stochastic latent states. PlaNet's causal recognition model updates the latent state using current observations during training and online planning. The latent prior rolls states forward under actions without future observations. Representation/dynamics training uses reconstruction or prediction terms and posterior–prior regularization, with the exact losses depending on the agent. PlaNet also studies multistep latent overshooting. Dreamer adds actor and value learning in imagined trajectories: report these behavior objectives separately from world-model fitting. State KL balancing, free bits, stop-gradients, and loss weights explicitly when used.

**References:** [Learning Latent Dynamics for Planning from Pixels][planet] — Danijar Hafner et al., *ICML*, 2019; [Dream to Control: Learning Behaviors by Latent Imagination][dreamer] — Danijar Hafner et al., *ICLR*, 2020. [Agent variants and papers](models.md#action-conditioned-world-models) · [World-model implementations](software-and-implementations.md#deep-latent-dynamics-and-world-models).

## Structured and Selective SSM Training

For these sequence layers, the internal state is normally computed deterministically from the input prefix and trained weights. Training can maximize an output likelihood or minimize a classification, forecasting, or other task loss. In this context, “inference” often means running the network or generating tokens. It does not by itself mean computing a Bayesian posterior over latent trajectories.

**Gradient computation:** backpropagate through the unrolled recurrence or its equivalent convolution/scan computation. Backpropagation through time (BPTT) differentiates temporal dependencies; truncating gradient history changes the gradient approximation and its available long-range credit assignment. Carrying a state across chunks, resetting it, and detaching it from the gradient graph are different choices. State the chunk length and gradient horizon. [An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories][tbptt] — Ronald J. Williams and Jing Peng, *Neural Computation*, 1990.

### Convolutional training and recurrent evaluation

**Target:** efficient evaluation and differentiation of an LTI state-space sequence layer.

S4 exploits a structured state matrix to construct a convolution kernel for parallel sequence processing and also supports recurrent evaluation. These are representations of the same linear core, with assumptions about discretization, initial state, and boundary handling; surrounding nonlinear layers remain part of the larger network. Initialization, stability parameterization, sequence length, and optimizer configuration all affect training. A continuous-time parameterization does not make the training loss a continuous-time likelihood.

**Reference:** [Efficiently Modeling Long Sequences with Structured State Spaces][s4] — Albert Gu, Karan Goel, and Christopher Ré, *ICLR*, 2022. [S4 implementation](software-and-implementations.md#s4) · [Annotated S4](learning-resources.md#annotated-s4).

### Parallel scans for sequence layers

**Target:** evaluate recurrence compositions in parallel over a supplied sequence.

S5 uses a multi-input, multi-output state-space layer with an efficient associative scan. Parallel training over a complete input sequence can still implement a causal recurrence; parallelism does not imply that an output depends on future inputs. Computational depth, total work, memory traffic, and wall-clock time are distinct quantities. Report sequence length, batch size, numerical precision, kernels, and hardware for efficiency comparisons.

**Reference:** [Simplified State Space Layers for Sequence Modeling][s5] — Jimmy T. H. Smith, Andrew Warrington, and Scott W. Linderman, *ICLR*, 2023. [S5 implementation](software-and-implementations.md#s5). For the corresponding idea in probabilistic inference, see [parallel Bayesian smoothers](#parallel-bayesian-filtering-and-smoothing).

### Selective scans and state-space duality

**Target:** train input-dependent state updates efficiently.

Mamba makes selected recurrence/readout parameters depend on the current input, which removes the fixed LTI convolution form. Its hardware-aware scan supports sequence processing, and recurrence supports incremental generation. Mamba-2 develops a structured state-space duality (SSD) formulation with another computational organization. These choices affect the computation of a task-trained network; they do not specify an EM algorithm, posterior family, or Bayesian parameter prior.

**References:** [Mamba: Linear-Time Sequence Modeling with Selective State Spaces][mamba] — Albert Gu and Tri Dao, *COLM*, 2024; [Transformers Are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality][ssd] — Tri Dao and Albert Gu, *ICML*, 2024. [Mamba implementation](software-and-implementations.md#mamba) · [Model-family context](models.md#structured-and-selective-ssms).

## Model Selection and Diagnostics

### Choose a validation target

Selecting state dimension, regime count, duration structure, latent hierarchy, or a prior is a model-selection problem. A good training objective value answers only part of it. The following is an editorial workflow; use the linked methods and benchmark protocols for the actual experiment.

| Question | Useful checks | Interpretation limit |
| --- | --- | --- |
| Does the model predict future observations? | Rolling-origin or leave-future-out evaluation at the intended horizon; predictive log scores and interval coverage | Random observation holdouts can answer an interpolation question with future information available |
| Does it reconstruct missing measurements? | An explicit masking protocol and conditional predictive score | Interpolation quality alone does not establish forecasting performance |
| Is a larger state dimension or regime count useful? | Held-out performance, learning curves, repeated initializations, occupancy/dwell behavior, and computational cost | Better training fit need not imply identifiable or scientifically meaningful states |
| Does uncertainty behave as claimed? | State/predictive coverage on simulated cases, posterior predictive checks, and calibration diagnostics | State, parameter, and observation uncertainty are different quantities |
| Are the inferred dynamics scientifically recoverable? | Parameter recovery, likelihood profiles, sensitivity to priors, and multiple observation/input conditions | A good observation forecast can coexist with weakly identified latent parameters |
| Does an inference algorithm work correctly? | Exact small-model references, simulation-based calibration, convergence and Monte Carlo diagnostics | Computation under an assumed model and adequacy for real data are different checks |

**Chronological validation:** [Approximate Leave-Future-Out Cross-Validation for Bayesian Time Series Models][lfo] — Paul-Christian Bürkner, Jonah Gabry, and Aki Vehtari, 2020; [official worked example][lfo-example]. Match the horizon and what data are available at deployment. Fit preprocessing and hyperparameters within each training split, and keep final evaluation data separate.

**Information criteria and evidence:** AIC/BIC can be useful within appropriate regular, consistently fitted model classes; inspect the likelihood definition, parameter count, and effective sampling assumptions. Mixture/switching models, boundary solutions, and latent symmetries complicate naive penalties. Bayesian model evidence integrates $p_\theta(y)$ over a parameter prior, so it differs from the state-marginal likelihood evaluated at fitted parameters. ELBOs include an inference gap; comparing bounds from differently expressive recognition families is not an automatic comparison of marginal likelihoods. See [state-space likelihood practice][dk-mle], [parameter redundancy][redundancy], and [structured variational learning][variational-switching].

### Identifiability and latent-coordinate ambiguity

Regime labels can be permuted without changing a model's observable distribution, and an unconstrained linear latent realization can be transformed by an invertible change of coordinates. Account for these symmetries before comparing inferred states or parameters with ground truth. Physical interpretation needs appropriate constraints, measurements, or experimental design; it does not follow from a visually clean latent trajectory. See [subspace identification][n4sid] and the [foundations guide](fundamentals-and-taxonomy.md#system-properties).

**Practical warning example:** [State-Space Models' Dirty Little Secrets: Even Simple Linear Gaussian Models Can Have Estimation Problems][dirty-secrets] — Marie Auger-Méthé et al., *Scientific Reports*, 2016, demonstrates difficulties separating process and observation variability. **Structural check:** [Parameter Redundancy in Discrete State-Space and Integrated Models][redundancy] — Diana J. Cole and Rachel S. McCrea, *Biometrical Journal*, 2016. Regularization or a prior may stabilize estimation while leaving weak data identification unresolved.

### Check computation and model adequacy separately

| Method or claim | Diagnostics worth reporting |
| --- | --- |
| Kalman / Gaussian filtering | Innovation means and autocorrelations, covariance conditioning, predictive coverage, sensitivity to initialization |
| EM / numerical ML | Objective trace, stopping rule, repeated starts, constraint violations, and whether the E-step/likelihood was approximate |
| Particle methods | Particle counts, proposal/resampling rules, weight concentration, ancestral diversity, and variability across independent runs |
| MCMC | Multiple-chain diagnostics, autocorrelation-based ESS, Monte Carlo error, divergences for HMC, and label-invariant summaries when appropriate |
| Variational / amortized inference | Optimization trace, approximation-family sensitivity, posterior predictive checks, and comparison with a stronger small-scale reference |
| Deep models / world models | Per-term losses, latent usage, causal versus smoothing encoder, observation-free rollouts, seed variation, and separate downstream task performance |

**Calibration reference:** [Validating Bayesian Inference Algorithms with Simulation-Based Calibration][sbc] — Sean Talts et al., 2018 preprint. SBC draws parameters from the prior, simulates observations, refits, and checks calibration across repeated datasets; a single fixed-parameter recovery exercise is a different diagnostic. SBC can detect computational problems, but successful calibration under the simulator does not establish that the assumed model fits the real system. [Posterior predictive checks][ppc] address a complementary question. See [benchmark metrics](datasets-and-benchmarks.md#evaluation-metrics) for measures tied to specific tasks.

## Online, Continuous-Time, and Computational Considerations

### Streaming and observation structure

| Setting | Method considerations | Reference |
| --- | --- | --- |
| Online state estimation | A filter maintains a current belief; a full smoother uses future observations. Fixed-lag smoothing trades latency for retrospective information | [Filtering and smoothing][bfs] |
| Online parameter learning | Running EM statistics, recursive scores, or sequential Bayesian parameter methods introduce additional state and approximation choices | [Online EM][online-em], [SMC²][smc2] |
| Missing observations | Apply only the available observation factors; with no observation, propagate the state belief. Model informative missingness explicitly if it affects the data-generating process | [State-space statistical treatment][dk-book] |
| Uneven observation times | Transition dynamics and process-noise covariance must reflect each elapsed interval | [Applied Stochastic Differential Equations][sde] |
| Continuous-time dynamics | Linear Gaussian SDE transitions can sometimes be discretized exactly; nonlinear diffusion transitions usually introduce numerical or statistical approximations | [Applied Stochastic Differential Equations][sde] |
| Continuous-state diffusion versus finite-state jump process | The former needs diffusion-specific evolution; the latter can use generator-based transition matrices between observations | [Continuous-time model families](models.md#continuous-time-models) |
| Long dependent sequences | Treating randomly sampled frames as independent drops temporal factors. Use independent sequences or a stated windowing, buffering, truncation, or subsampling scheme | [Structured inference networks][dmm], [parameter-learning review][particle-parameters] |

Distinguish a continuously observed Kalman–Bucy model from continuous dynamics measured only at discrete times. Solver tolerance and discretization affect the numerical transition approximation; assumed process noise specifies part of the statistical model. An exact filter for a discretized approximation is not automatically exact inference for the original continuous-time process. [Continuous-time reference][sde].

### Parallel Bayesian filtering and smoothing

Associative formulations can parallelize forward/backward computations across a supplied sequence. For linear Gaussian models, this can preserve Kalman/RTS results while reducing parallel depth when sufficient compute is available. The algorithm's conditioning set and model assumptions stay the same. Reduced depth does not imply the same reduction in total operations, memory, or measured latency.

**Reference:** [Temporal Parallelization of Bayesian Smoothers][parallel-smoothing] — Simo Särkkä and Ángel F. García-Fernández, *IEEE Transactions on Automatic Control*, 2021; online 2020. Compare the [sequence-layer scan discussion](#parallel-scans-for-sequence-layers).

### Report computational assumptions

Describe sequence length, observation/state dimensions, regime count, particles or ensemble members, numerical precision, and whether results are batched, streamed, or parallelized. For sampling methods include effective sample size and runtime; for learned recognition include training cost and test-time latency. Distinguish a method's statistical approximation from its numerical implementation, and use the same causal information set when comparing online methods. See [implementation comparison guidance](software-and-implementations.md#choosing-and-comparing-implementations).

## Suggested Method Comparisons

These compact study designs connect methods to the repository's benchmarks. They are suggested comparisons, rather than claims that all listed algorithms optimize the same objective.

| Study | Methods to compare | Keep fixed / measure |
| --- | --- | --- |
| Small HMM or LGSSM | Exact dynamic programming; an approximate method; small-model enumeration when feasible | Known parameters and posterior target; compare marginals, moments, likelihood, and runtime |
| Nonlinear latent-state tracking | EKF, UKF/CKF, particle filter; EnKF when dimensionality motivates it | Dynamics, observation noise, information set, and resource budget; measure both state error and uncertainty |
| Learning an LGSSM | Direct marginal ML, EM, Bayesian parameter inference | Initial-state treatment, constraints, and data split; compare predictive fit and parameter uncertainty rather than equating point and posterior outputs |
| Switching dynamics | IMM, structured VI/EP, Rao–Blackwellized SMC or particle Gibbs as supported | Same model and regime count; state estimates, regime uncertainty, approximation sensitivity, and compute |
| Deep latent dynamics | Causal versus smoothing recognition, analytic versus particle-based objectives where feasible | Generative model, data, labels, and evaluation information; compare held-out predictions and observation-free rollouts |
| Efficient sequence processing | Recurrent, convolutional, or scan implementations where mathematically applicable | Architecture, trained weights, sequence lengths, precision, and hardware; numerical agreement and measured throughput/latency |

Start with [reference synthetic problems](datasets-and-benchmarks.md#reference-synthetic-problems), then use [system-identification tasks](datasets-and-benchmarks.md#system-identification-and-scientific-dynamics), [neural dynamics](datasets-and-benchmarks.md#neural-and-behavioral-dynamics), or [long-range sequence benchmarks](datasets-and-benchmarks.md#long-range-and-general-sequence-modeling) according to the scientific claim.

## Curation Notes

- **Organization:** entries describe method families, their targets, assumptions, and approximation boundaries. The groups overlap: message passing, automatic differentiation, sampling, and amortization can be combined.
- **References:** favor original papers, author manuscripts, and official documentation. Years refer to the cited publication where verified; preprints and later deposits are distinguished. Some publisher pages require institutional access; accompanying teaching resources provide additional entry points.
- **Scope:** this is a representative methods map, not an exhaustive bibliography or a performance ranking. Specialized duration models, robust losses, constrained inference, spatial data assimilation, and particular application pipelines require additional model-specific methods.
- **Section boundaries:** model structures belong in [Models](models.md), teaching sequences in [Learning Resources](learning-resources.md), package details in [Software and Implementations](software-and-implementations.md), and evaluation protocols in [Datasets and Benchmarks](datasets-and-benchmarks.md).
- **Adding an entry:** state the inferential or learning target, required information, model assumptions, approximation or optimization guarantee, representative primary source, and a useful implementation/example link when available.
- **Last curated:** 2026-12-02.

[rabiner]: https://doi.org/10.1109/5.18626
[kalman]: https://doi.org/10.1115/1.3662552
[rts]: https://doi.org/10.2514/3.3166
[square-root]: https://ntrs.nasa.gov/citations/19740044220
[bfs]: https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf
[iterated-smoother]: https://doi.org/10.1137/0804035
[ukf]: https://doi.org/10.1109/JPROC.2003.823141
[ckf]: https://ieeexplore.ieee.org/document/4982682/
[enkf]: https://doi.org/10.1007/s10236-003-0036-9
[imm]: https://doi.org/10.1109/9.1299
[bootstrap-pf]: https://doi.org/10.1049/ip-f-2.1993.0015
[apf]: https://doi.org/10.1080/01621459.1999.10474153
[smc-tutorial]: https://www.stats.ox.ac.uk/~doucet/doucet_johansen_tutorialPF2011.pdf
[resampling]: https://arxiv.org/abs/cs/0507025
[particle-smoothing]: https://doi.org/10.1214/10-AAP735
[rbpf]: https://www.cs.ubc.ca/~murphyk/papers/rbpf_uai00.pdf
[laplace]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3132892/
[weak-4dvar]: https://doi.org/10.1256/qj.05.224
[variational-switching]: https://www.cs.toronto.edu/~hinton/absps/switch.pdf
[ep]: https://www.cs.ru.nl/~tomh/techreports/heskes02expectation.pdf
[svae]: https://proceedings.neurips.cc/paper/2016/hash/7d6044e95a16761171b130dcb476a43e-Abstract.html
[dk-mle]: https://doi.org/10.1093/acprof:oso/9780199641178.003.0007
[dk-book]: https://academic.oup.com/book/16563
[em]: https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
[baum-welch]: https://doi.org/10.1214/aoms/1177697196
[lds-em]: https://doi.org/10.1111/j.1467-9892.1982.tb00349.x
[em-lds]: https://www.cs.toronto.edu/~hinton/absps/tr-96-2.pdf
[online-em]: https://arxiv.org/abs/0908.2359
[particle-saem]: https://doi.org/10.1109/ICASSP.2013.6638872
[particle-score]: https://doi.org/10.1093/biomet/asq062
[if2]: https://doi.org/10.1073/pnas.1410597112
[particle-parameters]: https://doi.org/10.1214/14-STS511
[ffbs]: https://doi.org/10.1111/j.1467-9892.1994.tb00184.x
[carter-kohn]: https://doi.org/10.1093/biomet/81.3.541
[stan-dlm]: https://mc-stan.org/docs/functions-reference/distributions_over_unbounded_vectors.html#gaussian-dynamic-linear-models
[stan-hmm]: https://mc-stan.org/docs/functions-reference/hidden-markov-models.html
[pmcmc]: https://doi.org/10.1111/j.1467-9868.2009.00736.x
[pgas]: https://jmlr.org/papers/v15/lindsten14a.html
[smc2]: https://arxiv.org/abs/1101.1528
[abc]: https://doi.org/10.1098/rsif.2008.0172
[emulator]: https://proceedings.mlr.press/v96/lueckmann19a.html
[abc-model-choice]: https://doi.org/10.1073/pnas.1102900108
[ljung]: https://www.control.isy.liu.se/books/sysid/
[n4sid]: https://doi.org/10.1016/0005-1098(94)90230-5
[spectral-hmm]: https://arxiv.org/abs/0811.4413
[dkf]: https://arxiv.org/abs/1511.05121
[dmm]: https://arxiv.org/abs/1609.09869
[fivo]: https://proceedings.neurips.cc/paper_files/paper/2017/hash/fa84632d742f2729dc32ce8cb5d49733-Abstract.html
[aesmc]: https://arxiv.org/abs/1705.10306
[dpf]: https://roboticsproceedings.org/rss14/p01.html
[differentiable-filters]: https://doi.org/10.1007/s10514-021-09990-9
[kalmannet]: https://arxiv.org/abs/2107.10043
[planet]: https://proceedings.mlr.press/v97/hafner19a.html
[dreamer]: https://arxiv.org/abs/1912.01603
[s4]: https://arxiv.org/abs/2111.00396
[s5]: https://arxiv.org/abs/2208.04933
[mamba]: https://arxiv.org/abs/2312.00752
[ssd]: https://proceedings.mlr.press/v235/dao24a.html
[lfo]: https://doi.org/10.1080/00949655.2020.1783262
[lfo-example]: https://mc-stan.org/loo/articles/loo2-lfo.html
[dirty-secrets]: https://doi.org/10.1038/srep26677
[redundancy]: https://doi.org/10.1002/bimj.201400239
[sbc]: https://arxiv.org/abs/1804.06788
[ppc]: https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html
[sde]: https://users.aalto.fi/~asolin/sde-book/sde-book.pdf
[parallel-smoothing]: https://arxiv.org/abs/1905.13002
[aevb]: https://arxiv.org/abs/1312.6114
[tbptt]: https://doi.org/10.1162/neco.1990.2.4.490


