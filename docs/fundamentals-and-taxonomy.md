# Fundamentals and Taxonomy

[Back to Awesome State Space Models](../README.md)

A conceptual map of state-space modeling: the shared language, the assumptions that distinguish model families, and the questions different methods answer. The scope includes probabilistic latent-state models, dynamical systems and control, and structured or selective neural sequence models.

Use this guide to read a model specification and place it in the field. Follow [Models](models.md) for research papers, [Inference and Learning](../README.md#inference-and-learning) for methods, [Learning Resources](learning-resources.md) for a study sequence, and [Software and Implementations](software-and-implementations.md) for tools.

## Contents

- [Start Here](#start-here)
- [Shared Language and Notation](#shared-language-and-notation)
- [Three Uses of State-Space Models](#three-uses-of-state-space-models)
- [Core Equations and Assumptions](#core-equations-and-assumptions)
- [Core Tasks](#core-tasks)
- [Taxonomy Axes](#taxonomy-axes)
- [Representative Model Map](#representative-model-map)
- [System Properties](#system-properties)
- [Continuous Time, Recurrence, and Convolution](#continuous-time-recurrence-and-convolution)
- [Connections and Common Confusions](#connections-and-common-confusions)
- [Foundational Reading](#foundational-reading)
- [Curation Notes](#curation-notes)

## Start Here

| Question | Read first | Continue with |
| --- | --- | --- |
| What is a state, and how is it different from an observation? | [Shared language](#shared-language-and-notation) | [A tracking example](#a-tracking-example) |
| Are HMMs, Kalman models, and Mamba all SSMs? | [Three uses](#three-uses-of-state-space-models) | [Representative model map](#representative-model-map) |
| How do I describe a model without mixing categories? | [Taxonomy axes](#taxonomy-axes) | [System properties](#system-properties) |
| What distinguishes filtering, smoothing, forecasting, and learning? | [Core tasks](#core-tasks) | [Learning paths](learning-resources.md#suggested-learning-paths) |
| How do continuous dynamics become sequence layers? | [Continuous time, recurrence, and convolution](#continuous-time-recurrence-and-convolution) | [Structured-SSM resources](learning-resources.md#s4-blog) |

## Shared Language and Notation

A **state** summarizes the information the specified model needs to evolve forward, given future inputs. It may describe physical quantities, an unobserved dynamical process, or a learned memory vector. Whether the state is measured, inferred, or computed is a separate question. See [Feedback Systems][feedback] and [Bayesian Filtering and Smoothing][bfs].

| Symbol or term | Meaning in this guide | Example |
| --- | --- | --- |
| $t$; $\tau$ | Discrete step; continuous time | Frame index; elapsed seconds |
| $x_t$ | System or latent state | Position and velocity; a latent neural trajectory |
| $y_t$ | Observation or output | A sensor reading; a sequence layer's output |
| $u_t$ | Known input, covariate, or chosen action | Applied force; a feature vector |
| $\theta$ | Model parameters, shared across a trajectory unless stated otherwise | Transition weights, emission weights, noise covariances |
| $w_t$, $v_t$ | Process noise; observation noise | Unmodeled acceleration; sensor error |
| $z_t$ | Discrete regime when a model also has a continuous state | Moving versus resting |
| $h_t$ | Deterministic recurrent memory when it helps distinguish roles | The recurrent component of an RSSM |
| $b_t$ | Belief: a distribution over possible states given available information | Filtered position and velocity uncertainty |
| $x_{a:b}$ | The sequence $(x_a,\ldots,x_b)$ | A complete latent trajectory |

The letters are conventions, not definitions. Some papers use $x$ for observations and $z$ for latent states. A network's “hidden state” need not be a stochastic latent variable, and a continuous state dimension $n$ is different from a discrete regime count $K$.

## Three Uses of State-Space Models

These are overlapping modeling traditions. The distinction below concerns what a model specifies and what users do with its state.

| Tradition | Typical specification | Role of the state | Typical questions |
| --- | --- | --- | --- |
| **Dynamical systems and control** | A state update or differential equation, an input, and an output map | Internal variables sufficient for the chosen dynamics; often physically motivated | How does the system respond? Is it stable, observable, or controllable? Which inputs achieve a goal? |
| **Probabilistic state-space modeling** | An initial distribution, transition distribution, and observation distribution | An often unobserved random process; inference represents uncertainty about it | What state generated the measurements? What happens next? Which parameters explain the data? |
| **Neural state-space sequence modeling** | A trainable state update and readout inside a neural architecture | Memory computed from the input sequence and learned weights | How should a sequence be represented or predicted efficiently? How can the state retain useful information? |

Sources: [Feedback Systems][feedback], [probabilistic modeling reference][pml], and the original [S4][s4] and [Mamba][mamba] papers.

A deterministic system can be embedded in a probabilistic model using point-mass transitions. Conversely, an S4 or Mamba layer does not acquire a latent-state posterior merely because its output is a probability distribution over tokens. **State-space representation, probabilistic semantics, and training objective are separate choices.** [PlaNet's RSSM][planet] combines deterministic memory and stochastic latent variables, illustrating how these traditions can meet.

## Core Equations and Assumptions

### A probabilistic state-space model

For fixed parameters $\theta$ and a known exogenous input sequence, a common discrete-time model is

$$
x_0 \sim p_\theta(x_0), \qquad
x_t \sim p_\theta(x_t\mid x_{t-1},u_{t-1}), \qquad
y_t \sim p_\theta(y_t\mid x_t), \quad t=1,\ldots,T.
$$

Here $u_{t-1}$ drives the transition into $x_t$. Its joint distribution factors as

$$
p_\theta(x_{0:T},y_{1:T}\mid u_{0:T-1})
= p_\theta(x_0)\prod_{t=1}^{T}
p_\theta(x_t\mid x_{t-1},u_{t-1})\,
p_\theta(y_t\mid x_t).
$$

The factorization makes two assumptions explicit: given the preceding state and relevant input, earlier states and observations provide no additional information about the next state; given its current state, an observation is independent of the other states and observations. These assumptions do **not** make the observed sequence itself first-order Markov. Higher-order dynamics can often be represented by augmenting the state with lags. Observation histories, direct input effects, correlated noise, or feedback policies require the corresponding dependencies to be specified. The displayed conditional factorization treats the inputs as externally supplied; feedback-generated actions belong in a model of the interaction. [Modeling reference][bfs] · [HMM example][hmm-notes].

```mermaid
flowchart LR
    X0["State x0"] --> X1["State x1"] --> X2["State x2"]
    X1 --> Y1["Observation y1"]
    X2 --> Y2["Observation y2"]
```

The diagram shows the latent chain and its emissions; fixed parameters and inputs are omitted. An arrow specifies a model dependency, not a claim that the latent variables are uniquely identifiable physical causes.

### State-update and observation functions

A common additive-noise realization is

$$
x_t=f_\theta(x_{t-1},u_{t-1})+w_t,
\qquad y_t=g_\theta(x_t)+v_t.
$$

Specify the initial law and noise laws to obtain a complete probabilistic model. Setting the noises to zero gives deterministic evolution conditional on the initial state, which may still be uncertain. General SSMs need not have additive noise: categorical transitions and count observations are naturally specified as probability kernels. [Examples and model constructions][bfs].

### Linear Gaussian specialization

One important case is

$$
\begin{aligned}
x_0&\sim\mathcal N(m_0,P_0),\\
x_t&=A x_{t-1}+B u_{t-1}+w_t, & w_t&\sim\mathcal N(0,Q),\\
y_t&=C x_t+v_t, & v_t&\sim\mathcal N(0,R).
\end{aligned}
$$

The standard formulation assumes the initial state and all process and observation noises are mutually independent, with noise independent across time. For $x_t\in\mathbb R^n$, $u_t\in\mathbb R^m$, and $y_t\in\mathbb R^p$, the matrices have dimensions $A:n\times n$, $B:n\times m$, $C:p\times n$, $Q:n\times n$, and $R:p\times p$. Bias terms, direct input-to-output effects, and known time-varying matrices can be added.

With known parameters and these assumptions, Kalman filtering and Gaussian smoothing compute exact state-posterior distributions through their means and covariances. “Linear” alone does not imply a Gaussian posterior; the initial and noise distributions matter. [LDS derivation][lds-notes].

### A tracking example

Let $x_t=(\text{position}_t,\text{velocity}_t)^\top$ and let a sensor measure position. A constant-velocity model at sampling interval $\Delta$ uses

$$
A=\begin{pmatrix}1&\Delta\\0&1\end{pmatrix},
\qquad C=\begin{pmatrix}1&0\end{pmatrix}.
$$

Process noise accounts for departures from constant velocity; observation noise accounts for sensor error. The state has two continuous coordinates, the observation has one, and time is sampled discretely. Velocity is not measured directly but affects later positions. This distinguishes a hidden quantity from an unobservable one. [Related input-output example][linear-io].

## Core Tasks

For this table, inputs are suppressed and $\theta$ is known except in parameter-learning rows. Forecasts with controlled dynamics additionally need future inputs or a policy.

| Task | Target or question | Tracking example |
| --- | --- | --- |
| **Simulation** | Generate states and observations from the specified model | Generate a synthetic trajectory and noisy sensor readings |
| **Filtering** | $p_\theta(x_t\mid y_{1:t})$ | Estimate present position and velocity using readings available now |
| **Prediction and forecasting** | $p_\theta(x_{t+h}\mid y_{1:t})$ or $p_\theta(y_{t+h}\mid y_{1:t})$, $h>0$ | Predict future motion or future sensor readings; the latter includes observation noise |
| **Smoothing** | $p_\theta(x_t\mid y_{1:T})$, $T>t$, or the joint trajectory posterior | Reconstruct an earlier movement using later readings |
| **Decoding** | A selected state trajectory, often joint MAP | Choose one most probable sequence of discrete motion regimes |
| **Likelihood evaluation** | $p_\theta(y_{1:T})$, integrating or summing out latent states | Score how well specified dynamics explain the readings |
| **Parameter learning / system identification** | Estimate $\theta$; for example maximize marginal likelihood or compute $p(\theta\mid y_{1:T})$ | Estimate noise levels, damping, or unknown response to input |
| **Model selection and validation** | Compare structures and predictive adequacy | Compare constant-velocity, acceleration, and switching models |
| **Control and planning** | Choose inputs to optimize an explicit objective under the model | Select forces that bring the object to a target |

[Filtering and smoothing reference][bfs] · [Discrete-state inference and decoding][hmm-notes] · [Control reference][feedback].

**Keep the model, target, and algorithm separate.** An LGSSM is a model; filtering is a task; the Kalman filter is an algorithm for that task under specified assumptions. EM is a learning procedure; maximum likelihood is one objective it can optimize. A marginal posterior mode at each time need not form the joint MAP trajectory. “Bayesian filtering” may hold $\theta$ fixed; Bayesian inference over parameters adds a further uncertainty layer. [Broader inference context][pml].

## Taxonomy Axes

Describe a model along several axes. These categories overlap and should not be forced into a single exclusive tree.

| Axis | Common choices | What to inspect |
| --- | --- | --- |
| **Time domain** | Discrete time; continuous time; continuous dynamics with discrete observations | An indexed transition, an ODE/SDE, or an event process; sampling intervals may vary |
| **State domain** | Finite or countable; continuous; mixed | The support of the state, independently of the support of the observations |
| **Transition and observation maps** | Linear/affine or nonlinear, separately for each map | Linear latent dynamics can coexist with nonlinear or non-Gaussian observations |
| **Randomness** | Deterministic transitions; stochastic transitions; stochastic observations; uncertain initial state | Where random variables enter, and which uncertainty the model represents |
| **Probability families** | Gaussian; categorical; Poisson; heavy-tailed; mixtures; other distributions | Both transition and emission distributions, including dependencies between noises |
| **Inputs and actions** | Autonomous; driven by covariates; controlled | Which variables are supplied, which are chosen, and whether a policy depends on observations |
| **Time and coefficient dependence** | Fixed matrices; explicitly time-varying parameters; input- or state-conditioned coefficients | Shared learned weights do not imply fixed effective matrices; input conditioning alone does not imply an explicitly time-dependent update rule |
| **State organization** | Flat; factorial; hierarchical; switching; multiple timescales | Coupling between components, levels, and regimes; these structures can coexist |
| **Parameterization** | Mechanistic; matrix-based; basis functions; kernels; neural networks | How transitions and observations are represented; “deep” does not specify a probability law |
| **Unknown quantities** | States only; parameters; state dimension or regime count; combinations | What is supplied, estimated, or assigned a prior |

This is an editorial synthesis of the [probabilistic][pml], [control][feedback], [continuous-time][sde], and [neural sequence][mamba] viewpoints.

### State type and time type are independent

| | Discrete time | Continuous time |
| --- | --- | --- |
| **Discrete state** | Finite-state Markov chain; HMM with observations | Continuous-time Markov jump process; hidden jump process with measurements |
| **Continuous state** | LGSSM; nonlinear state recurrence | ODE or SDE state dynamics |

A finite-state HMM may emit real-valued measurements. An SDE may be observed only once per second. A switching model may have both $z_t\in\{1,\ldots,K\}$ and $x_t\in\mathbb R^n$ at the same time. Here **$K$ counts regimes, $n$ counts continuous coordinates, and neither is the observation dimension or sequence length**. [HMM][hmm-notes] · [Switching models][slds-notes] · [Continuous-time models][sde].

## Representative Model Map

The rows are landmarks, not disjoint bins or a complete paper catalog. Model names can be used differently across communities; inspect the actual factorization and state update.

| Family or representation | Defining structure | Taxonomic lesson / reference |
| --- | --- | --- |
| **Finite-state HMM** | A finite latent Markov chain with state-conditioned emissions | Discrete states do not require discrete observations. [HMM notes][hmm-notes] |
| **LDS / LGSSM** | Linear state dynamics and readout; an LGSSM additionally specifies Gaussian initial and noise laws | “LDS” sometimes denotes a deterministic control system and sometimes a probabilistic model. [Linear systems][linear-io] · [LGSSM notes][lds-notes] |
| **Structural time-series models** | States organize components such as level, trend, seasonality, and regression | Many have a dynamic linear representation; general dynamic linear models need not use these named components. [Statistical reading path](learning-resources.md#durbin-koopman) |
| **Nonlinear or non-Gaussian SSM** | Nonlinear transitions/readouts or probability laws beyond the linear Gaussian case | Gaussian noise alone does not make nonlinear state posteriors Gaussian. [Modeling reference][bfs] |
| **SLDS / recurrent SLDS** | A discrete regime selects continuous dynamics; an rSLDS lets regime transitions depend on continuous state | A model can be switching and conditionally linear at once; marginalizing regimes is generally not one Gaussian model. [SLDS notes][slds-notes] |
| **Factorial / hierarchical constructions** | A classic factorial HMM has parallel latent chains with independent transitions and a shared emission; hierarchical models organize latent variables across levels | Factorial chains can become dependent in the posterior. These structures can combine with other model choices. [Factorial HMM paper][fhmm] · [Broader perspective][pml] |
| **Continuous-time latent model** | ODE, SDE, or jump-process evolution with an observation model | Continuous time does not determine whether states or transitions are stochastic. [Applied SDEs][sde] |
| **Deep probabilistic SSM / RSSM** | Neural parameterizations of latent dynamics and emissions; an RSSM can combine deterministic memory and stochastic states | Specify the generative model and approximate posterior separately. [PlaNet][planet] · [World-model papers](models.md#deep-probabilistic-models-and-world-models) |
| **Structured SSM sequence layer** | A constrained or efficiently represented state update; S4 uses a structured linear core and S5 a multi-input, multi-output formulation | “Structured” concerns parameterization/computation here; it is not synonymous with structural time series. [S4][s4] · [S5][s5] |
| **Selective SSM sequence layer** | Effective recurrence/readout coefficients depend on the current input | Mamba's selective core has different computational properties from a fixed LTI kernel. [Mamba][mamba] |

## System Properties

These properties answer different questions about a specified system. The linear tests below apply to **finite-dimensional linear time-invariant (LTI) systems** with known matrices; nonlinear, constrained, stochastic, and time-varying systems require their own definitions and conditions.

| Property | Question | Useful distinction |
| --- | --- | --- |
| **Observability** | Can outputs over time distinguish different initial states when the model and inputs are known? | A quantity can be unmeasured yet observable through its effect on later measurements |
| **Reachability / complete controllability** | Can unrestricted inputs move the system between arbitrary states? | Describes the input-to-state relation, rather than the state-to-output relation |
| **Stability** | How does the state respond to small perturbations or evolve without forcing? | Specify the notion: asymptotic, Lyapunov, input-output, and stochastic stability are different claims |
| **Minimal realization** | What is the smallest state dimension that realizes a given LTI input-output map with zero initial state? | A reachable and observable finite-dimensional LTI realization is minimal |
| **Identifiability** | Can distinct parameter values be distinguished by observable behavior under the specified experimental conditions? | State observability does not establish parameter uniqueness; local and global identifiability differ |
| **Stationarity** | Is the process distribution invariant under time shifts? | A time-homogeneous transition rule alone does not ensure a stationary initial distribution or process |

[Control foundations][feedback] · [Structural identifiability][identifiability] · [Stationary stochastic dynamics][sde].

For an $n$-dimensional LTI system, the reachability and observability matrices are shown below. For the observability test, take the state at the first measurement time as the initial state; the first measurement therefore includes its readout $Cx$.

$$
R_c=\begin{pmatrix}B&AB&\cdots&A^{n-1}B\end{pmatrix},
\qquad
O=\begin{pmatrix}C\\CA\\\vdots\\CA^{n-1}\end{pmatrix}.
$$

Full row rank $n$ of $R_c$ gives reachability; full column rank $n$ of $O$ gives observability. For the unforced dynamics, asymptotic stability requires every eigenvalue of a discrete-time matrix $A_d$ to have magnitude below one, or every eigenvalue of a continuous-time matrix $A_c$ to have negative real part. These strict tests do not classify all marginal-stability cases. [State feedback and output feedback chapters][feedback] · [Linear-system notes][linear-io].

In the tracking example, $O=\begin{pmatrix}1&0\\1&\Delta\end{pmatrix}$ has rank two when $\Delta\ne0$: position measurements can distinguish velocities. Noise still limits estimation precision.

**Latent coordinates need not be unique.** Under an invertible change $\tilde x=Sx$, an LTI realization transforms as $\tilde A=SAS^{-1}$, $\tilde B=SB$, and $\tilde C=CS^{-1}$. Transform the initial distribution and process noise consistently to preserve the probabilistic observation law. Thus fitting an unrestricted latent model does not by itself assign a unique scientific meaning to each coordinate. Identifiability constraints, experimental design, and domain assumptions matter. [Linear realizations][feedback] · [Identifiability concepts][identifiability].

## Continuous Time, Recurrence, and Convolution

### Continuous dynamics with sampled observations

An ODE specifies deterministic evolution conditional on its initial state and inputs. A diffusion SDE adds process noise, for example

$$
dx(\tau)=f_\theta(x(\tau),u(\tau),\tau)\,d\tau
+L_\theta(x(\tau),\tau)\,dW(\tau),
$$

where $W$ is a standard Wiener process. Measurements may still arrive at discrete, possibly irregular times $\tau_i$, with an observation model $p_\theta(y_i\mid x(\tau_i))$. This is a **continuous-discrete** modeling setup. An uncertain initial condition in an ODE does not turn its transition dynamics into an SDE. [Applied SDEs, Chapters 4, 6, and 10][sde].

### Discretization is a modeling and numerical choice

For $\dot x=A_cx+B_cu$ with input held constant on intervals of length $\Delta$, exact zero-order-hold discretization gives

$$
A_d=e^{A_c\Delta}, \qquad
B_d=\int_0^\Delta e^{A_cs}B_c\,ds,
\qquad x_{t+1}=A_dx_t+B_du_t.
$$

The integral expression remains valid when $A_c$ is singular. Euler and bilinear methods generally give different approximations. Discretizing a linear diffusion with constant $L$ also requires the process-noise covariance

$$
Q_d=\int_0^\Delta e^{A_cs}LL^\top e^{A_c^\top s}\,ds.
$$

Changing the sampling interval therefore affects both transitions and accumulated process noise. With irregular sampling, use the relevant interval for each transition. [Exact deterministic discretization][linear-io] · [Linear SDE discretization][sde].

### A fixed linear recurrence has a convolutional form

For neural sequence layers, it is convenient to index the input driving the current update as $u_t$; this is a one-step reindexing of the control convention above. Consider a deterministic LTI core

$$
h_t=A_dh_{t-1}+B_du_t,\qquad y_t=Ch_t+Du_t.
$$

Unrolling the recurrence gives, for $t\ge1$,

$$
y_t=CA_d^th_0+\sum_{j=1}^t CA_d^{t-j}B_du_j+Du_t.
$$

With $h_0=0$, the sum is a causal convolution with lag kernel $K_\ell=CA_d^\ell B_d$, plus direct feedthrough $Du_t$. A nonzero initial state contributes the additional term $CA_d^th_0$. The fixed kernel relies on fixed linear coefficients; the statement does not extend unchanged to an arbitrary nonlinear or input-conditioned recurrence. [S4, Section 2][s4] · [Authors' explanation](learning-resources.md#s4-blog).

### Structured, selective, and parallel computation

| Concept | What changes | What it does not imply |
| --- | --- | --- |
| **HiPPO memory construction** | Specifies online polynomial approximations of input history under a chosen weighting measure | Exact recovery of arbitrary history from finite memory. [Paper][hippo] |
| **S4-style structure** | Organizes the linear state matrix and kernel computation; the original S4 uses bilinear discretization | A general latent-state inference algorithm. [Paper][s4] |
| **S5-style layer** | Uses a multi-input, multi-output state-space formulation and efficient parallel scans | Input-dependent selection merely because a scan is used. [Paper][s5] |
| **Mamba-style selection** | Makes quantities such as $B_t$, $C_t$, and $\Delta_t$ depend on the input; $\Delta_t$ changes the effective discretized transition | One fixed, input-independent convolution kernel. [Paper][mamba] |

For fixed inputs, initial state, and weights, these sequence-layer recurrences are deterministic when stochastic network operations are disabled. Mamba's recurrence is affine in the previous state once the input-derived coefficients are fixed, while its overall input-output map is generally nonlinear. A neural architecture can also add projections, activations, gates, and normalization around its state-space core. **Recurrence, convolution, and associative scan describe computation; the full architecture and its probability model require separate descriptions.** [S5][s5] · [Mamba][mamba].

## Connections and Common Confusions

| Concepts | Relationship and boundary |
| --- | --- |
| **SSMs and time-series models** | State-space modeling is a representation; forecasting is a task. Lag augmentation puts finite-order autoregressive dynamics into a first-order state update. Not every useful state corresponds to a directly interpretable physical quantity. [Statistical perspective](learning-resources.md#durbin-koopman) |
| **HMM and SSM** | A finite-state HMM is one SSM family. Some probability literature uses “hidden Markov model” more broadly for a latent Markov process with general state support; check the author's convention. [HMM reference](learning-resources.md#cappe) |
| **Model and inference network** | A generative transition describes how states evolve; a recognition model $q_\phi$ approximates a posterior from data. The recognition model may use future observations even when the generative dynamics are forward in time. Its parameters $\phi$ need not be the model parameters $\theta$. [Probabilistic ML][pml] |
| **State and belief state** | A belief is a distribution over possible states given observations and actions. Even a two-state system has a continuous belief parameter in $[0,1]$. A learned memory vector is not automatically an exact sufficient belief. [POMDP reference][pomdp] |
| **SSMs, POMDPs, and world models** | A POMDP adds an action and reward-based decision problem to partially observed dynamics. An SSM may represent or learn those dynamics. A world-model agent also needs a planning or policy mechanism; the transition model alone is not the agent. [POMDP][pomdp] · [PlaNet][planet] |
| **SSMs and RNNs** | An RNN has a state-space interpretation in the broad sense. “SSM layer” in modern sequence modeling conventionally identifies more specific recurrent parameterizations, such as S4 or selective SSMs. [S4][s4] · [Mamba][mamba] |
| **SSMs and attention** | Specific state-space recurrences and forms of masked linear attention admit shared representations. This does not make every softmax-attention layer identical to an arbitrary fixed-width SSM. State-space duality supplies precise conditions. [SSD paper][ssd] |
| **Structured and structural** | “Structured SSM” in neural sequence modeling concerns state-space parameterization and computation. “Structural time series” concerns components such as trend and seasonality. The names do not define the same family. [S4][s4] · [Statistical reference](learning-resources.md#durbin-koopman) |
| **Deterministic and certain** | Deterministic dynamics can start from an uncertain state, use uncertain parameters, or be observed through noise. Conversely, a deterministic hidden vector can parameterize a stochastic output without maintaining a posterior over itself. [Probabilistic ML][pml] · [PlaNet][planet] |

## Foundational Reading

These are topic-specific entry points. The main [Learning Resources](learning-resources.md) collection holds the annotated educational catalog; this table indicates which parts support the concepts above.

| Purpose | Source | Focus |
| --- | --- | --- |
| Learn the probabilistic formulation and estimation tasks | Särkkä and Svensson, **Bayesian Filtering and Smoothing**, 2nd ed., 2023 — [catalog entry](learning-resources.md#bfs) | Chapters 1, 5, and 6 for models and filtering; Chapters 12 and 16 for smoothing and parameter estimation |
| Place SSMs among graphical and latent-variable models | Murphy, **Probabilistic Machine Learning: Advanced Topics**, 2023 — [catalog entry](learning-resources.md#pml-advanced) | State-space models and the related inference chapters |
| Learn state-space representation and system properties | Åström and Murray, **Feedback Systems**, 2nd ed. — [catalog entry](learning-resources.md#feedback) | System Modeling, Dynamic Behavior, State Feedback, and Output Feedback |
| Work through linear dynamics and discretization | **Stanford EE263** — [catalog entry](learning-resources.md#ee263), [input-output lecture][linear-io] | State response, matrix exponentials, reachability, observability, and sampled systems |
| Compare finite, continuous, and switching latent states | Linderman, **STATS 305C** — [catalog entry](learning-resources.md#stats305c) | [HMM][hmm-notes], [LDS][lds-notes], and [SLDS][slds-notes] chapters |
| Understand continuous-time stochastic states | Särkkä and Solin, **Applied Stochastic Differential Equations**, 2019 — [catalog entry](learning-resources.md#sde-book) | Linear SDEs, discretization, and continuous-discrete estimation |
| Connect recurrent state-space layers to sequence modeling | [HiPPO][hippo] (2020), [S4][s4] (ICLR 2022), [S5][s5] (ICLR 2023), [Mamba][mamba] (2023 preprint), [SSD][ssd] (ICML 2024) | Memory construction, structured recurrences, selection, and attention connections; use the [tutorial path](learning-resources.md#suggested-learning-paths) for a guided introduction |
| Connect belief, learned dynamics, and decisions | Kaelbling, Littman, and Cassandra, **Planning and acting in partially observable stochastic domains** (1998) — [paper][pomdp]; [PlaNet](models.md#planet) (ICML 2019) | Environment state versus belief, action-conditioned latent models, and planning |

## Curation Notes

- Use this page for definitions, relationships, and reusable classification axes. Put full model-paper entries in [Models](models.md), algorithm treatments in [Inference and Learning](../README.md#inference-and-learning), educational resources in [Learning Resources](learning-resources.md), and package capabilities in [Software and Implementations](software-and-implementations.md).
- Describe state support, time domain, transition law, observation law, input dependence, and structural assumptions before attaching a family label. Keep model choice separate from inference target, learning objective, and numerical implementation.
- State the conditions behind equivalences and tractability claims: linearity, time invariance, initialization, noise laws, or a specified approximation. Distinguish a component from the complete model or agent.
- Prefer primary papers and author, university, or publisher sources. Links to a source here support a concept; they do not create a second full catalog entry.

*Concepts and source links reviewed: 2026-12-02. This is a curated orientation guide; the sources provide derivations and the conditions needed for more specialized cases.*

[bfs]: https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf
[pml]: https://probml.github.io/pml-book/book2.html
[feedback]: https://fbsbook.org/
[linear-io]: https://ee263.stanford.edu/lectures/linsys.pdf
[hmm-notes]: https://slinderman.github.io/stats305c/hmms/
[lds-notes]: https://slinderman.github.io/stats305c/lds/
[slds-notes]: https://slinderman.github.io/stats305c/slds/
[sde]: https://users.aalto.fi/~asolin/sde-book/sde-book.pdf
[identifiability]: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005153
[fhmm]: https://papers.neurips.cc/paper/1144-factorial-hidden-markov-models.pdf
[hippo]: https://arxiv.org/abs/2008.07669
[s4]: https://arxiv.org/abs/2111.00396
[s5]: https://arxiv.org/abs/2208.04933
[mamba]: https://arxiv.org/abs/2312.00752
[ssd]: https://arxiv.org/abs/2405.21060
[planet]: https://proceedings.mlr.press/v97/hafner19a.html
[pomdp]: https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf

