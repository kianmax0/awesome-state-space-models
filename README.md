# Awesome State Space Models

A curated guide to learning state-space models across statistics, control, neuroscience, and machine learning.

## Learning Resources

Textbooks, courses, tutorials, and worked implementations, organized to help you move from the foundations to a research topic. The emphasis is on resources that explain models and methods, with a small set of foundational papers paired with code or presentations.

**Scope.** The term *state-space model* appears in several connected traditions:

| Perspective | What to learn | Typical examples |
| --- | --- | --- |
| Probabilistic latent-variable modeling | Transition and observation distributions; state inference; parameter learning; uncertainty | Hidden Markov models (HMMs), linear Gaussian SSMs / linear dynamical systems (LDS), switching LDS, deep Markov models, recurrent state-space models (RSSMs) |
| Dynamical systems and control | State representations; stability; controllability; observability; identification and feedback | Linear and nonlinear input-output systems, continuous-time models, stochastic differential equations |
| Neural sequence modeling | State-space recurrences as trainable sequence layers; discretization; convolution; parallel scans; input-dependent selection | HiPPO, S4, S5, Mamba |

These perspectives overlap. A structured or selective SSM layer does not, by itself, specify a probabilistic observation model or a posterior-inference algorithm; it can be used inside a larger probabilistic model. For the connection, compare [probabilistic SSMs][pml-advanced], [control-oriented models][feedback], and [S4's sequence-layer construction][annotated-s4].

### Contents

- [Start Here](#start-here)
- [Suggested Learning Paths](#suggested-learning-paths)
- [Prerequisites](#prerequisites)
- [Core Textbooks](#core-textbooks)
- [Control, System Identification, and Continuous Time](#control-system-identification-and-continuous-time)
- [Courses and Lecture Notes](#courses-and-lecture-notes)
- [Foundational Tutorials: Inference and Learning](#foundational-tutorials-inference-and-learning)
- [Hands-on Notebooks](#hands-on-notebooks)
- [Deep Probabilistic Models and World Models](#deep-probabilistic-models-and-world-models)
- [Structured and Selective SSMs](#structured-and-selective-ssms)
- [Curation Notes](#curation-notes)

### Start Here

Choose one entry point that matches your goal; the rest of the list is a reference, not a prerequisite checklist.

| Your goal | Recommended first resource | What to do next |
| --- | --- | --- |
| Build intuition with Python | [Kalman and Bayesian Filters in Python][labbe] | Work through a scalar filter, then the multivariate and nonlinear examples. |
| Learn the probabilistic foundations systematically | [Bayesian Filtering and Smoothing, 2nd ed.][bfs] | Pair the derivations with [Dynamax's learning example][dynamax-learning]. |
| Follow a coherent university course | [Stanford STATS 305C][stats305c] | Read the HMM, LDS, and switching-LDS chapters alongside the inference material. |
| Analyze neural or behavioral dynamics | [Machine Learning Methods for Neural Data Analysis][ml4nd] | Progress from an HMM / LDS to the [SLDS][ssm-slds] and [rSLDS][ssm-rslds] notebooks. |
| Learn neural latent dynamics and world models | [Dynamical VAE tutorial][dvae] | Implement a [Deep Markov Model][pyro-dmm], then study [PlaNet][planet]. |
| Understand S4 and Mamba | [Hazy Research's S4 series][s4-blog] | Work through [The Annotated S4][annotated-s4], then the [Mamba paper][mamba]. |
| Understand states, inputs, and control | [Feedback Systems][feedback] | Use [Boyd's EE263 archive][ee263] for linear algebra and dynamical-system exercises. |

**Keep three tasks distinct:** *filtering* estimates a current state from observations available so far; *smoothing* uses a longer observation sequence to estimate earlier states; *parameter learning* estimates the transition and observation model, by methods such as maximum likelihood, EM, gradient optimization, or Bayesian parameter inference. [Särkkä and Svensson][bfs] and [Murphy][pml-advanced] develop these connections.

**Reading labels.** `Introductory` assumes basic calculus, linear algebra, and probability. `Intermediate` assumes familiarity with Gaussian distributions and basic statistical inference. `Advanced` assumes relevant background such as Bayesian computation, variational inference, control theory, or neural sequence models. Levels and learning paths are editorial recommendations. Access labels distinguish free reading material from commercial books; a free companion site does not imply a free textbook.

### Suggested Learning Paths

| Track | Suggested order | A useful completion exercise |
| --- | --- | --- |
| State estimation | [Labbe][labbe] → [Bayesian Filtering and Smoothing][bfs] → [Aalto course][aalto-filtering] → [nonlinear pendulum notebook][dynamax-pendulum] | Compare filtering and smoothing, then examine what changes when the dynamics become nonlinear. |
| Statistical time series and forecasting | [Forecasting: Principles and Practice][fpp3] → [Durbin and Koopman][durbin-koopman] → [statsmodels custom SSMs][statsmodels-custom] | Fit a trend-plus-seasonality model and evaluate forecasts with time-ordered validation. |
| Neural and behavioral dynamics | [Neuromatch linear systems][nma-linear] → [STATS 305C][stats305c] → [neural-data course][ml4nd] → [LDS][ssm-lds] → [SLDS][ssm-slds] → [rSLDS][ssm-rslds] | Fit simulated data with known regimes, inspect recovered trajectories, and compare model complexity and held-out prediction. |
| Inference and learning research | [Murphy][pml-advanced] → [Ghahramani and Hinton][em-lds] → [Doucet and Johansen][smc-tutorial] → [Chopin and Papaspiliopoulos][smc-book] → [Dynamax HMC][dynamax-hmc] | Compare a point estimate of parameters with a parameter posterior, and distinguish both from uncertainty about the latent trajectory. |
| Deep latent dynamics and agents | [Pyro DMM][pyro-dmm] + [DVAE tutorial][dvae] → [World Models][world-models] → [PlaNet][planet] → [Dreamer][dreamer] | Identify each model's transition, observation model, inference network, training objective, and action-selection mechanism. |
| Structured and selective sequence models | [EE263][ee263] as needed → [HiPPO explainer][hippo] → [S4 series][s4-blog] → [Annotated S4][annotated-s4] → [S5][s5] → [Mamba][mamba] | Implement a small linear SSM in recurrent and convolutional forms; explain why input-dependent selection changes the computation. |
| Control and system identification | [Feedback Systems][feedback] → [EE263][ee263] → [Ljung][ljung] → [Applied SDEs][sde-book] | Identify a simple system from input-output data, check observability, and compare continuous-time and discretized simulations. |

### Prerequisites

- **[Mathematics for Machine Learning][mml]** — Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong, 2020. `Book · Introductory · Free PDF`. Refresh linear algebra, matrix decompositions, vector calculus, probability, and optimization. Chapters 2, 4, 6, and 7 are particularly useful preparation; the Gaussian-mixture material introduces latent variables and EM.

- **[Statistics 110: Probability][stat110]** — Joe Blitzstein, Harvard University. `Course, videos, and textbook · Introductory · Free`. Develop conditioning, Bayes' rule, random variables, and expectation. The official course links the free online second edition of *Introduction to Probability* by Joseph K. Blitzstein and Jessica Hwang, plus practice problems and solutions.

### Core Textbooks

- **[Bayesian Filtering and Smoothing, Second Edition][bfs]** — Simo Särkkä and Lennart Svensson, 2023. `Book · Intermediate · Free author PDF for personal use`. A central reference for recursive Bayesian estimation, Kalman filtering and smoothing, nonlinear Gaussian approximations, particle methods, and parameter estimation. A good main text when you want the algorithms derived within one framework. [Companion code][bfs-code].

- **[Probabilistic Machine Learning: Advanced Topics][pml-advanced]** — Kevin P. Murphy, 2023. `Book · Intermediate–Advanced · Free author draft`. Places SSMs within graphical models, latent-variable modeling, variational inference, and Monte Carlo methods. Use the state-space-model chapter together with the relevant inference chapters to connect HMMs, LDS, switching models, and neural latent dynamics.

- **[Time Series Analysis by State Space Methods, Second Edition][durbin-koopman]** — James Durbin and Siem Jan Koopman, 2012. `Book · Intermediate–Advanced · Purchase or institutional access`. A statistical treatment of filtering, smoothing, likelihood-based inference, structural time series, and extensions beyond Gaussian observations. Particularly useful for forecasting, missing observations, and learning model parameters from observed series.

- **[Inference in Hidden Markov Models][cappe]** — Olivier Cappé, Eric Moulines, and Tobias Rydén, 2005. `Book · Advanced · Purchase or institutional access`. A rigorous treatment of inference and estimation in hidden-state models, including likelihood methods, EM, simulation-based approaches, and theoretical properties. Read after an introductory HMM tutorial when you need a research reference.

- **[An Introduction to Sequential Monte Carlo][smc-book]** — Nicolas Chopin and Omiros Papaspiliopoulos, 2020. `Book · Advanced · Purchase or institutional access; free Python companion`. Develops importance sampling, resampling, particle filtering and smoothing, and methods for parameter inference. The companion `particles` material helps connect the mathematical construction to experiments. [Python documentation][particles].

- **[Forecasting: Principles and Practice, Third Edition][fpp3]** — Rob J. Hyndman and George Athanasopoulos, 2021. `Online book with R examples · Introductory–Intermediate · Free`. An accessible applied route into forecasting, exponential smoothing, and ARIMA. Focus on the innovations state-space view of exponential smoothing; use this for forecasting context alongside a more general SSM text.

- **[Dynamic Linear Models with R][dlm-r]** — Giovanni Petris, Sonia Petrone, and Patrizia Campagnoli, 2009. `Book with R examples · Introductory–Intermediate · Purchase or institutional access`. A practical introduction to Bayesian dynamic linear models, from model specification through filtering, smoothing, parameter estimation, and forecasting. Worked examples provide an accessible entry into the Bayesian time-series tradition.

### Control, System Identification, and Continuous Time

- **[Feedback Systems: An Introduction for Scientists and Engineers, Second Edition][feedback]** — Karl J. Åström and Richard M. Murray. `Book · Introductory–Intermediate · Free author PDF`. Learn state-space modeling, stability, reachability, observability, state feedback, and estimation in a control setting. Useful for understanding what a state representation means and how it connects observations to inputs and decisions.

- **[System Identification: Theory for the User, Second Edition][ljung]** — Lennart Ljung, 1999. `Book · Advanced · Commercial textbook; free companion material`. Covers learning dynamical models from input-output data, including model structures, parameter estimation, experimental design, and model validation. The official companion site provides supporting material and errata.

- **[Applied Stochastic Differential Equations][sde-book]** — Simo Särkkä and Arno Solin, 2019. `Book · Intermediate–Advanced · Free author PDF for personal use`. Connects stochastic continuous-time dynamics, numerical simulation, discretization, continuous-discrete inference, and parameter estimation. Also develops links between Gaussian processes and state-space representations. [MATLAB/Octave examples][sde-code].

### Courses and Lecture Notes

- **[STATS 305C: Applied Statistics][stats305c]** — Scott Linderman, Stanford University, Spring 2026. `Online course reader and exercises · Intermediate–Advanced · Free public material`. A coherent progression through latent-variable models, EM, Bayesian inference, and sequence models. Start with the [HMM][stats305c-hmm], [LDS][stats305c-lds], and [SLDS][stats305c-slds] chapters; the course also connects to recurrent networks and deep SSMs.

- **[Bayesian Estimation of Time-Varying Systems: Discrete-Time Systems][aalto-filtering]** — Simo Särkkä, Aalto University, 2012 archive. `Course booklet, slides, and exercises · Intermediate · Free`. Work through recursive Bayesian estimation, Kalman, extended and unscented filters, Gaussian quadrature, particle methods, and smoothing. A focused derivation-and-exercise companion to *Bayesian Filtering and Smoothing*.

- **[EE263: Introduction to Linear Dynamical Systems][ee263]** — Stephen Boyd, Stanford University, 2008 archive. `Lecture videos, slides, and exercises · Introductory–Intermediate · Free`. Develops the linear algebra behind matrix exponentials, stability, input-output systems, controllability, and observability. The archive preserves the course corresponding to Boyd's recorded lectures.

- **[Machine Learning Methods for Neural Data Analysis][ml4nd]** — Scott Linderman. `Online textbook and coding labs · Intermediate–Advanced · Free; in development`. An application-led route to neural and behavioral latent-variable models. Relevant labs cover an autoregressive HMM for mouse behavior and a sequential VAE with an LFADS-style construction for spike trains; useful after basic HMM/LDS inference.

### Foundational Tutorials: Inference and Learning

- **[Kalman and Bayesian Filters in Python][labbe]** — Roger R. Labbe Jr. `Interactive book and Python notebooks · Introductory–Intermediate · Free`. Builds intuition through executable examples, from discrete Bayes and scalar Gaussian estimation to multivariate Kalman filters, EKF, UKF, particle filters, and smoothing. Start here if you learn best by changing code and observing the consequences.

- **[A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition][rabiner]** — Lawrence R. Rabiner, 1989. `Tutorial article · Intermediate · Free author-hosted PDF`. The classic introduction to HMM likelihood evaluation, state-sequence decoding, and parameter estimation. Learn how forward-backward inference, Viterbi decoding, and Baum–Welch training answer different questions.

- **[Parameter Estimation for Linear Dynamical Systems][em-lds]** — Zoubin Ghahramani and Geoffrey E. Hinton, 1996. `Short technical tutorial · Intermediate · Free author PDF`. Derives EM learning for a linear Gaussian dynamical system using smoothed posterior moments. A compact bridge from running a Kalman filter with known parameters to estimating transition, observation, and noise parameters from data.

- **[A Tutorial on Particle Filtering and Smoothing: Fifteen Years Later][smc-tutorial]** — Arnaud Doucet and Adam M. Johansen, 2011. `Tutorial chapter · Intermediate–Advanced · Free author PDF`. Explains sequential importance sampling, resampling, particle filtering, and smoothing, including practical design choices and limitations. Read after basic Bayesian filtering, then use the SMC textbook and Python companion for greater depth.

- **[Elements of Sequential Monte Carlo][smc-elements]** — Christian A. Naesseth, Fredrik Lindsten, and Thomas B. Schön, 2019; revised author manuscript available. `Tutorial monograph · Intermediate–Advanced · Free`. Develops SMC fundamentals, proposal and target design, practical issues, and theoretical results. A useful bridge to variational inference, amortized proposals, and probabilistic programming.

- **[On Particle Methods for Parameter Estimation in State-Space Models][particle-learning]** — Nikolas Kantas, Arnaud Doucet, Sumeetpal S. Singh, Jan Maciejowski, and Nicolas Chopin, 2015. `Tutorial review · Advanced · Free author manuscript`. Reviews particle-based methods for learning static model parameters in nonlinear, non-Gaussian SSMs. Read after basic particle filtering to understand why state estimation and parameter estimation require different algorithmic treatment.

### Hands-on Notebooks

These are learning exercises and worked examples. Use each project's installation instructions and accompanying environment when running its code.

#### Introductory Dynamics

- **[Linear dynamical systems — Neuromatch Academy][nma-linear]** — Bing Wen Brunton and Alice Schwarze. `Python tutorial · Introductory · Free`. Simulate and visualize deterministic linear dynamics in one and two dimensions. A short preparation exercise before adding latent states, noisy observations, or switching regimes.

- **[The Kalman Filter — Neuromatch Academy][nma-kalman]** — Itzel Olivos Castillo and Xaq Pitkow. `Python tutorial · Introductory · Free`. A visual one-dimensional tracking example for estimating a continuous hidden state from noisy measurements. The surrounding [Hidden Dynamics module][nma-hidden] also covers HMMs and learning.

#### Parameter Learning and Nonlinear Inference

- **[MAP parameter estimation for an LG-SSM using EM and SGD — Dynamax][dynamax-learning]** — Dynamax contributors. `JAX notebook · Intermediate · Free`. Compare EM with gradient-based optimization, then infer latent trajectories using the fitted model. A useful exercise in separating model-parameter estimation from state inference.

- **[Bayesian parameter estimation for an LG-SSM using HMC — Dynamax][dynamax-hmc]** — Dynamax contributors. `JAX/BlackJAX notebook · Advanced · Free`. Marginalize the latent trajectory with Kalman filtering and sample model parameters using Hamiltonian Monte Carlo. Follow the effect of parameter uncertainty into forecasts.

- **[Tracking a 1d pendulum using Extended / Unscented Kalman filter/smoother — Dynamax][dynamax-pendulum]** — Dynamax contributors. `JAX notebook · Intermediate · Free`. Discretize a noisy physical system and compare extended and unscented filtering and smoothing. Makes nonlinear transitions, process noise, and observation noise concrete in one example.

- **[Custom statespace models — statsmodels][statsmodels-custom]** — statsmodels contributors. `Python notebook · Intermediate · Free`. Build custom linear Gaussian models using `MLEModel`, including time-varying regression coefficients and multivariate observations. Pair with the [state-space overview][statsmodels-overview] to understand matrix conventions, parameter estimation, and forecasting.

#### LDS, Switching Models, and Neuroscience

- **[Simple Linear Dynamical System Demo — ssm][ssm-lds]** — Linderman Lab and contributors. `Python/Autograd notebook · Intermediate · Free`. Simulate an LDS, fit its parameters, recover latent trajectories, and smooth observations. The extension to Poisson observations connects the exercise to neural count data.

- **[Switching Linear Dynamical System Demo — ssm][ssm-slds]** — Linderman Lab and contributors. `Python/Autograd notebook · Advanced · Free`. Combine a discrete switching process with continuous latent dynamics and inspect the fitted regimes and trajectories. Introduces approximate inference and learning approaches, including variational methods and Laplace EM.

- **[Recurrent SLDS — ssm][ssm-rslds]** — Linderman Lab and contributors. `Python/Autograd notebook · Advanced · Free`. Extend an SLDS so that regime transitions depend on the continuous latent state. Study how local linear dynamics and state-dependent switching describe globally nonlinear behavior; read after the ordinary SLDS notebook.

### Deep Probabilistic Models and World Models

- **[Deep Markov Model — Pyro][pyro-dmm]** — Pyro contributors. `PyTorch/Pyro tutorial · Intermediate–Advanced · Free`. Construct neural transition and emission distributions, a structured variational guide, and a training loop for sequential music data. A detailed introduction to the distinction between a generative dynamics model and the network used to approximate its posterior.

- **[Deep generative modeling of sequential data with dynamical variational autoencoders][dvae]** — Simon Leglaive, Xavier Alameda-Pineda, and Laurent Girin, ICASSP 2021. `Video tutorial, slides, review, and PyTorch code · Intermediate–Advanced · Free materials`. A unified treatment of sequential VAEs and deep latent dynamics, including DMM, VRNN, SRNN, and KVAE. The linked comprehensive review helps compare assumptions and inference structures across models.

- **[World Models][world-models]** — David Ha and Jürgen Schmidhuber, 2018. `Interactive research article and demonstrations · Intermediate · Free`. An intuitive introduction to compressed visual representations, stochastic latent dynamics, and controllers trained inside learned environments. Its VAE and mixture-density RNN provide useful background for later RSSM-based agents.

- **[Learning Latent Dynamics for Planning from Pixels — PlaNet][planet]** — Danijar Hafner et al., ICML 2019. `Foundational paper, talk, and code · Advanced · Free`. Study a recurrent state-space model combining deterministic and stochastic latent components, learned from images and used for planning. Read the model and inference construction before the planning and latent-overshooting extensions.

- **[Dream to Control: Learning Behaviors by Latent Imagination — Dreamer][dreamer]** — Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi, ICLR 2020. `Foundational paper, videos, and code · Advanced · Free`. Learn how a latent world model can support policy and value learning from imagined trajectories. Read after PlaNet to compare planning with behavior learning through the model.

### Structured and Selective SSMs

This route focuses on trainable neural sequence layers. For probabilistic deep latent-state inference, use the [previous section](#deep-probabilistic-models-and-world-models).

- **[HiPPO: Recurrent Memory with Optimal Polynomial Projections][hippo]** — Albert Gu, Tri Dao, Stefano Ermon, Atri Rudra, and Chris Ré, 2020. `Author explainer · Intermediate–Advanced · Free`. Understand recurrent memory as online approximation of a signal's history by polynomial coefficients. Explains how this problem leads to linear dynamics and provides background for S4 initialization.

- **[Structured State Spaces for Sequence Modeling (S4)][s4-blog]** — Hazy Research, 2022. `Author blog series · Introductory–Intermediate · Free`. An accessible motivation for state-space sequence modeling and long-range dependencies. Continue to [the continuous-time, recurrent, and convolutional views][s4-views] to understand different ways of computing the same linear system.

- **[Simplifying S4][s4-simple]** — Chris Ré, Dan Fu, Karan Goel, and Khaled Saab, 2022. `Mathematical tutorial · Intermediate · Free`. A signal-processing route through diagonal systems, discretization, convolution, and initialization. Useful as an alternative exposition before studying the full structured linear algebra of S4.

- **[The Annotated S4][annotated-s4]** — Sasha Rush and Sidd Karamcheti, 2022. `Literate JAX/Flax implementation · Intermediate–Advanced · Free`. Work from recurrent and convolutional representations through HiPPO and diagonal-plus-low-rank structure to complete sequence models. A detailed code-and-equations companion to the original S4 paper.

- **[Simplified State Space Layers for Sequence Modeling — S5][s5]** — Jimmy T. H. Smith, Andrew Warrington, and Scott W. Linderman, ICLR 2023. `Foundational paper and JAX implementation · Advanced · Free`. Compare S4's bank of single-input, single-output systems with a multi-input, multi-output state-space layer and its parallel-scan implementation. [Official code][s5-code].

- **[Mamba: Linear-Time Sequence Modeling with Selective State Spaces][mamba]** — Albert Gu and Tri Dao, 2023 preprint. `Foundational paper and implementation · Advanced · Free`. Learn why input-dependent selection changes the state-space computation and motivates a hardware-aware recurrent scan. Focus on the selective mechanism and architecture after understanding the time-invariant S4 case. [Official code][mamba-code].

- **[Mamba: The Hard Way][mamba-hard]** — Sasha Rush. `Literate Triton/PyTorch GPU implementation · Advanced · Free to read`. Build the scan computation from simple cumulative operations toward forward and backward kernels. This is a focused implementation tutorial for the scan underlying selective SSMs; familiarity with GPU programming is helpful.

### Curation Notes

- Prefer author, university, publisher, or official project links. Link to the authorized source of a book rather than a mirror.
- Include a resource when it offers substantial explanations, exercises, or a useful worked implementation. Foundational papers belong here when they provide a deliberate next step in a learning path.
- Describe the resource's scope, prerequisites, format, and access accurately. Distinguish free full text, free supporting material, and commercial books.
- Keep one annotated entry per resource; learning paths may refer back to it. Suggestions should explain what the resource teaches and where it fits.

*Links and resource descriptions last reviewed: 2026-12-02. This review covers the reading material and published examples; it does not certify execution of every notebook in a current environment.*

[mml]: https://mml-book.com/
[stat110]: https://stat110.hsites.harvard.edu/
[bfs]: https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf
[bfs-code]: https://github.com/EEA-sensors/Bayesian-Filtering-and-Smoothing
[pml-advanced]: https://probml.github.io/pml-book/book2.html
[durbin-koopman]: https://academic.oup.com/book/16563
[cappe]: https://www.di.ens.fr/~cappe/Publications/Ihmm/
[smc-book]: https://link.springer.com/book/10.1007/978-3-030-47845-2
[particles]: https://particles-sequential-monte-carlo-in-python.readthedocs.io/en/latest/
[fpp3]: https://otexts.com/fpp3/
[dlm-r]: https://link.springer.com/book/10.1007/b135794
[feedback]: https://fbsbook.org/
[ljung]: https://www.control.isy.liu.se/books/sysid/
[sde-book]: https://users.aalto.fi/~asolin/sde-book/sde-book.pdf
[sde-code]: https://github.com/AaltoML/SDE
[stats305c]: https://slinderman.github.io/stats305c/
[stats305c-hmm]: https://slinderman.github.io/stats305c/hmms/
[stats305c-lds]: https://slinderman.github.io/stats305c/lds/
[stats305c-slds]: https://slinderman.github.io/stats305c/slds/
[aalto-filtering]: https://users.aalto.fi/~ssarkka/course_k2012/
[ee263]: https://ee263.stanford.edu/archive/
[ml4nd]: https://slinderman.github.io/ml4nd/
[labbe]: https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python
[rabiner]: https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/tutorial%20on%20hmm%20and%20applications.pdf
[em-lds]: https://www.cs.toronto.edu/~hinton/absps/tr-96-2.pdf
[smc-tutorial]: https://www.stats.ox.ac.uk/~doucet/doucet_johansen_tutorialPF2011.pdf
[smc-elements]: https://arxiv.org/abs/1903.04797
[particle-learning]: https://arxiv.org/abs/1412.8695
[nma-linear]: https://compneuro.neuromatch.io/tutorials/W2D3_LinearSystems/student/W2D3_Tutorial1.html
[nma-kalman]: https://compneuro.neuromatch.io/tutorials/W3D3_HiddenDynamics/student/W3D3_Tutorial3.html
[nma-hidden]: https://compneuro.neuromatch.io/tutorials/W3D3_HiddenDynamics/student/W3D3_Intro.html
[dynamax-learning]: https://probml.github.io/dynamax/notebooks/linear_gaussian_ssm/lgssm_learning.html
[dynamax-hmc]: https://probml.github.io/dynamax/notebooks/linear_gaussian_ssm/lgssm_hmc.html
[dynamax-pendulum]: https://probml.github.io/dynamax/notebooks/nonlinear_gaussian_ssm/ekf_ukf_pendulum.html
[statsmodels-custom]: https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_custom_models.html
[statsmodels-overview]: https://www.statsmodels.org/stable/statespace.html
[ssm-lds]: https://lindermanlab.github.io/ssm-docs/notebooks/1b-Simple-Linear-Dynamical-System.html
[ssm-slds]: https://lindermanlab.github.io/ssm-docs/notebooks/3-Switching-Linear-Dynamical-System.html
[ssm-rslds]: https://lindermanlab.github.io/ssm-docs/notebooks/4-Recurrent-SLDS.html
[pyro-dmm]: https://pyro.ai/examples/dmm.html
[dvae]: https://dynamicalvae.github.io/
[world-models]: https://worldmodels.github.io/
[planet]: https://danijar.com/project/planet/
[dreamer]: https://danijar.com/project/dreamer/
[hippo]: https://hazyresearch.stanford.edu/blog/2020-12-05-hippo
[s4-blog]: https://hazyresearch.stanford.edu/blog/2022-01-14-s4-1
[s4-views]: https://hazyresearch.stanford.edu/blog/2022-01-14-s4-3
[s4-simple]: https://hazyresearch.stanford.edu/blog/2022-06-11-simplifying-s4
[annotated-s4]: https://srush.github.io/annotated-s4/
[s5]: https://arxiv.org/abs/2208.04933
[s5-code]: https://github.com/lindermanlab/S5
[mamba]: https://arxiv.org/abs/2312.00752
[mamba-code]: https://github.com/state-spaces/mamba
[mamba-hard]: https://srush.github.io/annotated-mamba/hard.html
