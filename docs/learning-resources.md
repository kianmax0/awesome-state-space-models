# Learning Resources

[Back to Awesome State Space Models](../README.md)

Textbooks, courses, explanatory tutorials, and worked examples for learning state-space models. The catalog is organized by resource format; topic labels describe what each resource covers.

Each resource has one full entry. The entry points and learning paths link to those entries, including relevant papers in [Models](models.md).

## Contents

- [Start Here](#start-here)
- [Books and Textbooks](#books-and-textbooks)
- [Courses and Lecture Notes](#courses-and-lecture-notes)
- [Tutorials and Explainers](#tutorials-and-explainers)
- [Hands-on Tutorials and Notebooks](#hands-on-tutorials-and-notebooks)
- [Suggested Learning Paths](#suggested-learning-paths)

## Start Here

Choose an entry point that matches your goal.

| Goal | Start with | Then try |
| --- | --- | --- |
| Build intuition with Python | [Kalman and Bayesian Filters in Python](#labbe) | [Neuromatch's Kalman filter tutorial](#nma-kalman) |
| Learn probabilistic SSMs systematically | [Bayesian Filtering and Smoothing](#bfs) | [Dynamax's parameter-learning notebook](#dynamax-learning) |
| Understand states, inputs, and control | [Feedback Systems](#feedback) | [Boyd's EE263 archive](#ee263) |
| Analyze neural or behavioral dynamics | [Machine Learning Methods for Neural Data Analysis](#ml4nd) | [The LDS](#ssm-lds) and [SLDS](#ssm-slds) notebooks |
| Understand structured sequence models | [Hazy Research's S4 series](#s4-blog) | [The Annotated S4](#annotated-s4) |

**Background refreshers:** [Mathematics for Machine Learning](#mml) for linear algebra and calculus; [Harvard Stat 110](#stat110) for probability.

**Reading labels:** Difficulty levels are editorial recommendations. Topic labels may overlap. Access labels distinguish free reading material from commercial books and free companion material.

## Books and Textbooks

Books for systematic study and reference, including interactive books with companion code.

<a name="mml"></a>

- **[Mathematics for Machine Learning][mml]** — Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong, 2020. *Book.*

  Refresh linear algebra, matrix decompositions, vector calculus, probability, and optimization. Chapters 2, 4, 6, and 7 are particularly useful preparation; the Gaussian-mixture material introduces latent variables and EM.

  **Topics:** Foundations · **Level:** Introductory · **Access:** Free PDF

<a name="labbe"></a>

- **[Kalman and Bayesian Filters in Python][labbe]** — Roger R. Labbe Jr. *Interactive book and Python notebooks.*

  Builds intuition through executable examples, from discrete Bayes and scalar Gaussian estimation to multivariate Kalman filters, EKF, UKF, particle filters, and smoothing. Start here if you learn best by changing code and observing the consequences.

  **Topics:** Filtering & Smoothing · SMC · **Level:** Introductory–Intermediate · **Access:** Free

<a name="bfs"></a>

- **[Bayesian Filtering and Smoothing, Second Edition][bfs]** — Simo Särkkä and Lennart Svensson, 2023. *Book.*

  A central reference for recursive Bayesian estimation, Kalman filtering and smoothing, nonlinear Gaussian approximations, particle methods, and parameter estimation. A good main text when you want the algorithms derived within one framework. [Companion code][bfs-code].

  **Topics:** Filtering & Smoothing · SMC · Parameter Learning · **Level:** Intermediate · **Access:** Free author PDF for personal use

<a name="pml-advanced"></a>

- **[Probabilistic Machine Learning: Advanced Topics][pml-advanced]** — Kevin P. Murphy, 2023. *Book.*

  Places SSMs within graphical models, latent-variable modeling, variational inference, and Monte Carlo methods. Use the state-space-model chapter together with the relevant inference chapters to connect HMMs, LDS, switching models, and neural latent dynamics.

  **Topics:** Foundations · Deep Latent Models · **Level:** Intermediate–Advanced · **Access:** Free author draft

<a name="durbin-koopman"></a>

- **[Time Series Analysis by State Space Methods, Second Edition][durbin-koopman]** — James Durbin and Siem Jan Koopman, 2012. *Book.*

  A statistical treatment of filtering, smoothing, likelihood-based inference, structural time series, and extensions beyond Gaussian observations. Particularly useful for forecasting, missing observations, and learning model parameters from observed series.

  **Topics:** Filtering & Smoothing · Forecasting · **Level:** Intermediate–Advanced · **Access:** Purchase or institutional access

<a name="cappe"></a>

- **[Inference in Hidden Markov Models][cappe]** — Olivier Cappé, Eric Moulines, and Tobias Rydén, 2005. *Book.*

  A rigorous treatment of inference and estimation in hidden-state models, including likelihood methods, EM, simulation-based approaches, and theoretical properties. Read after an introductory HMM tutorial when you need a research reference.

  **Topics:** HMM · Parameter Learning · **Level:** Advanced · **Access:** Purchase or institutional access

<a name="smc-book"></a>

- **[An Introduction to Sequential Monte Carlo][smc-book]** — Nicolas Chopin and Omiros Papaspiliopoulos, 2020. *Book.*

  Develops importance sampling, resampling, particle filtering and smoothing, and methods for parameter inference. The companion `particles` material helps connect the mathematical construction to experiments. [Python documentation][particles].

  **Topics:** SMC · Parameter Learning · **Level:** Advanced · **Access:** Purchase or institutional access; free Python companion

<a name="fpp3"></a>

- **[Forecasting: Principles and Practice, Third Edition][fpp3]** — Rob J. Hyndman and George Athanasopoulos, 2021. *Online book with R examples.*

  An accessible applied route into forecasting, exponential smoothing, and ARIMA. Focus on the innovations state-space view of exponential smoothing; use this for forecasting context alongside a more general SSM text.

  **Topics:** Forecasting · **Level:** Introductory–Intermediate · **Access:** Free

<a name="dlm-r"></a>

- **[Dynamic Linear Models with R][dlm-r]** — Giovanni Petris, Sonia Petrone, and Patrizia Campagnoli, 2009. *Book with R examples.*

  A practical introduction to Bayesian dynamic linear models, from model specification through filtering, smoothing, parameter estimation, and forecasting. Worked examples provide an accessible entry into the Bayesian time-series tradition.

  **Topics:** Filtering & Smoothing · Forecasting · **Level:** Introductory–Intermediate · **Access:** Purchase or institutional access

<a name="feedback"></a>

- **[Feedback Systems: An Introduction for Scientists and Engineers, Second Edition][feedback]** — Karl J. Åström and Richard M. Murray. *Book.*

  Learn state-space modeling, stability, reachability, observability, state feedback, and estimation in a control setting. Useful for understanding what a state representation means and how it connects observations to inputs and decisions.

  **Topics:** Control & Identification · **Level:** Introductory–Intermediate · **Access:** Free author PDF

<a name="ljung"></a>

- **[System Identification: Theory for the User, Second Edition][ljung]** — Lennart Ljung, 1999. *Book.*

  Covers learning dynamical models from input-output data, including model structures, parameter estimation, experimental design, and model validation. The official companion site provides supporting material and errata.

  **Topics:** Control & Identification · Parameter Learning · **Level:** Advanced · **Access:** Commercial textbook; free companion material

<a name="sde-book"></a>

- **[Applied Stochastic Differential Equations][sde-book]** — Simo Särkkä and Arno Solin, 2019. *Book.*

  Connects stochastic continuous-time dynamics, numerical simulation, discretization, continuous-discrete inference, and parameter estimation. Also develops links between Gaussian processes and state-space representations. [MATLAB/Octave examples][sde-code].

  **Topics:** Continuous Time · Filtering & Smoothing · **Level:** Intermediate–Advanced · **Access:** Free author PDF for personal use

## Courses and Lecture Notes

Courses, course readers, and lecture sequences with a teaching progression and supporting exercises.

<a name="stat110"></a>

- **[Statistics 110: Probability][stat110]** — Joe Blitzstein, Harvard University. *Course, videos, and textbook.*

  Develop conditioning, Bayes' rule, random variables, and expectation. The official course links the free online second edition of *Introduction to Probability* by Joseph K. Blitzstein and Jessica Hwang, plus practice problems and solutions.

  **Topics:** Foundations · **Level:** Introductory · **Access:** Free

<a name="stats305c"></a>

- **[STATS 305C: Applied Statistics][stats305c]** — Scott Linderman, Stanford University, Spring 2026. *Online course reader and exercises.*

  A coherent progression through latent-variable models, EM, Bayesian inference, and sequence models. Start with the [HMM][stats305c-hmm], [LDS][stats305c-lds], and [SLDS][stats305c-slds] chapters; the course also connects to recurrent networks and deep SSMs.

  **Topics:** HMM · Parameter Learning · Switching Models · **Level:** Intermediate–Advanced · **Access:** Free public material

<a name="aalto-filtering"></a>

- **[Bayesian Estimation of Time-Varying Systems: Discrete-Time Systems][aalto-filtering]** — Simo Särkkä, Aalto University, 2012 archive. *Course booklet, slides, and exercises.*

  Work through recursive Bayesian estimation, Kalman, extended and unscented filters, Gaussian quadrature, particle methods, and smoothing. A focused derivation-and-exercise companion to *Bayesian Filtering and Smoothing*.

  **Topics:** Filtering & Smoothing · SMC · **Level:** Intermediate · **Access:** Free

<a name="ee263"></a>

- **[EE263: Introduction to Linear Dynamical Systems][ee263]** — Stephen Boyd, Stanford University, 2008 archive. *Lecture videos, slides, and exercises.*

  Develops the linear algebra behind matrix exponentials, stability, input-output systems, controllability, and observability. The archive preserves the course corresponding to Boyd's recorded lectures.

  **Topics:** Foundations · Control & Identification · **Level:** Introductory–Intermediate · **Access:** Free

<a name="ml4nd"></a>

- **[Machine Learning Methods for Neural Data Analysis][ml4nd]** — Scott Linderman. *Online textbook and coding labs.*

  An application-led route to neural and behavioral latent-variable models. Relevant labs cover an autoregressive HMM for mouse behavior and a sequential VAE with an LFADS-style construction for spike trains; useful after basic HMM/LDS inference.

  **Topics:** Neural & Behavioral Data · Deep Latent Models · **Level:** Intermediate–Advanced · **Access:** Free; in development

## Tutorials and Explainers

Focused explanations of concepts, models, and methods, including pedagogical articles and tutorial reviews.

<a name="rabiner"></a>

- **[A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition][rabiner]** — Lawrence R. Rabiner, 1989. *Tutorial article.*

  The classic introduction to HMM likelihood evaluation, state-sequence decoding, and parameter estimation. Learn how forward-backward inference, Viterbi decoding, and Baum–Welch training answer different questions.

  **Topics:** HMM · Parameter Learning · **Level:** Intermediate · **Access:** Free author-hosted PDF

<a name="em-lds"></a>

- **[Parameter Estimation for Linear Dynamical Systems][em-lds]** — Zoubin Ghahramani and Geoffrey E. Hinton, 1996. *Short technical tutorial.*

  Derives EM learning for a linear Gaussian dynamical system using smoothed posterior moments. A compact bridge from running a Kalman filter with known parameters to estimating transition, observation, and noise parameters from data.

  **Topics:** Filtering & Smoothing · Parameter Learning · **Level:** Intermediate · **Access:** Free author PDF

<a name="smc-tutorial"></a>

- **[A Tutorial on Particle Filtering and Smoothing: Fifteen Years Later][smc-tutorial]** — Arnaud Doucet and Adam M. Johansen, 2011. *Tutorial chapter.*

  Explains sequential importance sampling, resampling, particle filtering, and smoothing, including practical design choices and limitations. Read after basic Bayesian filtering, then use the SMC textbook and Python companion for greater depth.

  **Topics:** SMC · **Level:** Intermediate–Advanced · **Access:** Free author PDF

<a name="smc-elements"></a>

- **[Elements of Sequential Monte Carlo][smc-elements]** — Christian A. Naesseth, Fredrik Lindsten, and Thomas B. Schön, 2019; revised author manuscript available. *Tutorial monograph.*

  Develops SMC fundamentals, proposal and target design, practical issues, and theoretical results. A useful bridge to variational inference, amortized proposals, and probabilistic programming.

  **Topics:** SMC · **Level:** Intermediate–Advanced · **Access:** Free

<a name="particle-learning"></a>

- **[On Particle Methods for Parameter Estimation in State-Space Models][particle-learning]** — Nikolas Kantas, Arnaud Doucet, Sumeetpal S. Singh, Jan Maciejowski, and Nicolas Chopin, 2015. *Tutorial review.*

  Reviews particle-based methods for learning static model parameters in nonlinear, non-Gaussian SSMs. Read after basic particle filtering to understand why state estimation and parameter estimation require different algorithmic treatment.

  **Topics:** SMC · Parameter Learning · **Level:** Advanced · **Access:** Free author manuscript

<a name="dvae"></a>

- **[Deep generative modeling of sequential data with dynamical variational autoencoders][dvae]** — Simon Leglaive, Xavier Alameda-Pineda, and Laurent Girin, ICASSP 2021. *Video tutorial, slides, review, and PyTorch code.*

  A unified treatment of sequential VAEs and deep latent dynamics, including DMM, VRNN, SRNN, and KVAE. The linked comprehensive review helps compare assumptions and inference structures across models.

  **Topics:** Deep Latent Models · **Level:** Intermediate–Advanced · **Access:** Free materials

<a name="world-models"></a>

- **[World Models][world-models]** — David Ha and Jürgen Schmidhuber, 2018. *Interactive research article and demonstrations.*

  An intuitive introduction to compressed visual representations, stochastic latent dynamics, and controllers trained inside learned environments. Its VAE and mixture-density RNN provide useful background for later RSSM-based agents.

  **Topics:** Deep Latent Models · **Level:** Intermediate · **Access:** Free

<a name="hippo"></a>

- **[HiPPO: Recurrent Memory with Optimal Polynomial Projections][hippo]** — Albert Gu, Tri Dao, Stefano Ermon, Atri Rudra, and Chris Ré, 2020. *Author explainer.*

  Understand recurrent memory as online approximation of a signal's history by polynomial coefficients. Explains how this problem leads to linear dynamics and provides background for S4 initialization.

  **Topics:** Structured & Selective SSMs · **Level:** Intermediate–Advanced · **Access:** Free

<a name="s4-blog"></a>

- **[Structured State Spaces for Sequence Modeling (S4)][s4-blog]** — Hazy Research, 2022. *Author blog series.*

  An accessible motivation for state-space sequence modeling and long-range dependencies. Continue to [the continuous-time, recurrent, and convolutional views][s4-views] to understand different ways of computing the same linear system.

  **Topics:** Structured & Selective SSMs · **Level:** Introductory–Intermediate · **Access:** Free

<a name="s4-simple"></a>

- **[Simplifying S4][s4-simple]** — Chris Ré, Dan Fu, Karan Goel, and Khaled Saab, 2022. *Mathematical tutorial.*

  A signal-processing route through diagonal systems, discretization, convolution, and initialization. Useful as an alternative exposition before studying the full structured linear algebra of S4.

  **Topics:** Structured & Selective SSMs · **Level:** Intermediate · **Access:** Free

## Hands-on Tutorials and Notebooks

Worked implementations and experiments whose main teaching activity is reading, modifying, or running code. Use each project's accompanying installation instructions.

<a name="nma-linear"></a>

- **[Linear dynamical systems — Neuromatch Academy][nma-linear]** — Bing Wen Brunton and Alice Schwarze. *Python tutorial.*

  Simulate and visualize deterministic linear dynamics in one and two dimensions. A short preparation exercise before adding latent states, noisy observations, or switching regimes.

  **Topics:** Foundations · Continuous Time · **Level:** Introductory · **Access:** Free

<a name="nma-kalman"></a>

- **[The Kalman Filter — Neuromatch Academy][nma-kalman]** — Itzel Olivos Castillo and Xaq Pitkow. *Python tutorial.*

  A visual one-dimensional tracking example for estimating a continuous hidden state from noisy measurements. The surrounding [Hidden Dynamics module][nma-hidden] also covers HMMs and learning.

  **Topics:** Filtering & Smoothing · **Level:** Introductory · **Access:** Free

<a name="dynamax-learning"></a>

- **[MAP parameter estimation for an LG-SSM using EM and SGD — Dynamax][dynamax-learning]** — Dynamax contributors. *JAX notebook.*

  Compare EM with gradient-based optimization, then infer latent trajectories using the fitted model. A useful exercise in separating model-parameter estimation from state inference.

  **Topics:** Filtering & Smoothing · Parameter Learning · **Level:** Intermediate · **Access:** Free

<a name="dynamax-hmc"></a>

- **[Bayesian parameter estimation for an LG-SSM using HMC — Dynamax][dynamax-hmc]** — Dynamax contributors. *JAX/BlackJAX notebook.*

  Marginalize the latent trajectory with Kalman filtering and sample model parameters using Hamiltonian Monte Carlo. Follow the effect of parameter uncertainty into forecasts.

  **Topics:** Parameter Learning · Forecasting · **Level:** Advanced · **Access:** Free

<a name="dynamax-pendulum"></a>

- **[Tracking a 1d pendulum using Extended / Unscented Kalman filter/smoother — Dynamax][dynamax-pendulum]** — Dynamax contributors. *JAX notebook.*

  Discretize a noisy physical system and compare extended and unscented filtering and smoothing. Makes nonlinear transitions, process noise, and observation noise concrete in one example.

  **Topics:** Continuous Time · Filtering & Smoothing · **Level:** Intermediate · **Access:** Free

<a name="statsmodels-custom"></a>

- **[Custom statespace models — statsmodels][statsmodels-custom]** — statsmodels contributors. *Python notebook.*

  Build custom linear Gaussian models using `MLEModel`, including time-varying regression coefficients and multivariate observations. Pair with the [state-space overview][statsmodels-overview] to understand matrix conventions, parameter estimation, and forecasting.

  **Topics:** Parameter Learning · Forecasting · **Level:** Intermediate · **Access:** Free

<a name="ssm-lds"></a>

- **[Simple Linear Dynamical System Demo — ssm][ssm-lds]** — Linderman Lab and contributors. *Python/Autograd notebook.*

  Simulate an LDS, fit its parameters, recover latent trajectories, and smooth observations. The extension to Poisson observations connects the exercise to neural count data.

  **Topics:** Filtering & Smoothing · Neural & Behavioral Data · **Level:** Intermediate · **Access:** Free

<a name="ssm-slds"></a>

- **[Switching Linear Dynamical System Demo — ssm][ssm-slds]** — Linderman Lab and contributors. *Python/Autograd notebook.*

  Combine a discrete switching process with continuous latent dynamics and inspect the fitted regimes and trajectories. Introduces approximate inference and learning approaches, including variational methods and Laplace EM.

  **Topics:** Switching Models · **Level:** Advanced · **Access:** Free

<a name="ssm-rslds"></a>

- **[Recurrent SLDS — ssm][ssm-rslds]** — Linderman Lab and contributors. *Python/Autograd notebook.*

  Extend an SLDS so that regime transitions depend on the continuous latent state. Study how local linear dynamics and state-dependent switching describe globally nonlinear behavior; read after the ordinary SLDS notebook.

  **Topics:** Switching Models · **Level:** Advanced · **Access:** Free

<a name="pyro-dmm"></a>

- **[Deep Markov Model — Pyro][pyro-dmm]** — Pyro contributors. *PyTorch/Pyro tutorial.*

  Construct neural transition and emission distributions, a structured variational guide, and a training loop for sequential music data. A detailed introduction to the distinction between a generative dynamics model and the network used to approximate its posterior.

  **Topics:** Deep Latent Models · Parameter Learning · **Level:** Intermediate–Advanced · **Access:** Free

<a name="annotated-s4"></a>

- **[The Annotated S4][annotated-s4]** — Sasha Rush and Sidd Karamcheti, 2022. *Literate JAX/Flax implementation.*

  Work from recurrent and convolutional representations through HiPPO and diagonal-plus-low-rank structure to complete sequence models. A detailed code-and-equations companion to the original S4 paper.

  **Topics:** Structured & Selective SSMs · **Level:** Intermediate–Advanced · **Access:** Free

<a name="mamba-hard"></a>

- **[Mamba: The Hard Way][mamba-hard]** — Sasha Rush. *Literate Triton/PyTorch GPU implementation.*

  Build the scan computation from simple cumulative operations toward forward and backward kernels. This is a focused implementation tutorial for the scan underlying selective SSMs; familiarity with GPU programming is helpful.

  **Topics:** Structured & Selective SSMs · **Level:** Advanced · **Access:** Free to read

## Suggested Learning Paths

These optional sequences connect resources across the catalog. Choose the steps relevant to your background and goal.

<details>
<summary>Show seven suggested learning paths</summary>

| Track | Suggested sequence |
| --- | --- |
| State estimation | [Labbe](#labbe) → [Bayesian Filtering and Smoothing](#bfs) → [Aalto course](#aalto-filtering) → [nonlinear pendulum notebook](#dynamax-pendulum) |
| Statistical time series and forecasting | [Forecasting: Principles and Practice](#fpp3) → [Durbin and Koopman](#durbin-koopman) → [statsmodels custom SSMs](#statsmodels-custom); [Dynamic Linear Models with R](#dlm-r) adds a Bayesian route. |
| Neural and behavioral dynamics | [Neuromatch linear systems](#nma-linear) → [STATS 305C](#stats305c) → [neural-data course](#ml4nd) → [LDS](#ssm-lds) → [SLDS](#ssm-slds) → [rSLDS](#ssm-rslds) |
| Inference and learning research | [Murphy](#pml-advanced) → [EM for LDS](#em-lds) → [particle filtering tutorial](#smc-tutorial) → [Elements of SMC](#smc-elements) → [particle methods for parameter learning](#particle-learning); compare with [Dynamax HMC](#dynamax-hmc). |
| Deep latent dynamics and agents | [Pyro DMM](#pyro-dmm) + [DVAE tutorial](#dvae) → [World Models](#world-models) → [PlaNet](models.md#planet) → [Dreamer](models.md#dreamer) |
| Structured and selective sequence models | [EE263](#ee263) as needed → [HiPPO](#hippo) → [S4 series](#s4-blog) → [Annotated S4](#annotated-s4) → [S5](models.md#s5) → [Mamba](models.md#mamba); [Mamba: The Hard Way](#mamba-hard) develops the GPU scan implementation. |
| Control and system identification | [Feedback Systems](#feedback) → [EE263](#ee263) → [Ljung](#ljung) → [Applied SDEs](#sde-book) |

</details>

## Curation Notes

- Assign each resource to its primary educational format. An interactive book stays in Books; a course reader stays in Courses; a code-centered walkthrough belongs in Hands-on Tutorials.
- Use topic labels to describe coverage across categories. Keep one full entry per resource and link back to it from recommendations.
- Keep companion code and videos with the parent resource. List a notebook separately when it offers a distinct worked lesson.
- Include substantial educational articles and tutorial reviews here, based on their primary teaching purpose. Place research contributions about models in [Models](models.md) and those about estimation or training in [Inference and Learning](../README.md#inference-and-learning); reference relevant entries from learning paths.
- Prefer author, university, publisher, or official project links. State the format, difficulty, and access conditions accurately.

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
[hippo]: https://hazyresearch.stanford.edu/blog/2020-12-05-hippo
[s4-blog]: https://hazyresearch.stanford.edu/blog/2022-01-14-s4-1
[s4-views]: https://hazyresearch.stanford.edu/blog/2022-01-14-s4-3
[s4-simple]: https://hazyresearch.stanford.edu/blog/2022-06-11-simplifying-s4
[annotated-s4]: https://srush.github.io/annotated-s4/
[mamba-hard]: https://srush.github.io/annotated-mamba/hard.html
