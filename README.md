# Which neurons should be dropped together?

The [controlled signal-rotation follow-up with figure and proofs](rotation/README.md) tests the two-feature hypothesis from this initial pilot.

The [clean-risk theorem and reproducible experiments](coupling_pac/README.md) extend that comparison to a selected neuron pair inside a correlated representation and give a finite-label confidence guarantee.

An exploratory MNIST pilot on the connection between a dropout mask, the geometry of learned features, and the test loss of the resulting classifier. The experiments use the local MNIST IDX files. Keep probability $q$ is the probability that a neuron survives. Every method is evaluated on clean inputs with all neurons active.

**Paper decision.** The equal-rate four-neuron comparison worked as a test of SGD dynamics, but its mean benefit was seven millionths of a squared-loss unit. In the low-data setting where ordinary dropout helped, neither a common coupling nor separately validated couplings for correlated pairs gave a reliable improvement over tuned independent dropout. I would stop work on a general-purpose coactivation method. The narrower opportunity is to explain when the label depends on the sum versus the difference of correlated features, and whether one can estimate that distinction accurately enough to improve test risk. The two-feature calculation below proves that the preferable coupling can reverse with identical feature statistics.

## What the pilot measures

I used two interventions. The first keeps the dropout rate and the expected squared-loss training objective exactly equal and changes only how four masks depend on one another. This isolates an effect of stochastic training. The second couples a pair of neurons, which can also change the expected training objective. These are experiments about **which neurons to drop together**. Learning a separate dropout rate for each neuron is a further question.

The shared feature extractor is a 784–96–32–10 ReLU MLP trained for 16 epochs on 35,000 MNIST training images. Of the remaining official training images, 15,000 supply the subsets used to train new classifiers, 5,000 supply calibration activations and 5,000 supply labeled validation data. All test scores use the official 10,000 images. The pretrained classifier scored 96.68% before its head was replaced. The small classifiers below deliberately discard much of that pretrained classifier. All squared losses are sums over the ten one-hot targets, averaged over images. The cross-entropy experiment uses natural-log units per image.

### Four-neuron masks give a precise test of the mechanism

Choose four frozen features and fit a ten-output linear head on 480 balanced labeled examples with squared loss. In the independent arm, flip four fair coins per image. In the even arm, draw uniformly from the eight masks with 0, 2 or 4 surviving neurons. In the odd arm, draw uniformly from the eight masks with 1 or 3 survivors. Observing any three bits gives exactly the same distribution in all three arms. Each survivor's activation is doubled.

For a fixed training sample and common learning rate, all three arms have the same expected training objective and the same mean SGD weights. Their weight fluctuations can differ. Let $W_T$ be the random weight matrix after $T$ updates and $C=\mathbb E[hh^\top]$ the second moment of clean activations. The difference in expected clean squared risk between arms A and B is exactly

$$
R_A-R_B=\operatorname{tr}\!\left(C\,[\mathbb E_A(W_TW_T^\top)-\mathbb E_B(W_TW_T^\top)]\right).
$$

The terms involving the target and the mean weights cancel. The code propagates both weight moments exactly for minibatch size one, using the labeled training sample, and estimates $C$ from unlabeled calibration images. It records the predictions before reading the official test features. On that fixed test set we can integrate over SGD randomness exactly, so a loss difference of a few millionths is observable. This precision is specific to the quadratic experiment. The true population second moment is unknown.

At the primary horizon of 100 updates, the score correctly predicted **574 of 576** even-versus-odd comparisons. There were 72 overlapping quartets and eight disjoint training subsets. Always choosing even got 484 right. Replacing $C$ by the identity, which measures total weight variance, got only 32.3% right. Using the training features' second moment got 98.8% right. A cheaper approximation that follows the mean weight path got 93.2% right. With the same per-quartet learning rate across horizons, even won 8 of 576 at 20 updates and all 576 at 300. A rule based solely on which neurons fire together misses that reversal. [Prediction figure](figures/quartet_predictions.png) · [Results](results/quartet_summary.json) · [Horizon and geometry controls](results/quartet_controls_summary.json)

The **gain in test loss was 0.00000711**, from 0.84903098 under independent 50% dropout to 0.84902387 under the selected mask. In the same fits, independently tuned 20% dropout gave 0.81755250 and no dropout gave 0.79487681. The average absolute discrepancy between the test and clean-training even-minus-odd contrasts was 0.00000079, against an average absolute test contrast of 0.00001423. Most of the change in test loss also appeared in training loss. The result supports a change in test risk through SGD dynamics. Evidence that the mechanism reduces the train–test gap is weak. The 576 comparisons share features, training subsets and test images.

Feature structure affects magnitude. Two groups of 24 quartets had nearly identical average pairwise feature cosines (0.70445 and 0.70438), but the four neurons fired jointly on 66.8% and 47.3% of calibration images. Mean gains were 0.00000909 and 0.00000381, respectively. Matching that one summary leaves other differences between quartets. In a separate check at a fixed fitted readout, scoring all 35,960 quartets and making one SGD update gave larger gains for selected groups than random groups on all four training subsets. Both checks concern the size of a small effect. [Quartet definitions](results/quartet_groups.csv) · [Single-update experiment](results/terminal_geometry.json)

### Pairwise coupling matters more when the rate is fixed

Within each quartet, I selected the pair or triple most frequently active together on calibration images and left the remaining neurons independently masked. At $q=0.5$, a pair can share a coin or receive opposite outcomes. For a triple, the even and odd rules preserve the pairwise distribution and therefore the expected squared-loss objective.

| Order of dependence at $q=0.5$ | Average test loss gained over independent masking | How the law was chosen |
|---|---:|---|
| Four neurons | 0.00000711 | Unlabeled calibration features and exact training dynamics |
| Three neurons | 0.00002964 | Same criterion |
| Two neurons | 0.00388262 | Labeled validation risk and exact training dynamics |

All three rows hold the independent arm's learning rate fixed. Of the two-neuron gain, 0.00354649 (91%) came from the change in the mean predictor's loss, and the remainder came from its fluctuations. The selectors have different information, so the three gains are descriptive comparisons of these interventions. [Order comparison](results/quartet_order_summary.json)

A separate comparison gave both independent and coupled pairs their own validation-tuned learning rates. A designated tuning head subset selected the hyperparameters per quartet, then eight fresh head subsets evaluated them. The coupled search included independent masks, maximal positive dependence and the most negative dependence feasible at each $q$. The available independent rates were the same in both arms.

| Keep probability | Independent test loss | Pair-selected test loss |
|---|---:|---:|
| 0.50 | 0.849031 | 0.844300 |
| 0.80 | 0.817553 | 0.815334 |
| 0.95 | 0.801057 | 0.800071 |
| 1.00 | 0.794877 | 0.794877 |

Allowing the rate to vary selected no dropout in **all 72 quartets** in both searches. With only four predictors, 480 labeled images, pretrained features and 100 updates, there was little incentive to regularize more strongly. The fixed-rate improvements also appeared in training loss. [Pair and rate choices](results/pair_rate_choices.csv) · [Full results](results/pair_rate_summary.json)

### Full classifiers

**Frozen representation, squared loss.** A 32-feature head used minibatches of 8 for 300 SGD updates, with 14 sampled labeled sets and 24 optimizer seeds per set at each sample size. A policy chose even or odd masks separately for eight disjoint groups using the weights and calibration geometry. Its paired change in directly observed test loss versus independent 50% dropout was −0.000116 at 256 training images (95% interval −0.000330 to +0.000099) and −0.000011 at 1,024 (−0.000576 to +0.000553). A lower-variance calculation using the exact expected result of continuing with independent masks estimated gains of 0.0000094 and 0.0000198, respectively. This calculation retrospectively uses the test feature second moment to score the policy. The direct paired terminal measurements have wider uncertainty than this estimated effect. No dropout achieved 0.34684 and 0.33990, versus 0.49249 and 0.49095 with independent 50% dropout. [Full-head figure](figures/full_head_baselines.png) · [Paired contrasts](results/full_head_contrasts.csv)

**End-to-end cross-entropy.** The encoder started from the shared checkpoint, its head was reinitialized, and all layers were trained with momentum SGD for eight epochs on each 960-image subset. Group membership was fixed from initial calibration activations. Three training subsets and the separate validation images selected the learning rate. All methods selected 0.008. Twelve other, disjoint subsets gave the paired test results.

| Training mask | Mean test cross-entropy | Mean test accuracy |
|---|---:|---:|
| Independent 50% dropout | 0.15397 | 95.750% |
| Even, 50% dropout | 0.15423 | 95.710% |
| Odd, 50% dropout | 0.15054 | 95.883% |
| Independent 25% dropout | 0.13448 | 96.133% |
| No dropout | 0.12965 | 96.110% |

Odd masks beat independent 50% dropout on cross-entropy in 10 of 12 paired runs. The mean difference was −0.00343 (exploratory paired 95% t interval −0.00555 to −0.00131). No dropout beat odd masks on cross-entropy in all 12 runs. These intervals describe training-run variability conditional on one pretrained encoder and one shared test set. Cross-entropy and feature learning allow the mask-averaged objectives to differ. The four-neuron identity applies only to the frozen squared-loss experiment. [Protocol](results/cross_entropy_protocol.json) · [Results](results/cross_entropy_summary.json)

### What happens when regularization genuinely helps?

I fitted a linear readout on all 30 features active on at least 2.5% of the calibration images, solving the exact mask-averaged squared-loss problem. An unmasked intercept was fitted separately. I formed 15 disjoint pairs greedily by positive calibration correlation. Six balanced training subsets per sample size and the 5,000 validation labels selected the keep rate and a common coupling for all pairs. Twenty further disjoint head-training subsets per sample size supplied the test results. Independent dropout, a random pairing and scalar ridge were tuned on the same data. Ridge used the same penalty grid in (1−q)/q units.

| Labels used to fit a head | No dropout | Tuned independent dropout | Selected keep rate | Tuned ridge |
|---:|---:|---:|---:|---:|
| 30 | 40.65999 | 0.41666 | 0.850 | 0.41178 |
| 100 | 0.43207 | 0.34885 | 0.970 | 0.34818 |
| 480 | 0.30495 | 0.30205 | 0.995 | 0.30202 |

At 30 labels, the unregularized head has 30 features plus an intercept. Its near-interpolating fits have unstable predictions and a median test loss of 20.88. At 100 labels, independent dropout reduced both the test loss and the signed test-minus-training gap, from 0.22639 to 0.09866. The correlated-pair search selected independent masks at all three sizes. The random pairing selected negative dependence at the two smaller sizes, with small, inconsistent gains. For a keep rate near one, there is also little freedom to make two Bernoulli masks negatively dependent. Their minimal covariance after inverted-dropout scaling is −(1−q)²/q² for q ≥ 1/2. [Selected hyperparameters](results/small_sample_choices.csv) · [Paired results and intervals](results/small_sample_summary.json)

Finally, I let each of the 15 pairs choose its **own** coupling. At the previously tuned independent keep rate, a greedy search added a shared or opposed mask to one pair at a time whenever this reduced validation loss averaged over the six tuning fits. The selected configuration was then fixed for all 20 evaluation fits. No test labels informed those choices.

| Training labels | Shared / opposed / independent pairs | Gain on validation | Gain on official test (paired 95% interval) |
|---:|---:|---:|---:|
| 30 | 1 / 6 / 8 | +0.001297 | −0.001050 [−0.002818, +0.000718] |
| 100 | 1 / 6 / 8 | +0.000413 | −0.000228 [−0.000639, +0.000184] |
| 480 | 4 / 7 / 4 | +0.000295 | +0.000012 [−0.000123, +0.000147] |

Positive gain means lower clean squared loss than tuned independent dropout. All three intervals include zero, and tuned scalar ridge gave lower mean loss than these selected coactive pairs at every size. At 480 labels a randomly formed pairing with the same search procedure gave a small improvement over the correlation-based pairing. Only one random matching was used. Six tuning fits plus 5,000 validation labels give this search more labeled information than any single small head receives. A successful algorithm would need to state its label budget explicitly. [Validation versus test figure](figures/pair_validation_test.png) · [All candidate paths](results/label_pair_paths.csv) · [Paired contrasts](results/label_pair_summary.json)

## A theorem worth investigating

**Can we tell from a small labeled sample whether two coactive neurons should share a dropout mask, be masked independently, or tend to be masked in opposition?** The deciding variable could be where the *predictive signal* lies within a feature pair. If the label depends mostly on the difference of two correlated features, shrinking that difference is costly. If the label depends on their sum, the desirable direction of shrinkage can reverse. One can keep the same individual dropout probabilities in both cases.

There is a simple example in which this distinction is exact. Take a fixed two-feature design with empirical second moment $G=\bigl(\begin{smallmatrix}1&r\\r&1\end{smallmatrix}\bigr)$, $0<r<1$, and the same test second moment. Let $y=x^\top\beta+\epsilon$, with conditionally mean-zero training noise of covariance $\sigma^2 I_n$. Minimize the empirical squared loss averaged over masks exactly. Set $a=(1-q)/q$, and let $k$ be the covariance of the two **inverted** Bernoulli masks. The penalty on the sum and difference directions has eigenvalues $\lambda_\pm=a\pm kr$, and $g_\pm=1\pm r$ are the design eigenvalues. With $\beta_\pm$ the coefficients along the normalized directions, expected clean excess prediction risk conditional on the design is

$$
\sum_{s\in\{+,-\}} g_s\,\frac{\lambda_s^2\beta_s^2+(\sigma^2/n)g_s}{(g_s+\lambda_s)^2}.
$$

To see this, the fitted coefficient has mean $g_s\beta_s/(g_s+\lambda_s)$ and variance $(\sigma^2/n)g_s/(g_s+\lambda_s)^2$. The risk contribution is minimized at $\lambda_s=(\sigma^2/n)/\beta_s^2$ for nonzero $\beta_s$. Take $r=0.8,\ q=0.5,\ k=0.75$. The penalties are 1.6 and 0.4. Choosing the two squared signal coefficients in inverse proportion to these values, specifically $\beta_s^2=(\sigma^2/n)/\lambda_s$, attains both minima. Every independent mask with a common keep rate uses equal penalties and has strictly larger risk, including no dropout. Swapping the two signal strengths makes $k=-0.75$ optimal. The lower excess risks in these examples are approximately 7.0% and 4.2% below the respective best common-rate independent fits. Positive coupling preserves more of the difference direction, and negative coupling preserves more of the sum direction. Both covariance values define feasible masks at $q=0.5$. This is an oracle example using known signal strengths. It assumes a converged linear readout and matched design moments. It gives a reason to measure alignment, and makes no comparison with independent per-neuron rates.

For a paper, extend this example to an **estimable risk comparison**. Learn disjoint candidate pairs on a separate feature sample. Estimate how much label signal sits along each pair's sum and difference directions, correcting for other predictive features and estimating uncertainty from finite labels. Prove a bound on the clean excess risk of the chosen feasible mask relative to the best candidate, accounting for estimating the pairs, signal and noise. Include independent $q$, no dropout and an ordinary regularizer in the comparisons. A worthwhile result would identify signal, redundancy, and sample-size conditions under which the predicted advantage exceeds the estimation error. A generic validation bound with an error bar larger than the gain gives little guidance.

This begins with estimator bias and variance. In Tong Zhang's terminology, Chapters 2–3 supply the concentration argument and Chapter 8 supplies the model-selection viewpoint. Chapter 7's replace-one stability addresses a different outcome, the train–population gap. A paper framed around that outcome would need evidence for the gap itself. Arora et al. give a complementary example of the Chapter 6 approach, bounding Rademacher complexity using a dropout-induced regularizer. The survey by Valle-Pérez and Louis emphasizes tracking error magnitudes and varying data complexity, sample size, architecture, and optimization. Here the precise quantitative prediction covers one architecture and one dataset. [Zhang, Chapters 2–8](</Users/mac/Documents/Documents/Book/LearningTheory_TongZhang.pdf>) · [Valle-Pérez and Louis, §2](</Users/mac/Documents/Documents/Paper/Generalization/Gen Bound Survey2020.pdf>) · [Arora et al., ICML 2021](https://proceedings.mlr.press/v139/arora21a.html)

Prior work already gives the arbitrary-mask squared-loss penalty (Pal et al., Lemma 10), separates the change of objective from SGD noise (Wei et al.), and studies mean and covariance convergence for linear dropout training (Clara et al.). Data-dependent dropout probabilities and empirical masks based on feature diversity also have precedents. Mori and Mignacco analyze optimal rates as a function of time and label noise in a high-dimensional two-layer model. A plausible contribution is a finite-sample, task-dependent rule predicting **the sign and size of the advantage over tuned baselines**, with evidence on fresh representations. The penalty identity and the two-feature example alone are insufficient for a conference claim. [Pal et al.](https://arxiv.org/pdf/1910.14186) · [Wei et al.](https://proceedings.mlr.press/v119/wei20d.html) · [Clara et al.](https://jmlr.org/papers/v25/23-0803.html) · [Li et al.](https://arxiv.org/abs/1602.02220) · [DPPMI dropout](https://www.mdpi.com/1424-8220/21/5/1846) · [Mori and Mignacco](https://arxiv.org/abs/2505.07792)

### The next experiment that would change the paper decision

Freeze a new encoder. On the same features and at the same signal-to-noise ratio, generate two targets by rotating the signal from the sum of a correlated neuron pair to its difference. Include a balanced-signal control. Record which coupling the rule selects, its predicted risk advantage, and whether its uncertainty interval includes zero before revealing test labels. Then repeat on genuine held-out tasks or an independent image dataset and independently trained encoders. Give tuned ridge, uniform dropout, independent per-neuron rates and a blockwise shrinkage estimator comparable validation access. The last baseline tests whether the benefit is already explained by ordinary directional shrinkage. I would invest in the theorem if the rule predicts the reversal, its estimated gains exceed their uncertainty in a reproducible regime, and those gains persist against the strongest simple comparator. A failure on the real tasks would confine the claim to the feature model where it was demonstrated.

## Reproduce

The feature artifact and checkpoint are in [data](data/). All tabular results, including raw paired scores, are in [results](results/). On the original machine the interpreter was /Users/mac/anaconda3/bin/python (Python 3.11.5, PyTorch 2.5.1, NumPy 1.24.3, SciPy 1.11.1, scikit-learn 1.3.0, threadpoolctl 2.2.0 and Matplotlib 3.7.2). Run the following from this directory with that environment active. The first command regenerates the provided encoder and features. The cross-entropy run also reads the original MNIST IDX files from the supplied local dataset.

~~~sh
python mnist_features.py --raw-dir /Users/mac/Documents/Documents/Nam4/SV/data/MNIST/raw
python quartet_pilot.py
python quartet_controls.py
python cheap_selector.py
python quartet_order_sensitivity.py
python pair_rate_pilot.py
python small_sample_pairs.py
python label_pair_pilot.py
python terminal_geometry.py
python full_head_pilot.py
python results/full_head_verify.py
python cross_entropy_pilot.py
python plot_pilot.py
~~~

The quartet script checks the moment recursion by enumerating two complete SGD updates on a tiny independent example. The full-head verification script checks the minibatch recursion and the sign and scaling of the four-neuron contrast by separate enumeration. Input hashes and split metadata are recorded with the features. The lower-order comparisons and cross-entropy follow-ups were designed after inspecting the initial quartet result. Fresh subsets within MNIST help evaluate fitted choices, while all exploratory stages share the official test benchmark. An independent dataset and independently trained encoders are needed for confirmation.
