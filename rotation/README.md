# Signal rotation and dropout coupling

**Changing the target while keeping the features fixed reversed the preferable dropout coupling.** On two centered MNIST neurons, the predicted crossover between fully opposed and fully shared masks was at 20.7% of predictive signal variance in the difference direction. The observed crossover was 20.6%. Masking the original ReLU outputs moved it to 38.5%. The risk comparison, the statistical difficulty of learning its sign, and the assumptions for both results are explicit in the [propositions and proofs](proposition.md).

![Risk, observed thresholds, finite-label recovery and tuned baselines](signal_rotation.png)

[Vector figure for a manuscript](signal_rotation.pdf)

**Figure.** (A) Exact clean excess risk in a two-feature model with correlation 0.8, 40 labels, signal variance 1, training-noise variance 8 and marginal keep probability 0.5. The circle marks the tie between the two extreme couplings. (B) Orange diamonds give predictions made before accessing the test activations. Blue points and bars give the observed crossover and paired 95% bootstrap interval. Each row identifies the neuron pair, the activations receiving dropout, and the labeled sample size. Bias denotes a freely fitted, unmasked intercept. (C) Lines give the optimal probability of identifying which endpoint is better on a pair of targets equally far from the theoretical crossover. Dots come from 60,000 simulated pilot datasets per configuration. (D) Clean risk on the primary MNIST pair after choosing hyperparameters on an unlabeled validation geometry with knowledge of the synthetic teacher and noise. The connected points are discrete-grid experiments. This panel measures the performance the candidate families can attain with that information.

## Experiment

A new 784–96–32–10 encoder was trained for 16 epochs on 35,000 MNIST training images, with seed 84617. Of the remaining training images, 5,000 provided calibration activations for pair selection and scaling, 15,000 provided head-training designs, and 5,000 provided validation activations. The two highest-correlation disjoint pairs passing the activation-frequency filter were neurons (7, 9) and (0, 28), with calibration correlations 0.850 and 0.844. Training the encoder used the digit labels. The controlled regression heads used synthetic labels.

For each pair, form its centered sum and difference and scale each direction to have unit variance on calibration images. The teacher is $\sqrt{1-u}$ times the standardized sum plus $\sqrt u$ times the standardized difference. Its calibration variance is 1 for every $u$. Only the teacher rotates. The images, features, marginal keep probabilities and training noise distribution are fixed across the primary comparison. Every training label has additive Gaussian noise with variance 8. The probe minimizes the exact expected masked squared loss, then predicts with both features present.

I used 2,048 training replicates per configuration. Each drew its training images with replacement from the 15,000-image pool. Feature designs and noise draws were paired across targets and masking laws. For prediction, I integrated over training noise conditional on the sampled designs and used validation feature moments for clean risk. The complete candidate choices and predictions were saved and hashed before reading the official test images. For observation, the fits used actual Gaussian label draws and were scored against the noiseless teacher on all 10,000 test images. Thus the intervals measure training-design and label-noise variability conditional on this encoder and these images. The controlled setup provides the teacher orientation for the risk forecast. A learner given only noisy labels faces the separate selection problem below.

## What changed the winner?

In the matched fixed design, let $r$ be feature correlation, $S$ the signal variance and $\sigma^2$ the noise variance. When the keep probability is 1/2, the excess risk of opposed masks minus that of shared masks is $Sr(u-u_*)$, where

$$
u_*=\frac12-\frac r4-\frac{r\sigma^2}{2nS}.
$$

For $r=0.8,\ n=40,\ S=1,\ \sigma^2=8$, the crossover is **0.22**. At pure sum signal, the two risks are 0.174 opposed and 0.350 shared. At pure difference they are 0.974 opposed and 0.350 shared. Increasing the mask correlation puts more shrinkage on the sum direction and less on the difference. The variance cost shifts where that exchange is beneficial. At $n=10$ with the other parameters fixed, $u_*=-0.02$ and the shared endpoint wins for the entire rotation.

| Actual neural features | Predicted crossover | Observed crossover | Paired 95% interval |
|---|---:|---:|---:|
| Pair (7, 9), centered, 40 labels | 0.207 | 0.206 | [0.193, 0.219] |
| Pair (0, 28), centered, 40 labels | 0.197 | 0.195 | [0.179, 0.210] |
| Pair (7, 9), centered with intercept, 40 labels | 0.210 | 0.212 | [0.198, 0.225] |
| Pair (7, 9), raw ReLU with intercept, 40 labels | 0.388 | 0.385 | [0.373, 0.396] |
| Pair (7, 9), centered, 128 labels | 0.261 | 0.261 | [0.255, 0.266] |

The MNIST predictions use each pair's actual feature moments. The analytic 0.22 is specific to the fixed design in panel A. On pair (7, 9), the observed advantage of opposed masks at pure sum was **0.1802** loss units [0.1690, 0.1914]. At pure difference, shared masks won by **0.7050** [0.6924, 0.7176]. Those effects are large on a target with signal variance 1. In the raw-ReLU experiment both the mean activation and its fluctuation are masked. The dropout penalty therefore uses the uncentered feature second moment. Holding the fitted intercept fixed across the two experiments shows that the shift persists when the only implementation change is which activations receive dropout. [All eight configurations, bootstrap intervals and validation checks](mnist_summary.json)

### Choosing among more than two masks

The lower strip of panel A shows the best correlation over the full feasible interval at fixed $q=0.5$. In this fixed design, the opposed, independent and shared laws win in succession, with boundaries at $u=0.17914$ and $0.23680$ among those three. When **all correlations** are available, the global optimum jumps at $u=0.24424$ from $h=-0.449$ to $h=+0.970$. These are different questions from the endpoint tie at 0.22. An independent simulation with 40,000 noisy training sets placed the endpoint tie at 0.21971. In a sensitivity grid over three correlations and four training sizes, all 11 predicted interior ties agreed with simulation to within 0.0043 in $u$. At $r=0.8,\ n=8$ the predicted threshold was negative and sharing won throughout. [Continuous risk curves](exact_curve.csv) · [Numerical checks](exact_checks.json) · [Sample size and correlation sweep](exact_sensitivity.csv)

The 20.6% crossover ranks the two endpoints. Independent masks had the lowest observed risk among **shared, independent and opposed** masks at $u=0.15$ and $0.20$ on the primary pair. At fixed $q=0.5$, the richer 11-point coupling grid actually preferred an interior negative correlation at pure sum, followed by positive correlation as difference signal increased. The fixed-design proposition covers this full fixed-rate family. As signal moves toward the difference, the optimal correlation can only increase. Its change can be discontinuous.

Allowing the keep rate to vary changes the comparison. The following are mean empirical test losses from panel D. Hyperparameters were selected on the validation prediction before test scoring.

| Difference signal fraction | Coupled masks, common rate | Independently tuned neuron rates | Ridge in the sum/difference basis |
|---:|---:|---:|---:|
| 0 | 0.1758 | 0.1874 | 0.1729 |
| 0.25 | 0.2943 | **0.2455** | 0.2932 |
| 1 | 0.3268 | 0.4028 | **0.2027** |

The coupling family beat separately tuned independent rates at the two extremes and lost at the intermediate target above. Directional ridge was especially effective at pure difference. A method that knows the useful direction can shrink the other direction directly. Coupling is one constrained way to implement this. [Selected settings and paired differences](mnist_evaluation.csv)

## How many labels does choosing the sign take?

Under the Gaussian fixed-design model, one can compute the best possible accuracy for distinguishing a pair of targets on opposite sides of the endpoint crossover. Write $u=\sin^2\theta$ and place the targets at $\theta_*\pm d$. Even given the covariance, signal strength, noise variance and the signs of the two teacher coefficients, the best possible accuracy with equal prior probabilities is $\Phi(\sqrt{nS/\sigma^2}\sin d)$. A projection of the two least-squares coefficients attains this limit. At 40 labels and $d=10^\circ$, the maximum is **65.11%** and the measured accuracy is **65.11%**. At $d=5^\circ$, the maximum is **57.73%**. Close to the threshold a wrong choice also costs less, because the two risks coincide at the threshold. The simulated risk of deploying the chosen law uses a second independent fit; sign identification itself uses only the first $n$ labels. [Simulation](sign_rule.py) · [Theory and observed accuracies](sign_rule_summary.json)

I also ran a selector that knows neither the signal coefficients nor the noise variance. It estimates predictive risk for each candidate using Stein's unbiased risk estimate, estimates noise variance from regression residuals, chooses the smallest estimated risk, and fits on those same labels. On 16,384 paired noise draws per target and sample size, its chance of choosing the best of **three** fixed-rate laws was 57.5% at pure sum and 87.7% at pure difference with 40 labels. With 160 labels, those values rose to 98.3% and 99.95%. This three-way decision uses a different candidate set and different target separations from the two-point information limit in panel C.

| Pure-difference target, 40 labels | Same-data mean test excess risk |
|---|---:|
| Tune an independent common rate | 0.5510 |
| Tune a common rate and coupling | 0.4654 |
| Choose among three couplings at fixed 50% keep | 0.3858 |
| Tune sum/difference shrinkage | 0.3675 |
| No dropout | 0.4032 |

Jointly selecting the rate and coupling improved on selecting a common independent rate by 0.0856 [0.0833, 0.0879] at pure difference. At pure sum it made risk 0.0025 [0.0014, 0.0036] worse. These are Monte Carlo intervals. Searching a wider family introduces selection cost, and a lower predicted training criterion need not improve the clean risk of the selected fit. [Same-label selection code](selector_pilot.py) · [Risk and sign accuracy](selector_results.csv) · [Paired comparisons](selector_differences.csv)

## Paper decision

**Keep this figure and develop the risk-comparison theorem.** Its central claim is that the predictive direction and the feature geometry jointly determine which dropout coupling is useful, and that the sample size and noise impose a measurable limit on recovering that choice. The matched-design claims are proved in the accompanying note. A second calculation there already covers arbitrary feature moments for two fixed linear-in-label fitting procedures. When the endpoint risks have opposite signs, their expected contrast has exactly one zero on this teacher rotation. Three noise-averaged contrasts determine the full curve. Reconstructing the primary MNIST integrated test curve this way gives agreement to numerical precision.

For a stronger paper, the next theorem should handle **many unknown correlated pairs within a larger readout**. Estimate each pair's signal after accounting for the other predictors, and bound the excess prediction risk from choosing the wrong couplings using the same noisy labels as the final fit. The bound should distinguish pairs with a safely resolvable risk gap from pairs for which an independent mask suffices. Test this with genuine prediction targets, a separate encoder and a second dataset. Give independent per-neuron rates, directional shrinkage and no dropout the same label budget. The current evidence establishes the mechanism for squared-loss readouts with synthetic targets. It leaves the value of an adaptive algorithm for ordinary digit classification open.

## Reproduce

Run from this folder with NumPy, SciPy, PyTorch, scikit-learn, Matplotlib and threadpoolctl. The original host used /Users/mac/anaconda3/bin/python. The raw MNIST directory defaults to the location supplied by the user. The freshly trained checkpoint and its training activations are included, so encoder training is optional for reproducing the regression experiments.

~~~sh
python exact_oracle.py
python sign_rule.py
python selector_pilot.py
python mnist_encoder.py
python mnist_rotation.py
python plot_rotation.py
~~~

The exact-design run enumerates masks for its numerical checks. The real-feature run separately checks literal masked least squares, including the free intercept, against the moment calculation. Maximum absolute loss discrepancy was $1.1\times10^{-14}$. The hashes of the saved pre-test candidate choices and forecasts are in the [MNIST protocol and results](mnist_summary.json). The rotation, noise and sample sizes are deliberate controlled interventions. Replication across two neuron pairs in one new encoder does not measure variation across architectures or datasets.
