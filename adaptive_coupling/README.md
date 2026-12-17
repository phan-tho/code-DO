# CIFAR-100 pilot on task-dependent mask coupling

The [protocol](protocol.md) specifies the frozen features, methods, sampling, and success criteria. The [private Kaggle script](https://www.kaggle.com/code/baphan/cifar100-paired-mask-decisions) completed on a Tesla T4 with [CIFAR-100](https://www.kaggle.com/datasets/fedesoriano/cifar100) and the [PyTorch ResNet-18 checkpoint](https://www.kaggle.com/datasets/pytorch/resnet18) mounted offline. Run the script with its accompanying metadata on Kaggle under your own account ID. The old tar checkpoint is pinned by SHA-256. The code fits the linear heads using exact expected dropout losses. A rank-eight inverse update evaluates all 81 coupling patterns. An explicit test prediction checks the accelerated loss computation. Lower error is better.

See also the [follow-up three-triangle evaluation](geometry_results.md) with separate adaptive rates, nested controls, pooled calibration and hindsight comparisons.

## Predicting the preferred masks

At keep probability .75, the mean held-out ordering of shared and opposed masks varied by category for each of the four selected pairs. With 2,000 labels sharing had lower mean error for 44, 40, 45 and 37 of the 100 outputs. These are descriptive counts over a fixed test set. A single draw presents a harder prediction problem.

| Labels | Axis sign accuracy | Axis lift over task permutation | Direct validation sign accuracy | Direct lift over task permutation | Agreement of test halves |
|---:|---:|---:|---:|---:|---:|
| 500 | 45.31% | −6.29 pp | 47.32% | −3.54 pp | 79.84% |
| 2,000 | 52.17% | +1.81 pp | 52.51% | +2.40 pp | 70.00% |
| 8,000 | 59.68% | +10.89 pp | 64.44% | +14.41 pp | 65.62% |

The permutation control preserves each draw's frequency of predicting each law within each pair. At 2,000 labels the axis lift has a paired 95% interval of +0.94 to +2.67 percentage points. At 8,000 labels the axis lift interval is +9.94 to +11.84 points. The corresponding accuracies after weighting by absolute risk difference are 55.33% and 69.51%. At 500 labels both forecasts fare worse than their task permutations. Predicting the risk ordering of a refitted model is sensitive to the noise in the underlying estimates. The split-test agreement is descriptive and is not an upper bound on forecast accuracy.

## Practical risk

Each entry is mean unmasked test MSE per indicator across the 100 outputs. The axis rule uses the independent rate selected on the same training data and changes the four pairs. Direct selection uses exactly the same four folds and all-budget refits. Marginal rates may vary across outputs. The training budget counts labeled images, with a shared ImageNet encoder and a separate 5,000 unlabelled CIFAR training images.

| Labels | Tuned independent | Axis rule | Direct CV at tuned rate | Direct CV over rates and laws |
|---:|---:|---:|---:|---:|
| 500 | .00936500 | .00936682 | .00936622 | .00936248 |
| 2,000 | .00886145 | .00886107 | .00886101 | .00886130 |
| 8,000 | .00859898 | .00859893 | .00859890 | .00859906 |

At the primary 2,000-label budget the reduction versus tuned independence is 0.378 [0.199, 0.558] millionths of MSE, or 0.00427% relative. The reduction versus direct validation at the same rate is −0.063 [−0.243, 0.116] millionths. The improvement over always using the opposed endpoint at the same tuned rate is 0.175 [−0.016, 0.366] millionths. The observed mean advantage therefore gives little evidence that per-task selection adds practical value. Even selecting a pattern in hindsight on these test labels gives a reduction of only 4.675 millionths at that rate. At 8,000 labels this descriptive headroom falls to 1.276 millionths, and the learned gain to 0.048 millionths. The diagnostic at .75 and the tuned-rate experiment measure different decisions.

All intervals are paired Student intervals over 24 independent subset draws, conditional on the fixed image files, feature selection and encoder. The model uses the 128 selected features of one frozen representation. The output heads may choose different training laws so this is a set of one-vs-rest regression tasks. This pilot tests the simple direction heuristic. The matched Gaussian model, independent task prior and orthogonal feature blocks in the theory do not describe this setup exactly.

The [metrics](diagnostics/metrics.json) include per-draw risks and a full matrix of mean endpoint differences for each budget. The secondary diagnostic in version 3 reproduced every per-draw risk from the first successful version exactly. It added the permutation and split-test checks. The [run log](diagnostics/run.log) records the device, feature identities, checkpoint hash, training choices and evaluation order. No training images or checkpoints are in the repository.
