# Three-triangle dropout on CIFAR-100

**Decision.** The geometric procedure did not deliver a useful incremental advantage over standard rate tuning. The only observed win over the original independent baseline, at 500 labels, was essentially matched by nested masks. At the two larger budgets the strongest comparison was usually decided by whether to make any change at all.

## What was evaluated

[Protocol and follow-up plan](geometry_protocol.md) · [Kaggle script](geometry_cifar100/experiment.py) · [Paired estimates and intervals](geometry_comparisons.csv)

Both successful runs used the same 32 random training draws at each budget, an ImageNet ResNet-18, the same 128 pooled features, the same four pairs and the same 10,000 test images. Each output is a one-versus-rest squared-loss problem. The 5,000 additional training images used for channel selection were unlabeled. All base rates, mixture weights, calibration targets, fallbacks and fitted candidates used only the declared training budget plus those unlabeled features. The source test set was used in the prior pilot. Treat this as exploratory evidence. Intervals below quantify paired Monte Carlo uncertainty across draws conditional on the encoder and the image files. They do not reflect new test images, different representations or the dependence between the outcomes.

The two-feature observation was calculated from partial residuals holding nuisance coefficients at the independent fit. The prior was either a pure symmetric signal at one of six strengths or a mixture of strengths with weights estimated from the training subset. Three levels of movement from the independent prediction toward the posterior were allowed. Four-fold outer validation selected a single target across all outputs per method, with three-fold inner tuning for the nuisance rate. The four laws per output were then used together in a full refit of the 128 coefficients and intercept. The linear system includes correlations with all other features. This is an empirical extension. Neither Gaussian label errors, independent tasks, nor orthogonality of the selected pairs is assumed to hold on these images.

The adaptive independent competitor projects the same target family onto the predictions attainable with separate independent keep probabilities in each pair. When the target satisfies the two coefficient times residual inequalities it is feasible. Otherwise the closest point is on one of the four edge segments from zero to a one-feature prediction or from there to ordinary least squares. The nested competitor uses the first two triangles. Both have their own calibration and the same no-change option as the adaptive switch. Matched controls use precisely the target selected by the full geometric learner. Direct 81 uses validation to choose equal-rate mask patterns per output. Direct 16 validates the two projected choices per pair at the geometric learner's selected target. Hindsight 16 uses the same 16 refitted candidates per output and test labels to illustrate headroom. When the default target wins, the first of those two choices is the unchanged independent fit. Hindsight across targets takes the best per output over the three families and 22 targets. Neither oracle was available for training or model selection.

## Primary experiment with an independent rate per output

Mean clean test MSE per indicator. Lower is better. The prespecified primary label count was 2,000.

| Method | 500 | 2,000 | 8,000 |
|---|---:|---:|---:|
| Tuned independent | .009360082 | .008853872 | .008599132 |
| Adaptive individual rates | .009356871 | .008854807 | .008599132 |
| Nested masks | .009356663 | .008854791 | .008599132 |
| Three triangles | .009356671 | .008854869 | .008599132 |
| Direct validation, 81 patterns | .009361607 | .008853399 | .008599065 |
| Joint validation, 14 × 81 | .009358057 | .008854152 | .008599346 |
| Direct validation, 16 projected patterns | .009356431 | .008855137 | .008599536 |
| Hindsight, 16 projected patterns | .009352691 | .008853118 | .008597820 |
| Hindsight across targets | .009329954 | .008847309 | .008597507 |
| Pooled-rate independent control | .009277023 | .008841613 | .008599677 |

At 2,000 labels, three triangles increased MSE by 0.997 millionths versus tuned independence (paired 95% interval 0.507 to 1.488), or 0.0113% relative. Against adaptive independent rates its change was +0.062 [−0.147, +0.271] millionths. Against nested masks it was +0.078 [−0.049, +0.204]. Fixing the estimated target for both families gave a reduction versus nesting of 0.005 [−0.010, +0.020] millionths. The small win over Direct 16 was insufficient to beat the simpler Direct 81. Hindsight choice over the 16 projected patterns would save only 1.751 millionths compared with the deployed geometric procedure.

At 500 labels the 0.0365% reduction from the per-output independent baseline also appeared with nested masks. The estimated reduction versus matched nesting was −0.008 [−0.060, +0.045] millionths. Disjoint keeps occurred on 0.19%, 2.62% and 0% of the output-pair decisions at increasing budgets. Calibration chose the unchanged independent fit on 0, 19 and 32 of 32 draws respectively.

## Secondary experiment with a pooled base rate

The initial pooled independent control improved substantially over fitting the rate separately for each output at the two smaller budgets. The follow-up therefore gave the geometric and direct same-rate methods the pooled rate as well, including inside all calibration folds. This experiment was designed after observing the primary comparison and is exploratory.

| Method | 500 | 2,000 | 8,000 |
|---|---:|---:|---:|
| Pooled independent | .009277023 | .008841613 | .008599677 |
| Adaptive individual rates | .009278980 | .008841677 | .008599677 |
| Nested masks | .009278526 | .008841675 | .008599677 |
| Three triangles | .009278903 | .008841613 | .008599677 |
| Direct validation, 81 patterns | .009276359 | .008841472 | .008599575 |
| Direct validation, 16 projected patterns | .009278894 | .008841974 | .008600012 |
| Hindsight, 16 projected patterns | .009276510 | .008840491 | .008598120 |
| Hindsight across targets | .009259820 | .008836972 | .008598058 |

At 500 labels the geometric estimate was worse by 1.880 [0.071, 3.688] millionths. At 2,000 and 8,000 it chose no change for every draw. Excluding the default target from calibration worsened MSE relative to pooled independence by 1.962, 1.642 and 3.667 millionths respectively. At 2,000 the forced geometric estimate beat matched nested by 0.014 [−0.015, +0.043] millionths. These numbers suggest that any benefit from the extra mask choice is too small here to rescue an inaccurate posterior target.

## Reproducibility

The [private Kaggle kernel](https://www.kaggle.com/code/baphan/cifar100-three-triangle-dropout) used offline CIFAR-100 and the hash-checked ResNet-18 checkpoint on a Tesla T4. Version 1 stopped during training on a numerical fallback check. [Version 2 metrics](geometry_diagnostics/metrics.json) and [run log](geometry_diagnostics/run.log) are the primary analysis. [Version 3 metrics](geometry_pooled/metrics.json) and [run log](geometry_pooled/run.log) give the pooled follow-up. Use the supplied metadata, with your account ID if needed. Set POOL_RATES to False in the script for the primary experiment or True for the pooled experiment. The current code also records the forced-target diagnostic. Model fitting is complete before test data are loaded.

Run the following locally from this folder with NumPy, SciPy and threadpoolctl. The synthetic tests compare projection distances with random feasible fits, compare the fast refit with a direct linear solve and exercise the full validation pipeline. The report generator recomputes intervals and verifies the pooled independent and joint validation controls agreed for every draw across both runs.

~~~sh
python3 test_geometry.py
python3 geometry_report.py
~~~
