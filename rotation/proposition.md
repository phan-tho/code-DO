# When the best dropout coupling reverses

## Design and estimand

Fix two centered predictors with training second moment $X^\top X/n=G$ equal to the clean test second moment, where $G_{11}=G_{22}=1$ and $G_{12}=r\in(0,1)$. Fit a linear readout with a known zero intercept to $y=X\beta+\epsilon$. Conditional on the design, the noise has mean zero and covariance $\sigma^2 I$. The estimator minimizes the training squared error averaged over the mask distribution. All risk statements concern clean prediction with both features available. For a fixed law, define excess risk as $\mathbb E_\epsilon[(\hat\beta-\beta)^\top G(\hat\beta-\beta)]$. Adding independent test-label noise adds the same constant to every method.

Write $g_+=1+r,\ g_-=1-r$ and use the orthonormal sum and difference directions $(1,1)/\sqrt{2}$ and $(1,-1)/\sqrt{2}$. Define $S=g_+\beta_+^2+g_-\beta_-^2>0$, $u=g_-\beta_-^2/S$ and $v=\sigma^2/n$. Thus $u$ measures the fraction of *signal variance* explained by the difference. Rotating $\beta$ at fixed Euclidean length would generally change $S$ and confound this experiment.

## Proposition 1. A single crossing in the target direction

Fix the common marginal keep probability $0<q<1$. Write $a=(1-q)/q$ and let $h$ be the correlation between the two raw Bernoulli masks. The feasible range is $[-\min(a,1/a),1]$. The inverted masks have covariance $a h$. Define

$$
\lambda_\pm=a(1\pm rh),\qquad
t_\pm=\frac{g_\pm}{g_\pm+\lambda_\pm}.
$$

The clean excess risk is

$$
R(h,u)=S\big[(1-u)(1-t_+)^2+u(1-t_-)^2\big]+v(t_+^2+t_-^2).
$$

For any two feasible correlations $h_2>h_1$, $R(h_2,u)-R(h_1,u)$ is strictly decreasing and affine in $u$. Hence a pair of mask laws can exchange their risk ranking at most once. Every risk-minimizing coupling at a larger $u$ is at least as large as every minimizer at a smaller $u$. This admits ties at the crossing and jumps of the optimum.

**Proof.** Averaging the training loss adds a quadratic penalty with diagonal entries $a$ and off-diagonal entries $arh$. This follows by expanding the squared residual and using the first two mask moments. In the sum/difference basis, the design and penalty diagonalize together. The fitted coefficient is $t_s$ times the least-squares estimate, whose variance is $v/g_s$. Adding squared bias and variance proves the formula. Increasing $h$ strictly increases the squared bias factor $(1-t_+)^2$ and strictly decreases $(1-t_-)^2$. The variance term is independent of $u$. These facts give the decreasing contrast. An optimal coupling cannot decrease with $u$, since that would reverse this contrast in the opposite direction. The general quadratic penalty for a structured dropout mask is already established in the literature. [Pal et al., Lemma 10](https://arxiv.org/pdf/1910.14186)

### A closed-form threshold for the two extremes

At $q=1/2$, define **shared** masks by $h=1$ (both survive or both drop) and **opposed** masks by $h=-1$ (exactly one survives). Their risk difference is

$$
R_{\rm opposed}-R_{\rm shared}=Sr(u-u_*),\qquad
u_*=\frac12-\frac r4-\frac{r\sigma^2}{2nS}.
$$

The opposed law wins below $u_*$ and the shared law above it. If $u_*\le0$, shared masks are optimal among these two throughout the rotation, up to a possible endpoint tie. To verify the expression, the two shrinkage factors for shared masks are both $1/2$. For opposed masks they are $(1+r)/2$ and $(1-r)/2$. Substitution gives the result. The fixed keep rate, comparator pair and design-matching assumption belong in any statement of this threshold. Independent masks and intermediate correlations can beat both extreme choices in part of the range.

## Proposition 2. The finite-label cost of identifying the better endpoint

Assume additionally that the training noise is Gaussian with positive variance, that the sum and difference coefficients have known nonnegative signs, and that $G,S,\sigma^2$ are known. For $0<u_*<1$, write $\theta_*=\arcsin\sqrt{u_*}$ and parameterize the target by $\theta=\arcsin\sqrt{u}$. Define the whitened least-squares statistic $Z=(\sqrt{g_+}\hat\beta^{\rm LS}_+,\sqrt{g_-}\hat\beta^{\rm LS}_-)$. Choose shared masks when

$$
(-\sin\theta_*,\ \cos\theta_*)^\top Z > 0.
$$

For a true angle $\theta$ the probability of choosing shared is $\Phi(\sqrt{S/v}\sin(\theta-\theta_*))$. On the two alternatives $\theta_*\pm d$ inside the first quadrant, with equal prior weights, **the largest possible probability of identifying the better endpoint is**

$$
\Phi\!\left(\sqrt{nS/\sigma^2}\,\sin d\right).
$$

The rule attains this accuracy on each alternative, hence also attains the minimax classification error for the two alternatives. For desired error $\alpha<1/2$ at angular separation $d$ from the threshold, the label requirement is $nS\sin^2(d)/\sigma^2\ge[\Phi^{-1}(1-\alpha)]^2$. This expression is for alternatives at distance $d$ from the threshold appropriate for that $n$.

**Proof.** Under the model $Z\sim N(\sqrt S(\cos\theta,\sin\theta),vI_2)$. The component of $y$ orthogonal to the design span is independent of $Z$ and has the same distribution under both alternatives. In the two symmetric alternatives the means of $Z$ have the same projection on $(\cos\theta_*,\sin\theta_*)$ and opposite projections $\pm\sqrt S\sin d$ on its perpendicular. Thresholding the latter at zero is the equal-prior likelihood-ratio test. A one-dimensional Gaussian probability gives the claimed optimal accuracy.

If an independent pilot of size $n$ selects the law for a new $n$-label fit with the same $G,S,\sigma^2$, teacher and independent noise, its expected excess **over the better endpoint** is exactly $Sr|u-u_*|$ times its probability of choosing incorrectly. Applying a law to the very labels that selected it introduces dependence between the fitted weights and the selected law. The separate same-data selection experiment measures that predictive risk directly.

### A comparison that works with unknown coefficients and noise

In the same two-dimensional fixed Gaussian design, write $\mu=(\sqrt{g_+}\beta_+,\sqrt{g_-}\beta_-)$, allowing either coefficient sign. A fixed dropout law yields a symmetric shrinkage matrix $A$ in the whitened coordinates and predictor $AZ$ for $Z\sim N(\mu,vI)$. Let $\hat v$ be the ordinary least-squares residual variance divided by $n$, with $n>2$ and residual degrees of freedom $n-2$. It is independent of $Z$. For any two fixed candidate matrices $A,B$, put $H=(I-A)^2-(I-B)^2$ and $d=\operatorname{tr}(A-B)$. The observable score

$$
D=Z^\top HZ+2\hat v d
$$

is unbiased for the clean expected risk contrast $\Delta=R(A)-R(B)$. Gaussian quadratic-form moments and $\operatorname{Var}(\hat v)=2v^2/(n-2)$ give

$$
V=\operatorname{Var}(D)=2v^2\|H\|_F^2+4v\mu^\top H^2\mu+8v^2d^2/(n-2).
$$

To check unbiasedness, expand $\mathbb E[Z^\top HZ]=\mu^\top H\mu+v\operatorname{tr}H$ and use $\operatorname{tr}H+2d=\operatorname{tr}(A^2-B^2)$. Cantelli's inequality yields $\Pr(\text{wrong ordering})\le V/(V+\Delta^2)$ when $\Delta\ne0$. The selection score is usable with estimated noise; the theoretical variance expression still contains unknown signal parameters. This sufficient margin bound can be loose. In the 40-label pure-sum comparison its upper bound is 71% while the measured binary error is 22%. The cost of minimizing the score over many candidates on the same sample is a separate question. [Numerical margin checks](selector_margin.csv)

## An extension to asymmetric or random feature pairs

There is also a testable conclusion when the design fails to diagonalize the mask penalty. Take any two **fixed** fitting procedures that are linear in the labels, including the exact mask-averaged fits considered here. Condition on the feature design, or average over designs independent of the teacher. Rotate the conditional mean of the label between two fixed teacher functions as $f_u=\sqrt{1-u}\,f_++\sqrt{u}\,f_-$. Choose the two teacher functions to be orthogonal and of equal norm under a reference distribution so $u$ has the signal-energy interpretation there. Let the mean-zero noise covariance be fixed throughout the rotation.

Write $D(u)$ for the difference in expected clean risk between the two procedures. There exists $B$ such that

$$
D(u)=(1-u)D(0)+uD(1)+2B\sqrt{u(1-u)}.
$$

Indeed, the mean prediction error of each procedure is linear in the two teacher coefficients, and its noise variance is independent of them. Expanding the squared bias gives the mixed term. Consequently, **opposite endpoint signs guarantee exactly one interior crossover**, even for such asymmetric features. Multiplying by $1+t^2$ for $t=\sqrt{u/(1-u)}$ reduces the root to the unique positive solution of $D(0)+2Bt+D(1)t^2=0$. One can recover $B$ from three noise-averaged contrasts, since $B=D(1/2)-[D(0)+D(1)]/2$. The root can move when an intercept or a change in preprocessing alters the mask penalty. This extension concerns the expectation over the training noise. An individual noise realization can produce additional cross terms with the noise.

## Where a stronger theorem would start

The two propositions establish a sign reversal and a precise identification limit under matched, known design moments. General neurons have random, unequal training and test moments. Masking raw ReLU activations and fitting an intercept changes the penalty through the **uncentered** second moment even when prediction risk uses centered covariance. Unknown signs, signal strength, noise variance, nuisance features and estimated representations all consume information. A stronger result would control the risk contrast when these quantities are estimated and specify when its sign survives the estimation error. An algorithmic claim would also need a comparison at a freely chosen keep rate against ordinary and direction-specific regularizers with comparable access to labels.
