# Choosing a dropout coupling from finite labels

[Read the proofs and experiments](coupling.pdf) · [LaTeX source](coupling.tex)

For a frozen, linear, squared-loss readout, changing one neuron pair moves the fitted predictor within a known plane. Up to four projections of the task signal determine the difference in expected risk after retraining. A four-neuron example attains four and reverses the preferred mask while holding the selected neurons' coefficients and total signal energy fixed.

Theorem 2 gives simultaneous confidence intervals for the **clean population risk differences of the fitted models**, including a law selected using the fitting labels. A negative upper endpoint certifies a gain. The reference is also an option. Theorem 3 treats the separate question of identifying the better procedure for an independent refit and gives an information-theoretic lower bound. Section 6 covers unknown population geometry and an independent-validation alternative for a misspecified regression model.

## Reproduce

Run these commands in this directory. The original simulations used Python with NumPy, SciPy and threadpoolctl. The exact four-neuron check also uses SymPy.

~~~sh
python verify_witness.py
python experiment.py
python tuned_reference.py
~~~

- [Four-neuron witness](verify_witness.py) enumerates the masks and checks the ranks and risk differences in exact arithmetic.
- [Fixed-reference results](results.csv) contain one row per method and setting. The [protocol](results.json) includes the training and clean test second moments, seeds and diagnostics.
- [Tuned-reference results](tuned_reference.csv) give paired improvements over a same-label selected independent rate. Every setting retained its tuned reference. The table includes the uncertified selector and the best grid choice given the true realized risk.

To rebuild the note, run `latexmk -pdf coupling.tex`. The earlier [signal-rotation pilot](../rotation/README.md) explains the isolated-pair experiment that motivated the more general theorem.
