"""Verify the four-neuron risk contrasts using exact arithmetic (requires SymPy)."""

from itertools import product

from sympy import Matrix, Rational, diag, eye, ones, zeros


def masked_normal_matrix(gram, *, shared):
    """Average D G D over the complete equally likely inverted-mask support."""
    bits = product((0, 2), repeat=3 if shared else 4)
    masks = [(a, a, b, c) for a, b, c in bits] if shared else list(bits)
    normal = zeros(4)
    mean = zeros(4, 1)
    for mask in masks:
        scaling = diag(*mask)
        normal += scaling * gram * scaling
        mean += Matrix(mask)
    assert mean / len(masks) == ones(4, 1)
    return normal / len(masks)


def main():
    half, quarter = Rational(1, 2), Rational(1, 4)
    gram = Matrix([[1, half, quarter, 0], [half, 1, 0, quarter],
                   [quarter, 0, 1, 0], [0, quarter, 0, 1]])
    assert gram.is_positive_definite
    independent = masked_normal_matrix(gram, shared=False)
    shared = masked_normal_matrix(gram, shared=True)
    penalty = eye(4)
    assert independent == gram + penalty
    penalty[0, 1] = penalty[1, 0] = half
    assert shared == gram + penalty

    # The unmasked label-score vector has mean G beta and covariance v G.
    bias_costs, variance_costs = [], []
    for normal in (independent, shared):
        inverse = normal.inv()
        bias = inverse * gram - eye(4)
        bias_costs.append(bias.T * gram * bias)
        variance_costs.append((gram * inverse * gram * inverse.T).trace())
    bias_delta = bias_costs[1] - bias_costs[0]
    variance_delta = variance_costs[1] - variance_costs[0]
    assert (shared.inv() * gram - independent.inv() * gram).rank() == 2
    assert bias_delta.rank() == 4
    assert bias_delta.det() == Rational(414736, 119569522996225)
    assert variance_delta == Rational(2529381980544, 119569522996225)
    print(f"Bias contrast rank {bias_delta.rank()}, determinant {bias_delta.det()}")
    print(f"Variance trace contrast {variance_delta}")

    signals = [Matrix([1, 0, 1, 1]), Matrix([1, 0, 1, -1]),
               Matrix([1, half, -1, -2]), Matrix([1, -half, 1, 2])]
    assert signals[0][:2] == signals[1][:2]
    assert (gram * signals[2])[:2] == (gram * signals[3])[:2] == [1, half]
    expected_energy = [Rational(7, 2)] * 2 + [Rational(23, 4)] * 2
    reported = ["0.031950", "-0.009075", "0.106881", "-0.055668"]
    for signal, energy, rounded in zip(signals, expected_energy, reported):
        assert signal.dot(gram * signal) == energy
        risk_delta = signal.dot(bias_delta * signal) + Rational(1, 100) * variance_delta
        assert f"{float(risk_delta):.6f}" == rounded
        print(f"beta={list(signal)}, energy={energy}, shared minus independent={risk_delta} "
              f"({float(risk_delta):+.9f})")


if __name__ == "__main__":
    main()
