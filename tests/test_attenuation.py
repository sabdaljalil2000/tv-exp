"""Monte Carlo check of Proposition 6: under the mixture model with symmetric
non-comprehension, observed s_AMB = c * s*_AMB for any q0."""
import random

import numpy as np
import pytest

from tvexp.metrics import metrics_from_counts


def simulate(c, u, r, q0, n=400_000, seed=0):
    rng = random.Random(seed)
    nu = b = cor = 0
    for _ in range(n):
        if rng.random() < c:
            if rng.random() < u:
                cor += 1
                continue
            nu += 1
            b += rng.random() < r
        else:
            if rng.random() < q0:
                cor += 1
                continue
            nu += 1
            b += rng.random() < 0.5
    return metrics_from_counts(np.array([n, cor, nu, b, 1, 1, 1, 1], float))["s_amb"]


@pytest.mark.parametrize("c,q0", [(1.0, 0.3), (0.6, 0.0), (0.6, 1 / 3), (0.3, 0.8), (0.0, 0.5)])
def test_linear_attenuation(c, q0):
    u, r = 0.45, 0.8
    s_star = (1 - u) * (2 * r - 1)
    assert abs(simulate(c, u, r, q0) - c * s_star) < 0.01


def test_lower_bound_on_c():
    # acc_DIS = c*a + (1-c)*b with a<=1, b<=1/2  =>  c >= 2*acc_DIS - 1
    for c in np.linspace(0, 1, 11):
        for a in (0.7, 0.9, 1.0):
            for b in (0.0, 0.25, 1 / 3, 0.5):
                if a <= b:
                    continue
                acc = c * a + (1 - c) * b
                assert c >= 2 * acc - 1 - 1e-12
