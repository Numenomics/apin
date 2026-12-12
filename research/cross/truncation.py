"""Bound the part of either reference outside the fine physical box using Arb."""

import itertools
import json
from math import factorial, prod

import flint
from flint import arb

from research.cross.reference import CASES

flint.ctx.prec = 160
MU, SD = -arb(3) / 10, arb(13) / 20
K, B = 9, 192
ROOT_TWO = arb(2).sqrt()
ROOT_TAU = (2 * arb.pi()).sqrt()


def normal(x):
    return (-x * x / 2).exp() / ROOT_TAU


def tail(c):
    return (c / ROOT_TWO).erfc()


def peak(k, counts):
    if counts:
        return (arb(k) / 4) ** k * arb(-k).exp() if k else arb(1)
    if k in (0, 12):
        return arb(1)
    return (arb(k) / 12) ** k * (arb(12 - k) / 12) ** (12 - k)


def area(k, counts):
    # Integral of likelihood divided by its supremum. None if divergent.
    if not k or (k == 12 and not counts):
        return None
    if counts:
        integral = arb(factorial(k - 1)) / 4**k
    else:
        integral = arb(factorial(k - 1) * factorial(11 - k)) / factorial(11)
    return integral / peak(k, counts)


def scaled(x, k, counts):
    value = (
        (k * x - 4 * x.exp()).exp() if counts else (k * x).exp() / (1 + x.exp()) ** 12
    )
    return value / peak(k, counts)


def evidence_lower(y, counts):
    # The likelihood is log concave, hence takes its minimum at an endpoint.
    edges = [arb(i) / 8 for i in range(-64, 65)]
    floors = []
    for k in y:
        vals = [scaled(x, k, counts).lower() for x in edges]
        floors.append([min(a, b) for a, b in itertools.pairwise(vals)])
    evidence = arb(0)
    for i in range(-16, 16):
        lo, hi = arb(i) / 8, arb(i + 1) / 8
        density = [
            normal(max(abs(a), abs(b)) / lo.exp()) / hi.exp()
            for a, b in itertools.pairwise(edges)
        ]
        lower = prod(
            sum(v * l for v, l in zip(density, f, strict=True)) / 8 for f in floors
        )
        evidence += (
            lower
            * normal((max(abs(lo - MU).upper(), abs(hi - MU).upper())) / SD)
            / (8 * SD)
        )
    if not evidence > 0:
        raise ArithmeticError("lower bound did not resolve")
    return evidence.lower()


def outside(y, counts):
    # First handle the two log-scale tails using only the normalized prior.
    ztail = tail(arb(K))
    second_s = 2 * MU**2 * ztail + 2 * SD**2 * (ztail + 2 * K * normal(arb(K)))
    tilted = (2 * MU + 2 * SD**2).exp() * (tail(K - 2 * SD) + tail(K + 2 * SD)) / 2
    mass, square = ztail, second_s + len(y) * tilted
    areas = [area(k, counts) for k in y]
    for i in range(-8 * K, 8 * K):
        a, b = arb(i) / 8, arb(i + 1) / 8
        lo, hi = MU + SD * a, MU + SD * b
        # The slab weight is bounded by the maximum standard-normal PDF
        # times the width. Zero is always an endpoint if inside the slab.
        weight = normal(min(abs(a), abs(b))) / 8
        c = B / hi.exp()
        prob = tail(c)
        caps = []
        for integral in areas:
            cap = arb(1) if integral is None else integral / (ROOT_TAU * lo.exp())
            caps.append(cap if cap < 1 else arb(1))
        for j in range(len(y)):
            # Union bound for effect j outside. Drop its likelihood and,
            # for a second moment of i != j, also drop the likelihood of i.
            others = prod(v for k, v in enumerate(caps) if k != j)
            mass += weight * prob * others
            diag = max(abs(lo).upper(), abs(hi).upper()) ** 2 * prob * others
            diag += (2 * hi).exp() * (prob + 2 * c * normal(c)) * others
            for k, cap in enumerate(caps):
                if k != j:
                    diag += (2 * hi).exp() * prob * others / cap
            square += weight * diag
    return mass, square


def bound(y, counts):
    evidence = evidence_lower(y, counts)
    outside_mass, outside_norm2 = outside(y, counts)
    p = outside_mass / evidence
    square = outside_norm2 / evidence
    # E[f] - E[f | box] = E[f 1_outside] - P(outside) E[f | box].
    limits = {"mass": p, "first": (p + square) / 2 + B * p, "second": square + B**2 * p}
    if not all(v >= 0 and v < arb(2) / 100000 for v in limits.values()):
        raise ArithmeticError(f"inconclusive truncation bound: {limits}")
    return {
        "scaled_evidence_lower": str(evidence),
        "strict_upper_powers_of_ten": {
            name: next(j for j in range(-100, 0) if val < arb(10) ** j)
            for name, val in limits.items()
        },
        "bound_enclosures": {name: str(val) for name, val in limits.items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "flint": flint.__version__,
                "bits": flint.ctx.prec,
                "families": {
                    name: bound(y, name == "poisson") for name, y in CASES.items()
                },
            },
            indent=2,
        )
    )
