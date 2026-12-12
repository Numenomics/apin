"""Frozen experimental arms and instance designs for the tail studies."""

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from research.tails import reference


def search_cases(generation):
    """Reuse one affine map across all contrasts within this block."""
    _, template = next(reference.cases(generation))
    center = np.array(template["center"])
    direction = np.linalg.solve(template["transform"], np.eye(template["d"])[0])

    def instance(distance, weight, nu, anchor):
        shift = distance / 2 if anchor else 0
        return {
            **template,
            "distance": distance,
            "weight": weight,
            "nu": nu,
            "center": (center + shift * direction).tolist(),
        }

    for distance, weight, anchor in itertools.product(
        (12, 24), (0.2, 0.5), (False, True)
    ):
        frame = "first" if anchor else "mid"
        yield (
            f"different_{frame}_gap{distance}_mass{weight}",
            instance(distance, weight, [2.5, 12.0], anchor),
        )
    for distance in (12, 24):
        yield f"shared_first_gap{distance}", instance(distance, 0.5, [2.5, 2.5], True)
    for nu in (2.5, 12.0):
        yield f"single_df{nu:g}", instance(0, 0.5, [nu, nu], False)


@dataclass(frozen=True)
class Study:
    rust: tuple[str, ...]
    parent: str
    generation: int
    cases: Callable[[int], Iterator[tuple[str, dict]]]

    @property
    def candidate(self):
        return self.rust[-1]

    @property
    def methods(self):
        return self.rust + ("cmdstan", "cmdstan_dense", "nutpie")


LOCAL = Study(
    ("v03", "guarded", "ensemble", "local_tails"),
    "ensemble",
    reference.GENERATION,
    reference.cases,
)
SEARCH = Study(
    ("v03", "local_tails", "random_ray", "guided"), "local_tails", 1006271, search_cases
)

SCATTER = Study(("v03", "guided", "radii", "balanced"), "guided", 1106271, search_cases)
ROBUST = Study(("v03", "guided", "radii", "robust"), "guided", 1206271, search_cases)
