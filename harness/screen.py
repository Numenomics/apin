"""Fast development screen for the v2 posterior lanes (O, C1, C2, C3).

`apin autoresearch screen --lane <L>` runs the lane file through the diagnostic evaluation
(`v2_eval.evaluate_lane_v2`, mode "diagnostic") on a few Stan models: the same confined worker
(`harness/v2_ipc.py`), oracle, functionals and host evaluation lock as a graded trial, at a small
budget. It measures plumbing, cost and error. It never produces a gate pass, a speed-up or a
frontier qualification; `apin autoresearch eval` and the verifier do that.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import v2_eval

TRACK_O_LANES = ("O", "C1", "C2", "C3")  # the v2 posterior lanes (harness/v2_lanes.py::LANES)


def run_track_o_screen(
    submission: Path,
    *,
    models: list[str] | tuple[str, ...] = v2_eval.DEFAULT_O_MODELS,
    reps: int = 2,
    budget: v2_eval.ApproxBudget = v2_eval.DEFAULT_O_BUDGET,
    seed: int = v2_eval.DEFAULT_PANEL_SEED,
    use_queue: bool = True,
    lane: str = "O",
) -> v2_eval.V2EvalReport:
    """v2 lane screen (O, C1, C2, C3): the diagnostic evaluation, isolated, under the host lock once.

    Raises SetupError when this machine cannot measure the models (no candidate verdict)."""
    return v2_eval.evaluate_lane_v2(lane, submission, models, reps=reps, budget=budget, panel_seed=seed,
                                    use_queue=use_queue, job=f"screen:{lane}")


MAX_DIAGNOSTIC_CHARS = 2000  # candidate-derived text kept in a report


def _clip(text: object, limit: int = MAX_DIAGNOSTIC_CHARS) -> str:
    t = str(text)
    return t if len(t) <= limit else t[:limit] + f"... [{len(t) - limit} chars clipped]"


def _clip_strings(obj: Any) -> Any:
    """The result with every string clipped, so its JSON stays small whatever the candidate said,
    and every non-finite float as None, so the JSON is strict (no Infinity or NaN tokens)."""
    if isinstance(obj, str):
        return _clip(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {_clip(k, 200): _clip_strings(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):  # every element kept: report arrays are data
        return [_clip_strings(v) for v in obj]
    return obj
