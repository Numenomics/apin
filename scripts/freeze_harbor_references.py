#!/usr/bin/env python3
"""Freeze the v2 denominators, bound to the release fingerprint (harness/v2_fingerprint.py).

For every posterior lane (O, C1, C2, C3) with a Harbor task this script

  1. scores the lane's starting code (autoresearch/lanes/<LANE>/start.py) with the gated v2
     evaluation (harness/real_gate.py::evaluate: every panel model in confined workers, fresh-data
     SBC, and the C2 invariance gate) on
       - the hidden Harbor panel (harbor/verify.py::hidden_panel), written to
         harbor/tasks/<task>/tests/frozen_scores.json (roles start and reference: both are
         start.py; frontier too unless --frontier gives the lane's verified frontier file), and
       - with --public, the official public panel (real_gate.official_panel), written to
         autoresearch/lanes/<LANE>/yardstick.json, which `apin autoresearch eval` and
         `verify-next` use instead of rerunning start.py (real_gate.baseline_report);
  2. keys every record by lane, release digest (eval_digest), panel and the file's SHA-256, so a
     record goes stale on its own after any change to a fingerprinted module, model, reference,
     cost, panel or starting code: the verifier and the trial loop then score the denominator
     live instead of trusting a stale number.

Every evaluation runs sequentially under the host's FIFO lock (harness/queue.py). One lane on the
full panel takes hours on two cores; do not freeze on a shared small host while others evaluate.

    uv run python scripts/freeze_harbor_references.py --lanes C1             # hidden panel only
    uv run python scripts/freeze_harbor_references.py --lanes C1 --public    # and the public yardstick
    uv run python scripts/freeze_harbor_references.py --lanes C2 --frontier C2=path/to/frontier.py
    uv run python scripts/freeze_harbor_references.py --check                # report stale records, no runs

A denominator whose report did not pass is never written: the script stops with exit 3 and the
release is not ready (the verifier would grade every candidate `unscorable` against it).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import real_gate  # noqa: E402

TASKS = ROOT / "harbor" / "tasks"


class FreezeError(RuntimeError):
    """A denominator that did not pass: nothing is written, and the release is not ready."""


def _require_passed(lane: str, what: str, rep) -> None:
    if rep.outcome != "passed":
        raise FreezeError(f"[{lane}] {what} did not pass on this panel ({rep.outcome}: {rep.reason}); "
                          "a denominator must pass the 0.1-SD bench gate at this budget, so nothing was written")


def load_verify():
    """harbor/verify.py as a module (it is not a package member)."""
    spec = importlib.util.spec_from_file_location("apin_harbor_verify", ROOT / "harbor" / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_hidden(verify, lane: str, frontier: Path | None, *, use_queue: bool = True, log=print) -> Path:
    tests = TASKS / verify.LANE_TASKS[lane] / "tests"
    panel = verify.hidden_panel()
    digest = real_gate.release_digest(panel)
    start = ROOT / "autoresearch" / "lanes" / lane / "start.py"
    if frontier is not None:
        shutil.copyfile(frontier, tests / "frontier.py")
    log(f"[{lane}] hidden panel {panel.panel_version}, release {digest[:16]}: scoring start.py")
    start_rep = real_gate.evaluate(start, lane, panel, use_queue=use_queue, job="freeze-start")
    _require_passed(lane, "start.py (hidden panel)", start_rep)
    reports = {"start": (_sha(start), start_rep), "reference": (_sha(start), start_rep)}
    front = tests / "frontier.py"
    if _sha(front) == _sha(start):
        reports["frontier"] = (_sha(start), start_rep)
    else:
        log(f"[{lane}] scoring the frontier {front}")
        front_rep = real_gate.evaluate(front, lane, panel, use_queue=use_queue, job="freeze-frontier")
        _require_passed(lane, f"the frontier {front.name}", front_rep)
        reports["frontier"] = (_sha(front), front_rep)
    out = tests / verify.FROZEN_FILE
    out.write_text(json.dumps(verify.frozen_record(lane, panel, digest, reports)) + "\n", encoding="utf-8")
    log(f"[{lane}] wrote {out.relative_to(ROOT)} (start outcome: {start_rep.outcome})")
    return out


def freeze_public(lane: str, *, use_queue: bool = True, log=print) -> Path:
    panel = real_gate.official_panel()
    digest = real_gate.release_digest(panel)
    start = real_gate.start_file(lane)
    log(f"[{lane}] public panel {panel.panel_version}, release {digest[:16]}: scoring start.py")
    rep = real_gate.evaluate(start, lane, panel, use_queue=use_queue, job="freeze-yardstick")
    _require_passed(lane, "start.py (public panel)", rep)
    out = start.parent / real_gate.YARDSTICK_FILE
    out.write_text(json.dumps(real_gate.yardstick_record(lane, panel, digest, rep)) + "\n", encoding="utf-8")
    log(f"[{lane}] wrote {out.relative_to(ROOT)} (start outcome: {rep.outcome})")
    return out


def stale(verify, lanes: list[str]) -> list[str]:
    """Human-readable lines for every frozen record that the verifier or the trial loop would not
    use (no evaluation run): each role is checked with the same validator they use, against the
    current file's SHA-256, and its report must have passed."""
    out = []
    hidden = verify.hidden_panel()
    hdig = real_gate.release_digest(hidden)
    public = real_gate.official_panel()
    pdig = real_gate.release_digest(public)
    for lane in lanes:
        tests = TASKS / verify.LANE_TASKS[lane] / "tests"
        fz = verify.load_frozen(tests)
        if not fz:
            out.append(f"{lane}: no {verify.FROZEN_FILE} (the verifier scores the denominators live)")
        else:
            for role, name in verify.DENOMINATOR_FILES.items():
                path = tests / name
                rep = verify._frozen_report(fz, role, lane, hidden, hdig, _sha(path)) if path.is_file() else None
                if rep is None:
                    out.append(f"{lane}: {verify.FROZEN_FILE} role {role} does not bind to {name} on release {hdig[:16]}")
                elif rep.outcome != "passed":
                    out.append(f"{lane}: {verify.FROZEN_FILE} role {role} did not pass ({rep.outcome})")
        start = real_gate.start_file(lane)
        yd = start.parent / real_gate.YARDSTICK_FILE
        if not yd.is_file():
            out.append(f"{lane}: no {real_gate.YARDSTICK_FILE} (trials score start.py live, then cache it)")
        else:
            try:
                rec = json.loads(yd.read_text(encoding="utf-8"))
            except ValueError:
                rec = {}
            if real_gate._usable(rec, lane, public, pdig, _sha(start)) is None:
                out.append(f"{lane}: {real_gate.YARDSTICK_FILE} is stale or did not pass")
    return out


def main(argv: list[str] | None = None) -> int:
    verify = load_verify()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lanes", default=",".join(verify.LANE_TASKS), help="comma list (default: every task lane)")
    ap.add_argument("--public", action="store_true", help="also write autoresearch/lanes/<LANE>/yardstick.json")
    ap.add_argument("--public-only", action="store_true", help="write only the public yardstick")
    ap.add_argument("--frontier", action="append", default=[], metavar="LANE=PATH",
                    help="copy PATH to tests/frontier.py of LANE's task before freezing")
    ap.add_argument("--check", action="store_true", help="report stale or missing records and exit 1 if any")
    ap.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")
    a = ap.parse_args(argv)
    lanes = [x.strip() for x in a.lanes.split(",") if x.strip()]
    bad = [lane for lane in lanes if lane not in verify.LANE_TASKS]
    if bad:
        ap.error(f"unknown lanes {bad}; lanes: {', '.join(verify.LANE_TASKS)}")
    if a.check:
        lines = stale(verify, lanes)
        print("\n".join(lines) if lines else "every frozen record binds to this release")
        return 1 if lines else 0
    fronts = dict(x.split("=", 1) for x in a.frontier)
    try:
        for lane in lanes:
            if not a.public_only:
                freeze_hidden(verify, lane, Path(fronts[lane]) if lane in fronts else None, use_queue=not a.no_queue)
            if a.public or a.public_only:
                freeze_public(lane, use_queue=not a.no_queue)
    except real_gate.SetupError as exc:
        print(f"SETUP ERROR (nothing frozen for the remaining lanes): {exc}", file=sys.stderr)
        return 2
    except FreezeError as exc:
        print(f"NOT FROZEN: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
