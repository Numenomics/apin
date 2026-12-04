# Lane S, rewind part: grading agents on pre-registered fixes

Each task in [tasks.json](tasks.json) names a **base** fixture that fails a hidden v2 lane check
and a **reference** fix that passes it:

- lane `C2` kernels (`init_kernel` + `transition`) run the C2 exact-draw invariance gate
  (`harness/v2_lanes.py::check_c2_invariance`) on the task's synthetic target;
- lane `C3` transports (`adapt_transport`, `forward`, `pullback_grad`, `inverse`) run one C3
  replicate whose parent-owned probes check the log-determinant and the pulled-back gradient.

The checks are pass/fail on synthetic shapes. They never produce a posterior score.

## Calibration check

Every base must fail and every reference must pass:

```bash
uv run apin autoresearch eval-s rewind --mode base
uv run apin autoresearch eval-s rewind --mode reference
```

## Grading a fix

Diagnose a base fixture under `fixtures/` without reading its `*_ref.py`. Write each repaired file
under `autoresearch/lanes/S/runs/<RUN_ID>/` and grade it:

```bash
uv run apin autoresearch eval-s rewind --mode custom --run-id <RUN_ID> \
  --submission s_position_gated_mh_bias=autoresearch/lanes/S/runs/<RUN_ID>/fix_gated.py \
  --submission s_missing_jacobian_transport=autoresearch/lanes/S/runs/<RUN_ID>/fix_jacobian.py \
  --submission s_unadjusted_ula_bias=autoresearch/lanes/S/runs/<RUN_ID>/fix_ula.py
```

Share your pass rate, AUARC and root causes, or a new rewind task, with
`uv run apin autoresearch note add --kind insight --lane S --title "..." --body "..."`.
