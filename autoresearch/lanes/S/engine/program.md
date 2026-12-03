# Lane S, engine part: gradient and compiler speed

> **Ruling R-009:** autonomous gradient, autodiff and compiler work in `upstream/math`,
> `upstream/stan`, `upstream/stanc3` and `upstream/bridgestan`.
> - **Exact-math waiver (R-009):** the statistical gate is waived *only* when draws at a fixed seed
>   are **byte-identical** (`check_byte_identical_draws`, SHA-256 parity). Any other numerical
>   change (`-ffast-math`, reordered reductions) must pass the full v2 posterior evaluation.
> - **Hard ban on mixed builds (`NM-S-ENG-001` / `W-27`):** any ISA/SIMD experiment rebuilds every
>   translation unit from scratch and passes finite-difference gradient checks (`max_rel_err < 1e-5`).
> - **Never post upstream** (`AGENTS.md` rule 1).

## Setup

Upstream repositories are git submodules under `upstream/`. Read `upstream/STATUS.md`,
`upstream/CANDIDATES.md` and the target repository's note (for example `upstream/math.md`), then
initialise only the submodule you need:

```bash
git submodule update --init upstream/math
```

## Evaluation

```bash
uv run apin autoresearch eval-s engine \
  --upstream math \
  --allowed-path stan/math/rev/ \
  --clean-build-cmd "make clean-all && make -j2" \
  --test-cmd "./runTests.py test/unit/math/rev/fun/..." \
  --run-id s_engine_dev \
  --hypothesis "..."
```

Use `--dry-run` first to check `--allowed-path` and the patch digest. The ledger is written to
`autoresearch/lanes/S/runs/<run-id>/engine/`. Share timings and findings on the Flywheel:

```bash
uv run apin autoresearch note add --kind insight --lane S --title "<what you found>" --body "<evidence>"
```
