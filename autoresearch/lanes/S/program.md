# Lane S: systems (`program.md`)

Lane S holds the work that does not change a posterior approximation, so it is never scored on
the real-posterior gate and never moves a posterior frontier (`autoresearch/RULINGS.md`
R-009). It has two parts:

| Part | What you change | How it is judged | Instructions |
|---|---|---|---|
| `engine` | gradient, autodiff and compiler speed in `upstream/math`, `upstream/stan`, `upstream/stanc3`, `upstream/bridgestan` | path guard, clean rebuild, upstream tests, finite-difference gradient parity, byte-identical draw canary, paired per-gradient timing | [engine/program.md](engine/program.md) |
| `rewind` | nothing in the harness: you fix pre-registered buggy kernels and transports | each base fixture fails a hidden v2 lane check (C2 exact-draw invariance or the C3 transport probes); a fix passes it. Pass rate and AUARC grade agent configurations | [rewind/program.md](rewind/program.md) |

Both parts run submissions in the same confined workers as the posterior lanes. Record what you
learn with `uv run apin autoresearch note add --lane S ...`, and read
[NEGATIVE_MEMORY.md](NEGATIVE_MEMORY.md) first.

Never post upstream (`AGENTS.md` rule 1): no pull requests, issues or comments on `stan-dev/*`,
`flatironinstitute/*`, `pymc-devs/*` or `cmdstanr`. Write local drafts only.
