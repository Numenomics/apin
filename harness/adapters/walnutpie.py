"""walnutpie's stan_cli (flatironinstitute/walnutpie, built from upstream/walnutpie).

stan_cli samples one chain per process from a BridgeStan model library, so
this adapter resolves the .so through stan_library.library() (a prebuilt
directory from $APIN_PREBUILT_DIR, else a build from the BridgeStan tree) and
starts one process per chain. Chain c gets seed + c. With prebuilt libraries
each chain runs with LD_LIBRARY_PATH at the prebuilt directory, so the model's
TBB runtime loads without the BridgeStan tree.

Settings (option, else environment variable):
  cli=PATH         stan_cli binary            (WALNUTPIE_CLI; default
                                               upstream/walnutpie/build/examples/stan_cli)
  bridgestan=PATH  BridgeStan source tree     (BRIDGESTAN; not needed with $APIN_PREBUILT_DIR)
  flags=...        extra stan_cli flags, space separated (e.g. "--metric-window 50")
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .. import cmdstan, stan_library
from ..models import ROOT
from ..sampler import RunRequest, Sampler, Timing

STANZA = re.compile(
    r"total time: ([\d.eE+-]+)s?\s*\n"
    r"logp_grad time: ([\d.eE+-]+)s?\s*\n"
    r"logp_grad fraction: ([\d.eE+-]+)\s*\n"
    r"\s*logp_grad calls: (\d+)\s*\n"
    r"\s*time per call: ([\d.eE+-]+)s?\s*\n"
)


def parse_stanzas(text: str) -> list[dict]:
    """stan_cli prints a five-line timing stanza twice: warmup, then sampling."""
    keys = ("total_s", "grad_s", "grad_fraction", "grad_calls", "s_per_grad")
    return [{k: (int(v) if k == "grad_calls" else float(v)) for k, v in zip(keys, m.groups())}
            for m in STANZA.finditer(text)]


class Adapter(Sampler):
    name = "walnutpie"

    @property
    def cli(self) -> Path:
        raw = self.opt("cli") or os.environ.get("WALNUTPIE_CLI") or ROOT / "upstream/walnutpie/build/examples/stan_cli"
        return Path(raw).expanduser().resolve()

    @property
    def prebuilt(self) -> Path | None:
        return stan_library.resolve_prebuilt_dir()

    @property
    def bridgestan(self) -> Path:
        raw = self.opt("bridgestan") or os.environ.get("BRIDGESTAN")
        if not raw:
            raise RuntimeError("no BridgeStan tree: pass --opt bridgestan=PATH, set BRIDGESTAN or "
                               f"set {stan_library.PREBUILT_ENV}")
        return Path(raw).expanduser().resolve()

    def check(self) -> None:
        if not self.cli.is_file():
            raise RuntimeError(f"stan_cli not found at {self.cli}; build upstream/walnutpie (PROTOCOL.md)")
        if self.prebuilt is None and not (self.bridgestan / "Makefile").is_file():
            raise RuntimeError(f"{self.bridgestan} is not a BridgeStan source tree")

    def describe(self) -> dict:
        pdir = self.prebuilt
        lib = {"prebuilt": str(pdir)} if pdir is not None else {"bridgestan": str(self.bridgestan)}
        return {"cli": str(self.cli), **lib, "flags": self.opt("flags", "")}

    def build(self, stan_file: Path) -> Path:
        if self.prebuilt is not None:
            return stan_library.library(stan_file, self.settings.build_dir)
        return stan_library.library(stan_file, self.settings.build_dir, bridgestan_root=self.bridgestan)

    def argv(self, so: Path, req: RunRequest, c: int) -> list[str]:
        pdir = self.prebuilt
        env = ["env", f"LD_LIBRARY_PATH={pdir}"] if pdir is not None else []
        return env + [str(self.cli), str(so), str(req.data_file), "--seed", str(req.seed + c),
                "--warmup", str(req.warmup), "--samples", str(req.draws),
                "--output", str(req.out_dir / f"chain_{c}.csv")] + (self.opt("flags") or "").split()

    def run(self, req: RunRequest) -> Timing:
        self.check()
        so = self.build(req.model.stan_file)
        logs = [req.out_dir / f"chain_{c}.log" for c in range(req.chains)]

        def argv(c):
            # stan_cli prints its timing stanzas to stdout; send them to the chain log.
            return ["sh", "-c", 'exec "$@" > "$0" 2>&1', str(logs[c]), *self.argv(so, req, c)]

        wall = cmdstan.run_chains(argv, req.chains)
        # stan_cli omits the trailing newline on its last row; terminate cleanly when complete.
        for c in range(req.chains):
            csv_path = req.out_dir / f"chain_{c}.csv"
            raw = csv_path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                first_nl = raw.find(b"\n")
                last_nl = raw.rfind(b"\n")
                if first_nl > 0 and last_nl >= first_nl:
                    n_cols = raw[:first_nl].count(b",") + 1
                    if raw[last_nl + 1:].count(b",") + 1 == n_cols:
                        csv_path.write_bytes(raw + b"\n")
        warm, samp, chain, gw, gs = [], [], [], 0, 0
        for log in logs:
            blocks = parse_stanzas(log.read_text())
            if len(blocks) < 2:
                raise RuntimeError(f"{log}: expected two timing stanzas, found {len(blocks)}")
            w, s = blocks[0], blocks[1]
            warm.append(w["total_s"])
            samp.append(s["total_s"])
            chain.append(w["total_s"] + s["total_s"])
            gw += w["grad_calls"]
            gs += s["grad_calls"]
        return Timing(wall_s=wall, chain_s=chain, warmup_s=warm, sampling_s=samp,
                      grads_sampling=gs, grads_warmup=gw, divergences=None)
