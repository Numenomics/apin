"""Rebuild shipped pools with the pinned upstream/posteriordb submodule initialized."""

import json
import zipfile

import numpy as np

from apin_eval.posteriordb_targets import PDB_CASE_IDS, POOL_DIR
from harness import models, reference


def main():
    manifest = {e["model"]: e for e in json.loads((models.ROOT / "models/manifest.json").read_text())}
    POOL_DIR.mkdir(exist_ok=True)
    for cid in PDB_CASE_IDS:
        model = cid.removeprefix("pdb_")
        source = manifest[model]["reference"]["posteriordb"]
        with zipfile.ZipFile(reference.PDB / f"reference_posteriors/draws/draws/{source}.json.zip") as archive:
            rows = json.loads(archive.read(f"{source}.json"))
        names = reference.load(model).names
        keys = {reference.stan_name(k): k for k in rows[0]}
        chains = np.stack([np.column_stack([row[keys[n]] for n in names]) for row in rows]).astype(np.float64)
        np.savez_compressed(POOL_DIR / f"{cid}.npz", chains=chains, param_names=names)
        print(cid, source, chains.shape)


if __name__ == "__main__":
    main()
