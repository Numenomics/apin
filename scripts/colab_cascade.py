"""Fresh CPU Colab only. Build pinned trusted sources, run a study, save a portable record."""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def revision(value):
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("pass a full commit hash")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apin", type=revision)
    parser.add_argument("engine", type=revision)
    parser.add_argument(
        "--split",
        choices=["development", "validation", "holdout"],
        default="development",
    )
    args = parser.parse_args()
    base = Path("/content")
    if not base.is_dir() or not os.environ.get("COLAB_RELEASE_TAG"):
        parser.error("Use a fresh Google Colab runtime")
    os.chdir(base)
    os.environ.update(
        PATH=f"{Path.home()}/.cargo/bin:" + os.environ["PATH"],
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

    def call(*cmd, cwd=base):
        subprocess.run(cmd, cwd=cwd, check=True)

    for project, commit in [("apin", args.apin), ("numenomics", args.engine)]:
        call(
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            f"https://github.com/Numenomics/{project}.git",
        )
        call("git", "checkout", "--detach", commit, cwd=base / project)
    root = base / "apin"
    python = base / "peers/bin/python"
    call("uv", "venv", "--python", "3.12", base / "peers")
    call(
        "uv",
        "pip",
        "install",
        "--python",
        python,
        "-r",
        root / "research/requirements.txt",
    )
    call("curl", "-fsSL", "https://sh.rustup.rs", "-o", "rustup.sh")
    call(
        "sh", "rustup.sh", "-y", "--profile", "minimal", "--default-toolchain", "1.99.0"
    )
    call(
        "curl",
        "-fsSL",
        "https://micro.mamba.pm/api/micromamba/linux-64/latest",
        "-o",
        "micromamba.tar.bz2",
    )
    call("tar", "xjf", "micromamba.tar.bz2", "bin/micromamba")
    call(
        "bin/micromamba",
        "create",
        "-p",
        "/content/stan",
        "-c",
        "conda-forge",
        "cmdstan=2.40.0",
        "-y",
    )
    shutil.copyfile(root / "research/posterior.stan", base / "posterior.stan")

    # Each experimental worker has a separate LTO link. Only build the
    # workers named by the checked-out protocol, including the fixed baseline.
    design = json.loads((root / "research/protocol.json").read_text())
    workers = ("v03", design["control"], design["candidate"])

    def build_rust():
        call("cargo", "build", "--locked", "--release", "-p", "apin-broker", cwd=root)
        call(
            "cargo",
            "build",
            "--locked",
            "--release",
            "--manifest-path",
            "contenders_cascade/frontier/Cargo.toml",
            "--target-dir",
            "target/cascade",
            *(arg for worker in workers for arg in ("--bin", worker)),
            cwd=root,
        )

    # The two Stan compilers can use the same object name, so run those in order.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        native = pool.submit(build_rust)
        call(
            "bin/micromamba",
            "run",
            "-p",
            "/content/stan",
            "make",
            "-C",
            "/content/stan/bin/cmdstan",
            "O=1",
            "/content/posterior",
        )
        call(
            python,
            "-c",
            'from bridgestan.compile import compile_model; compile_model("/content/posterior.stan", make_args=["STAN_THREADS=true","O=1"])',
        )
        native.result()
    os.environ.update(
        LD_LIBRARY_PATH="/content/stan/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
        PYTHONPATH=str(root),
    )
    call(
        python,
        "-c",
        "from contenders_cascade.trial import sources; print(sources())",
        cwd=root,
    )
    output = base / "result"
    private = (
        []
        if args.split == "development"
        else ["--private-seed", "/content/evaluator-only.seed"]
    )
    call(
        python,
        "-m",
        "research.run",
        base,
        output,
        "--split",
        args.split,
        *private,
        cwd=root,
    )
    review = subprocess.check_output(
        [python, "-m", "scripts.review_cascade", output], cwd=root, text=True
    )
    print(review, flush=True)
    (output / "review.json").write_text(review)
    (output / "revisions.json").write_text(json.dumps(vars(args), indent=2))
    if args.split == "development":
        call(
            python,
            "-m",
            "scripts.cascade_calibration",
            base,
            output / "calibration.json",
            cwd=root,
        )
    shutil.make_archive("/content/result", "gztar", output)


if __name__ == "__main__":
    main()
