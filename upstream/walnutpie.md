# walnutpie

C++ implementation of the WALNUTS sampler, built with CMake. Licence: MIT.

walnutpie is a peer that Cascade is compared with, so the pin is the original repository, flatironinstitute/walnutpie, unmodified. Do not pin a fork here. The recorded bakeoffs that state a version all used this same commit (`0.0.3-5710b0334b`).

The fork sims1253/walnutpie holds our own experiments. The W-36 to W-133 measurements used its commit 43b6435, so they do not describe the original. Its pull requests are listed in STATUS.md.

```bash
git submodule update --init upstream/walnutpie
cmake -S upstream/walnutpie -B upstream/walnutpie/build -DCMAKE_BUILD_TYPE=Release
cmake --build upstream/walnutpie/build -j4 --target stan_cli
```

CMake downloads Eigen at configure time. The BridgeStan header is in the checkout (`thirdparty/bridgestan`), so `stan_cli` builds without the bridgestan submodule, but it runs only on a model library built by BridgeStan ([bridgestan.md](bridgestan.md)).

The adapter finds the binary at `upstream/walnutpie/build/examples/stan_cli`, or at `$WALNUTPIE_CLI`, or at `--opt cli=<path>`. Pass extra sampler flags with `--opt flags="..."`.

After an edit to a header, rebuild with `--clean-first`. Incremental builds in the campaign skipped header changes more than once.
