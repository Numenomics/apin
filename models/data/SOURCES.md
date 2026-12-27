# Data sources

PosteriorDB datasets come from posteriordb at commit 28f8d3d6e975315f42aa274a8399f21e07a43b30 (`posterior_database/data/data/<name>.json.zip`), with descriptions in `posterior_database/data/info/<name>.info.json` at the same commit. The seven v0.8 Phase 2 orthogonal-corpus datasets (`varying_intercepts`, `stochastic_volatility`, `roaches_zinb`, `r2d2m2_multilevel`, `gdsem_heteroscedastic`, `mv_regression_lkj`, `multinomial_hier`) are deterministically simulated by `scripts/generate_v08_phase2_data.py` under Apache-2.0 and shipped directly in `models/data/`. `models/manifest.json` records the sha256 of every JSON file, and the harness verifies it.

No posteriordb data info file has a licence field. apin ships a data set only when it is simulated, or is a short historical table (published in 1921 for the lynx and hare data, in 1981 for the eight schools data), or is the LSAT table from the WinBUGS examples. apin fetches the data sets taken from books, surveys and papers (`apin fetch-data`) and does not redistribute them. This split is a proposal. The owner must decide whether it is acceptable or whether all data must be fetched (see LICENSING.md).

| data set | models | origin (from the posteriordb info file) | in apin |
|---|---|---|---|
| eight_schools | eight_schools_centered, eight_schools_noncentered | Rubin (1981); Gelman et al., Bayesian Data Analysis | shipped |
| sblrc | blr | simulated: 100 observations, 5 correlated coefficients | shipped |
| lsat_data | lsat_model | LSAT response patterns, WinBUGS examples vol. 1 | shipped |
| gp_pois_regr | gp_regr | simulated, stan-dev/stat_comp_benchmarks | shipped |
| synthetic_grid_RBF_kernels | kronecker_gp | simulated GP on a grid, after Flaxman et al. (2015) | shipped |
| garch | garch11 | simulated GARCH(1,1), stat_comp_benchmarks | shipped |
| hudson_lynx_hare | lotka_volterra | Hudson's Bay Company pelts 1900 to 1920; Hewitt (1921), Howard (2009) | shipped |
| low_dim_gauss_mix | low_dim_gauss_mix | simulated, stat_comp_benchmarks | shipped |
| arma | arma11 | simulated ARMA(1,1), stat_comp_benchmarks | shipped |
| kidiq | kidscore_momiq | Gelman and Hill (2006), ARM chapter 3 | fetched |
| mesquite | logmesquite_logvash | Gelman and Hill (2006), ARM chapter 4 | fetched |
| wells_data | wells_dist100_model | Gelman and Hill (2006), ARM chapter 5 (Bangladesh wells) | fetched |
| diamonds | diamonds | ggplot2 diamonds data through brms::make_standata | fetched |
| radon_all | radon_partially_pooled_noncentered | Gelman and Hill (2006), radon, 386 counties | fetched |
| radon_mn | radon_variable_intercept_slope_noncentered | Gelman and Hill (2006), radon, Minnesota subset | fetched |
| dogs | dogs_hierarchical | Gelman and Hill (2006), dog shock study | fetched |
| pilots | pilots | Gelman and Hill (2006), ARM chapter 14 | fetched |
| sat | hier_2pl | grade 12 science assessment (Wood et al. 2003, via the mirt R package) | fetched |
| mcycle_gp | accel_gp | MASS mcycle data through brms::make_standata | fetched |
| traffic_accident_nyc | bym2_offset_only | NYC traffic accidents, DiMaggio (2015) | fetched |
| varying_intercepts | varying_intercepts | simulated (seed 20260801, `scripts/generate_v08_phase2_data.py`), Stan Discourse 42259 `bernoulli_logit_glm` benchmark (N=2000, J=50, K=5) | shipped |
| stochastic_volatility | stochastic_volatility | simulated (seed 20260802, `scripts/generate_v08_phase2_data.py`), Stan User's Guide / *Bayesian Workflow* §6 latent AR(1) SV (T=200) | shipped |
| roaches_zinb | roaches_zinb | simulated (seed 20260803, `scripts/generate_v08_phase2_data.py`), *Regression and Other Stories* Ch. 15 roaches-style ZINB overdispersed counts (N=262, B=20) | shipped |
| r2d2m2_multilevel | r2d2m2_multilevel | simulated (seed 20260804, `scripts/generate_v08_phase2_data.py`), Aguilar & Bürkner (`arXiv:2208.07132`) R2D2M2 crossed multilevel regression (N=400, K=6, J1=20, J2=15) | shipped |
| gdsem_heteroscedastic | gdsem_heteroscedastic | simulated (seed 20260805, `scripts/generate_v08_phase2_data.py`), Fazio & Bürkner (`arXiv:2404.14124`) Gaussian distributional SEM with latent heteroscedasticity (N=100, Px=3, Py=3) | shipped |
| mv_regression_lkj | mv_regression_lkj | simulated (seed 20260806, `scripts/generate_v08_phase2_data.py`), *Statistical Rethinking* Ch. 14 / `brms::mvbind` multivariate hierarchical LKJ regression (N=300, J=25, K=3, M=3) | shipped |
| multinomial_hier | multinomial_hier | simulated (seed 20260807, `scripts/generate_v08_phase2_data.py`), *Statistical Rethinking* Ch. 11 hierarchical unordered `categorical_logit` choice (N=600, J=20, P=3, K=4) | shipped |

Fetched files land in `.cache/data/` (or `$APIN_DATA_CACHE`). With the `upstream/posteriordb` submodule checked out, `apin fetch-data` reads them from the checkout and does not use the network.
