data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> B;
  matrix[N, K] X;
  vector[N] log_exposure;
  array[N] int<lower=1, upper=B> building;
  array[N] int<lower=0> y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma_b;
  vector[B] z_b;
  real<lower=0> phi;
  real alpha_zi;
  real beta_zi_trt;
}
transformed parameters {
  vector[B] u_b = sigma_b * z_b;
}
model {
  vector[N] eta = alpha + X * beta + u_b[building] + log_exposure;
  vector[N] theta_zi = inv_logit(alpha_zi + beta_zi_trt * X[, 2]);
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, 1.5);
  sigma_b ~ exponential(1);
  z_b ~ std_normal();
  phi ~ exponential(1);
  alpha_zi ~ normal(-1, 1.5);
  beta_zi_trt ~ normal(0, 1.5);
  for (i in 1:N) {
    if (y[i] == 0) {
      target += log_mix(theta_zi[i], 0.0, neg_binomial_2_log_lpmf(0 | eta[i], phi));
    } else {
      target += log1m(theta_zi[i]) + neg_binomial_2_log_lpmf(y[i] | eta[i], phi);
    }
  }
}
