data {
  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> K;
  array[N] int<lower=1, upper=J> group;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real mu_alpha;
  real<lower=0> sigma_alpha;
  vector[J] z_alpha;
  vector[K] beta;
}
transformed parameters {
  vector[J] alpha = mu_alpha + sigma_alpha * z_alpha;
}
model {
  mu_alpha ~ normal(0, 1.5);
  sigma_alpha ~ exponential(1);
  z_alpha ~ std_normal();
  beta ~ normal(0, 2);
  y ~ bernoulli_logit_glm(X, alpha[group], beta);
}
