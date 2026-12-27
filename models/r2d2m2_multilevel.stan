data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> J1;
  int<lower=1> J2;
  int<lower=1> M;
  matrix[N, K] X;
  array[N] int<lower=1, upper=J1> g1;
  array[N] int<lower=1, upper=J2> g2;
  vector[N] y;
  real<lower=0> r2_a;
  real<lower=0> r2_b;
  vector<lower=0>[M] dir_alpha;
}
parameters {
  real intercept;
  real<lower=0> sigma;
  real<lower=0, upper=1> R2;
  simplex[M] phi;
  vector[K] z_beta;
  vector[J1] z_g1;
  vector[J2] z_g2;
}
transformed parameters {
  // Induced SNR scale W = R2 / (1 - R2) ~ BetaPrime(r2_a, r2_b)
  real<lower=0> W = R2 / (1 - R2);
  vector[M] lambda = sigma * sqrt(W * phi);
  vector[K] beta = lambda[1:K] .* z_beta;
  vector[J1] u1 = lambda[K + 1] * z_g1;
  vector[J2] u2 = lambda[K + 2] * z_g2;
}
model {
  intercept ~ normal(0, 2);
  sigma ~ exponential(1);
  R2 ~ beta(r2_a, r2_b);
  phi ~ dirichlet(dir_alpha);
  z_beta ~ std_normal();
  z_g1 ~ std_normal();
  z_g2 ~ std_normal();
  y ~ normal(intercept + X * beta + u1[g1] + u2[g2], sigma);
}
