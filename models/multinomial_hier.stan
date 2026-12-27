data {
  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> P;
  int<lower=3> K;
  matrix[N, P] X;
  array[N] int<lower=1, upper=J> group;
  array[N] int<lower=1, upper=K> y;
}
parameters {
  vector[K - 1] mu_a;
  vector<lower=0>[K - 1] tau_a;
  array[J] vector[K - 1] z_a;
  array[P] vector[K - 1] beta;
}
transformed parameters {
  array[J] vector[K - 1] a;
  for (j in 1:J) {
    a[j] = mu_a + tau_a .* z_a[j];
  }
}
model {
  matrix[P, K - 1] beta_mat;
  for (p in 1:P) {
    beta_mat[p] = beta[p]';
  }
  matrix[N, K - 1] xb = X * beta_mat;
  mu_a ~ normal(0, 1.5);
  tau_a ~ exponential(1);
  for (j in 1:J) {
    z_a[j] ~ std_normal();
  }
  for (p in 1:P) {
    beta[p] ~ normal(0, 1.5);
  }
  for (i in 1:N) {
    vector[K] logits;
    logits[1] = 0.0;
    for (c in 1:(K - 1)) {
      logits[c + 1] = a[group[i]][c] + xb[i, c];
    }
    y[i] ~ categorical_logit(logits);
  }
}
