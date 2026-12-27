data {
  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> K;
  int<lower=2> M;
  matrix[N, K] X;
  array[N] int<lower=1, upper=J> group;
  array[N] vector[M] Y;
}
parameters {
  vector[M] alpha;
  array[K] vector[M] beta;
  vector<lower=0>[M] tau_u;
  cholesky_factor_corr[M] L_u;
  array[J] vector[M] z_u;
  vector<lower=0>[M] sigma_y;
  cholesky_factor_corr[M] L_y;
}
transformed parameters {
  matrix[M, M] L_cov_u = diag_pre_multiply(tau_u, L_u);
  array[J] vector[M] u;
  for (j in 1:J) {
    u[j] = L_cov_u * z_u[j];
  }
}
model {
  matrix[M, M] L_cov_y = diag_pre_multiply(sigma_y, L_y);
  matrix[K, M] beta_mat;
  for (k in 1:K) {
    beta_mat[k] = beta[k]';
  }
  matrix[N, M] xb = X * beta_mat;
  alpha ~ normal(0, 2);
  for (k in 1:K) {
    beta[k] ~ normal(0, 1.5);
  }
  tau_u ~ exponential(1);
  L_u ~ lkj_corr_cholesky(2);
  for (j in 1:J) {
    z_u[j] ~ std_normal();
  }
  sigma_y ~ exponential(1);
  L_y ~ lkj_corr_cholesky(2);
  for (i in 1:N) {
    Y[i] ~ multi_normal_cholesky(alpha + xb[i]' + u[group[i]], L_cov_y);
  }
}
