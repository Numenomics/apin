// Ill-conditioned Gaussian on u = A * z + b (Cholesky factor of the covariance as data).
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  vector[D] mu;
  cholesky_factor_cov[D] L;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += multi_normal_cholesky_lpdf(u | mu, L) + log_abs_det_A;
}
