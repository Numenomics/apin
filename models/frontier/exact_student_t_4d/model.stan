// Multivariate Student-t on u = A * z + b.
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  real<lower=0> nu;
  vector[D] mu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += multi_student_t_lpdf(u | nu, mu, Sigma) + log_abs_det_A;
}
