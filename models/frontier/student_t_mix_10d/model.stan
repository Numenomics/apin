// Mixture of multivariate Student-t components on u = A * z + b.
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  real<lower=0> nu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_student_t_lpdf(u | nu, mu[k], Sigma);
  }
  target += log_sum_exp(lps) + log_abs_det_A;
}
